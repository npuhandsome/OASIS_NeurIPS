"""
eval_calvin.py

Evaluates a trained OASIS policy on CALVIN ABC -> D (1,000 five-task instruction chains),
with optional synchronous predicted SE(3) trajectory visualization onto rollout MP4 videos.
"""

import copy
import json
import logging
import multiprocessing as mp
from multiprocessing import shared_memory
import os
import pickle
import queue
import sys
import threading
import time
import traceback
from collections import Counter
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["FFMPEG_BINARY"] = "auto-detect"

import draccus
import hydra
import numpy as np
import torch
from accelerate import Accelerator
from accelerate.utils import InitProcessGroupKwargs, broadcast_object_list, gather_object
from calvin_agent.evaluation.multistep_sequences import get_sequences
from calvin_agent.evaluation.utils import count_success, get_env_state_for_initial_condition, get_log_dir
from moviepy.editor import ImageSequenceClip
from omegaconf import OmegaConf
from pytorch_lightning import seed_everything
from termcolor import colored
from tqdm.auto import tqdm

REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from oasis.data.preprocessing import OASIS_IMAGE_SIZE, build_qwen_prompt, normalize_proprio, prepare_images_for_policy
from oasis.eval.calvin_utils import OASISCalvinAdapter, RawCalvinEnvWrapper, postprocess_calvin_action
from oasis.eval.seeding import seed_rollout
from oasis.eval.trajectory_vis import overlay_calvin_trajectory
from oasis.models.policy import OASISPolicy, resolve_inference_dtype, resolve_traj_rotation_repr
from prismatic.vla.constants import ACTION_DIM, NUM_ACTIONS_CHUNK, PROPRIO_DIM

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


@dataclass
class CalvinEvalConfig:
    # fmt: off
    pretrained_checkpoint: Union[str, Path] = "ckpt/oasis_checkpoint"
    depth_ckpt_path: Union[str, Path] = "pretrained_models/DA3METRIC-LARGE"
    depth_encoder_name: str = "vitl"
    num_images_in_input: int = 2
    use_proprio: bool = True
    center_crop: bool = True
    unnorm_key: str = "calvin_w_traj"

    # CALVIN settings
    calvin_path: str = "datasets/calvin_eval"
    calvin_root: str = "calvin"
    num_sequences: int = 1000
    seed: int = 123

    # Visualization & logging
    use_temporal_ensemble: bool = True                # True = 10-step 3-chunk temporal ensemble; False = open-loop chunk execution
    num_open_loop_steps: int = NUM_ACTIONS_CHUNK      # Steps executed per query when use_temporal_ensemble=False (1..NUM_ACTIONS_CHUNK)
    save_rollout_video: bool = False                  # Save rollout MP4 videos with predicted SE(3) trajectory overlaid
    traj_rotation_repr: str = "auto"                  # "auto" (read oasis_meta.json, fallback "euler"), "euler", or "axis_angle"
    save_traj_pkl: bool = False
    local_log_dir: str = "eval_logs"
    run_id_note: Optional[str] = None

    # Parallel evaluation (defaults target single 24GB GPU such as RTX 4090)
    num_workers: int = 16                             # Number of parallel worker processes (1 = serial/accelerate when centralized=False)
    gpu_ids: Optional[str] = None                     # Comma-separated GPU IDs (e.g. "0,1,2,3"); None = auto
    centralized_batch_inference: bool = True          # Single-GPU centralized dynamic-batch inference mode (default)
    max_batch_size: int = 8                           # Max dynamic batch size for centralized inference (16 on 80GB+ GPUs)
    batch_timeout_ms: float = 5.0                     # Max wait time (ms) to form a batch before flushing
    inference_dtype: str = "bfloat16"                 # Inference dtype: "bfloat16", "float32", "tf32", or "float16"
    # fmt: on

    def __post_init__(self) -> None:
        if not 0 <= self.seed < 2**32:
            raise ValueError("--seed must be an integer from 0 through 2**32 - 1.")
        if self.traj_rotation_repr not in ("auto", "euler", "axis_angle"):
            raise ValueError(
                f"Invalid traj_rotation_repr='{self.traj_rotation_repr}'. Expected 'auto', 'euler', or 'axis_angle'."
            )
        if not 1 <= self.num_open_loop_steps <= NUM_ACTIONS_CHUNK:
            raise ValueError(
                f"--num_open_loop_steps must be in [1, {NUM_ACTIONS_CHUNK}], got {self.num_open_loop_steps}."
            )
        if self.max_batch_size < 1:
            raise ValueError(f"--max_batch_size must be >= 1, got {self.max_batch_size}.")
        if self.batch_timeout_ms < 0.0:
            raise ValueError(f"--batch_timeout_ms must be >= 0.0, got {self.batch_timeout_ms}.")
        if str(self.inference_dtype).strip().lower() not in ("bfloat16", "bf16", "float32", "fp32", "tf32", "float16", "fp16"):
            raise ValueError(
                f"Invalid inference_dtype='{self.inference_dtype}'. Expected 'bfloat16', 'float32', 'tf32', or 'float16'."
            )


def _resolve_gpu_ids(gpu_ids: Optional[str]) -> List[Optional[str]]:
    """Resolve physical/visible GPU IDs to distribute parallel workers across."""
    if gpu_ids is not None and str(gpu_ids).strip() != "":
        parsed = [g.strip() for g in str(gpu_ids).split(",") if g.strip() != ""]
        if parsed:
            return parsed

    cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if cuda_visible:
        parsed = [g.strip() for g in cuda_visible.split(",") if g.strip() != ""]
        if parsed:
            return parsed

    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        return [str(i) for i in range(torch.cuda.device_count())]

    return [None]


def _resolve_local_gpu_index(server_gpu_id: Optional[str]) -> Optional[int]:
    """Map a physical/visible GPU ID string to the current process's logical CUDA device index."""
    if server_gpu_id is None or not torch.cuda.is_available():
        return None
    dev_count = torch.cuda.device_count()
    if dev_count <= 0:
        return None
    cuda_visible = [g.strip() for g in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if g.strip() != ""]
    if cuda_visible:
        if server_gpu_id in cuda_visible:
            idx = cuda_visible.index(server_gpu_id)
            return idx if idx < dev_count else 0
        return 0
    try:
        idx = int(server_gpu_id)
        return idx if 0 <= idx < dev_count else 0
    except ValueError:
        return 0


def _resolve_stats_key(stats: Dict[str, Any], unnorm_key: Optional[str]) -> str:
    """Resolve `unnorm_key` against `dataset_statistics.json` matching `OASISPolicy._resolve_unnorm_key`."""
    if unnorm_key:
        for candidate in (
            unnorm_key,
            f"{unnorm_key}_w_traj",
            f"{unnorm_key}_no_noops",
            f"{unnorm_key}_w_traj_no_noops",
        ):
            if candidate in stats:
                return candidate
        raise KeyError(f"unnorm_key `{unnorm_key}` not found in dataset_statistics keys: {list(stats.keys())}")
    if len(stats) == 1:
        return next(iter(stats.keys()))
    raise KeyError(f"Multiple dataset_statistics keys ({list(stats.keys())}); pass `--unnorm_key` explicitly.")


def _step_and_record(
    env,
    action,
    traj,
    frames_dict,
    traj_log,
    visualize: bool,
    rotation_repr: str = "euler",
    collect_frames: bool = True,
    collect_traj: bool = True,
    vis_traj_chunk=None,
    vis_current_step: int = 0,
):
    obs, _, _, info = env.step(postprocess_calvin_action(action).tolist())
    if collect_traj:
        traj_log.append(traj)
    if collect_frames:
        static_frame = copy.deepcopy(obs["rgb_obs"]["rgb_static"])
        traj_to_draw = vis_traj_chunk if vis_traj_chunk is not None else traj
        if visualize and traj_to_draw is not None:
            static_frame = overlay_calvin_trajectory(
                static_frame,
                traj_to_draw,
                rotation_repr=rotation_repr,
                current_step=vis_current_step,
            )
        frames_dict["static"].append(static_frame)
        frames_dict["gripper"].append(copy.deepcopy(obs["rgb_obs"]["rgb_gripper"]))
    return obs, info


# 10-step temporal-ensemble cycle schedule for CALVIN rollout_subtask.
# Each entry is (query_slot_or_None, tuple_of_(chunk_slot, step_offset)_terms), where slots 0, 1, 2
# correspond to the three 8-step chunks (A, B, C) queried sequentially within each cycle.
# Steps 3 and 4 intentionally repeat (A[2], B[1], C[0]) to preserve the existing evaluation protocol.
_CALVIN_CYCLE_SCHEDULE: Tuple[Tuple[Optional[int], Tuple[Tuple[int, int], ...]], ...] = (
    (0, ((0, 0),)),                     # Step 1:  query A; A[0]
    (1, ((0, 1), (1, 0))),              # Step 2:  query B; 0.5 * (A[1] + B[0])
    (2, ((0, 2), (1, 1), (2, 0))),      # Step 3:  query C; (A[2] + B[1] + C[0]) / 3.0
    (None, ((0, 2), (1, 1), (2, 0))),   # Step 4:           (A[2] + B[1] + C[0]) / 3.0 (intentional repeat)
    (None, ((0, 3), (1, 2), (2, 1))),   # Step 5:           (A[3] + B[2] + C[1]) / 3.0
    (None, ((0, 4), (1, 3), (2, 2))),   # Step 6:           (A[4] + B[3] + C[2]) / 3.0
    (None, ((0, 5), (1, 4), (2, 3))),   # Step 7:           (A[5] + B[4] + C[3]) / 3.0
    (None, ((0, 6), (1, 5), (2, 4))),   # Step 8:           (A[6] + B[5] + C[4]) / 3.0
    (None, ((1, 7), (2, 6))),           # Step 9:           0.5 * (B[7] + C[6])
    (None, ((2, 7),)),                  # Step 10:          C[7]
)
_CALVIN_MAX_CYCLES = 80


def _blend_cycle_terms(chunks: List[Optional[List[np.ndarray]]], terms: Tuple[Tuple[int, int], ...]) -> np.ndarray:
    """Blend indexed chunk entries using the exact left-to-right addition and scaling of the original protocol."""
    if len(terms) == 1:
        slot, idx = terms[0]
        return chunks[slot][idx]
    total = chunks[terms[0][0]][terms[0][1]] + chunks[terms[1][0]][terms[1][1]]
    if len(terms) == 2:
        return 0.5 * total
    for slot, idx in terms[2:]:
        total = total + chunks[slot][idx]
    return total / float(len(terms))


def rollout_subtask(
    env,
    adapter: OASISCalvinAdapter,
    task_oracle,
    subtask: str,
    val_annotations,
    visualize: bool,
    quiet: bool = False,
    rotation_repr: str = "euler",
    collect_frames: bool = True,
    collect_traj: bool = True,
    use_temporal_ensemble: bool = True,
    num_open_loop_steps: int = NUM_ACTIONS_CHUNK,
):
    obs = env.get_obs()
    instruction = val_annotations[subtask][0]
    adapter.reset()
    start_info = env.get_info()

    frames_dict = {"static": [], "gripper": []}
    traj_log = []

    def _is_solved(curr_info) -> bool:
        return len(task_oracle.get_task_info_for_set(start_info, curr_info, {subtask})) > 0

    if not use_temporal_ensemble:
        max_steps = _CALVIN_MAX_CYCLES * len(_CALVIN_CYCLE_SCHEDULE)
        step_count = 0
        while step_count < max_steps:
            action_chunk, traj_chunk = adapter.step(obs, instruction)
            horizon = min(len(action_chunk), num_open_loop_steps, max_steps - step_count)
            vis_traj_chunk = None
            if collect_frames and visualize and traj_chunk is not None:
                vis_traj_chunk = [np.array(pt, dtype=np.float64, copy=True) for pt in traj_chunk]
            for step_idx in range(horizon):
                action = action_chunk[step_idx]
                traj = traj_chunk[step_idx] if traj_chunk is not None and step_idx < len(traj_chunk) else None
                obs, info = _step_and_record(
                    env,
                    action,
                    traj,
                    frames_dict,
                    traj_log,
                    visualize,
                    rotation_repr=rotation_repr,
                    collect_frames=collect_frames,
                    collect_traj=collect_traj,
                    vis_traj_chunk=vis_traj_chunk,
                    vis_current_step=step_idx,
                )
                step_count += 1
                if _is_solved(info):
                    if not quiet:
                        print(colored("success", "green"), end=" ")
                    return True, traj_log, frames_dict
        if not quiet:
            print(colored("fail", "red"), end=" ")
        return False, traj_log, frames_dict

    for _ in range(_CALVIN_MAX_CYCLES):
        action_chunks: List[Optional[List[np.ndarray]]] = [None, None, None]
        traj_chunks: List[Optional[List[np.ndarray]]] = [None, None, None]
        for query_slot, terms in _CALVIN_CYCLE_SCHEDULE:
            if query_slot is not None:
                action_chunks[query_slot], traj_chunks[query_slot] = adapter.step(obs, instruction)
            action = _blend_cycle_terms(action_chunks, terms)
            traj = _blend_cycle_terms(traj_chunks, terms)
            vis_traj_chunk = None
            vis_cur_step = 0
            if collect_frames and visualize:
                latest_slot, vis_cur_step = terms[-1]
                active_chunk = traj_chunks[latest_slot]
                if active_chunk is not None:
                    vis_traj_chunk = [np.array(pt, dtype=np.float64, copy=True) for pt in active_chunk]
                    if 0 <= vis_cur_step < len(vis_traj_chunk):
                        vis_traj_chunk[vis_cur_step] = np.array(traj, dtype=np.float64, copy=True)
            obs, info = _step_and_record(
                env,
                action,
                traj,
                frames_dict,
                traj_log,
                visualize,
                rotation_repr=rotation_repr,
                collect_frames=collect_frames,
                collect_traj=collect_traj,
                vis_traj_chunk=vis_traj_chunk,
                vis_current_step=vis_cur_step,
            )
            if _is_solved(info):
                if not quiet:
                    print(colored("success", "green"), end=" ")
                return True, traj_log, frames_dict

    if not quiet:
        print(colored("fail", "red"), end=" ")
    return False, traj_log, frames_dict


def _evaluate_single_sequence(
    env,
    adapter: OASISCalvinAdapter,
    task_oracle,
    val_annotations,
    initial_state,
    eval_sequence,
    seq_idx: int,
    eval_dir: str,
    cfg: CalvinEvalConfig,
    quiet: bool = False,
    seed_cuda: bool = True,
) -> int:
    seed_rollout(env, cfg.seed, seq_idx, seed_cuda=seed_cuda)
    robot_obs, scene_obs = get_env_state_for_initial_condition(initial_state)
    env.reset(robot_obs=robot_obs, scene_obs=scene_obs)

    completed = 0
    should_save_video = cfg.save_rollout_video

    for sub_idx, subtask in enumerate(eval_sequence):
        ok, traj_log, frames_dict = rollout_subtask(
            env,
            adapter,
            task_oracle,
            subtask,
            val_annotations,
            visualize=should_save_video,
            quiet=quiet,
            rotation_repr=cfg.traj_rotation_repr,
            collect_frames=should_save_video,
            collect_traj=cfg.save_traj_pkl,
            use_temporal_ensemble=cfg.use_temporal_ensemble,
            num_open_loop_steps=cfg.num_open_loop_steps,
        )
        tag = "succ" if ok else "fail"
        if should_save_video and frames_dict["static"]:
            video_dir = os.path.join(eval_dir, "videos")
            os.makedirs(video_dir, exist_ok=True)
            clip = ImageSequenceClip(frames_dict["static"], fps=30)
            clip.write_videofile(
                os.path.join(video_dir, f"{seq_idx}-{sub_idx}-{subtask}-static-{tag}.mp4"),
                fps=30,
                codec="libx264",
                bitrate="5000k",
                logger=None,
            )
        if cfg.save_traj_pkl:
            traj_dir = os.path.join(eval_dir, "trajs")
            os.makedirs(traj_dir, exist_ok=True)
            with open(os.path.join(traj_dir, f"{seq_idx}-{sub_idx}-{subtask}-{tag}.pkl"), "wb") as f:
                pickle.dump(traj_log, f)

        if ok:
            completed += 1
        else:
            break

    return completed


def _summarize_and_save(
    results: List[int], all_sequences, eval_dir: str, elapsed_total: float, cfg: CalvinEvalConfig
) -> float:
    avg_seq_len = float(np.mean(results)) if results else 0.0
    chain_sr = {i + 1: sr for i, sr in enumerate(count_success(results))}

    cnt_succ, cnt_fail = Counter(), Counter()
    for res, (_, seq) in zip(results, all_sequences):
        for t in seq[:res]:
            cnt_succ[t] += 1
        if res < len(seq):
            cnt_fail[seq[res]] += 1

    total = cnt_succ + cnt_fail
    task_info = {
        task: {"success": int(cnt_succ[task]), "total": int(total[task]), "sr": cnt_succ[task] / max(1, total[task])}
        for task in sorted(total.keys())
    }

    with open(os.path.join(eval_dir, "result.json"), "w") as f:
        json.dump(
            {
                "seed": cfg.seed,
                "checkpoint": str(cfg.pretrained_checkpoint),
                "inference_dtype": cfg.inference_dtype,
                "use_temporal_ensemble": cfg.use_temporal_ensemble,
                "num_open_loop_steps": cfg.num_open_loop_steps,
                "avg_seq_len": avg_seq_len,
                "chain_sr": chain_sr,
                "task_info": task_info,
            },
            f,
            indent=2,
        )

    print(
        f"\n[OASIS CALVIN ABC->D] Average sequence length: {avg_seq_len:.4f} "
        f"(elapsed: {elapsed_total:.1f}s / {elapsed_total / 60:.2f} min)"
    )
    for k, v in chain_sr.items():
        print(f"  {k}/5 tasks: {v * 100:.1f}%")
    return avg_seq_len


def _calvin_worker_loop(
    worker_id: int,
    cfg: CalvinEvalConfig,
    eval_dir: str,
    work_queue,
    event_queue,
) -> None:
    """Persistent worker process: loads OASISPolicy and CALVIN env once, then evaluates sequences from coordinator."""
    env = None
    try:
        seed_everything(cfg.seed)
        device = torch.device(f"cuda:{torch.cuda.current_device()}") if torch.cuda.is_available() else torch.device("cpu")

        policy = OASISPolicy(
            checkpoint_dir=cfg.pretrained_checkpoint,
            depth_ckpt_path=cfg.depth_ckpt_path,
            depth_encoder_name=cfg.depth_encoder_name,
            num_images_in_input=cfg.num_images_in_input,
            use_proprio=cfg.use_proprio,
            center_crop=cfg.center_crop,
            unnorm_key=cfg.unnorm_key,
            device=device,
            inference_dtype=cfg.inference_dtype,
        )
        adapter = OASISCalvinAdapter(policy)

        obs_space = {
            "rgb_obs": ["rgb_static", "rgb_gripper"],
            "depth_obs": [],
            "state_obs": ["robot_obs"],
            "actions": ["rel_actions"],
            "language": ["language"],
        }
        env = RawCalvinEnvWrapper(Path(cfg.calvin_path) / "task_ABC_D" / "validation", obs_space)

        conf_dir = Path(cfg.calvin_root) / "calvin_models" / "conf"
        task_oracle = hydra.utils.instantiate(OmegaConf.load(conf_dir / "callbacks/rollout/tasks/new_playtable_tasks.yaml"))
        val_annotations = OmegaConf.load(conf_dir / "annotations/new_playtable_validation.yaml")

        event_queue.put({"type": "ready", "worker_id": worker_id})

        while True:
            job = work_queue.get()
            if job is None:
                break

            seq_idx, initial_state, eval_sequence = job
            t0 = time.time()
            completed = _evaluate_single_sequence(
                env,
                adapter,
                task_oracle,
                val_annotations,
                initial_state,
                eval_sequence,
                seq_idx,
                eval_dir,
                cfg,
                quiet=True,
            )
            event_queue.put(
                {
                    "type": "result",
                    "worker_id": worker_id,
                    "seq_idx": seq_idx,
                    "result": int(completed),
                    "elapsed": time.time() - t0,
                }
            )
    except BaseException:
        event_queue.put(
            {
                "type": "error",
                "worker_id": worker_id,
                "traceback": traceback.format_exc(),
            }
        )
    finally:
        if env is not None and hasattr(env, "close"):
            try:
                env.close()
            except Exception:
                pass


def _run_calvin_parallel(cfg: CalvinEvalConfig) -> float:
    """Parallel CALVIN evaluation using spawned worker processes and a dynamic sequence work queue."""
    eval_start = time.time()
    seed_everything(cfg.seed)

    timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    ckpt_name = Path(str(cfg.pretrained_checkpoint)).name
    run_dir_name = f"{timestamp}_{ckpt_name}_seed{cfg.seed}"
    if cfg.run_id_note:
        run_dir_name += f"--{cfg.run_id_note}"
    eval_dir = str(get_log_dir(os.path.join(cfg.local_log_dir, "rollouts", "calvin", run_dir_name)))
    os.makedirs(eval_dir, exist_ok=True)

    all_sequences = get_sequences(cfg.num_sequences)
    total_sequences = len(all_sequences)
    if total_sequences == 0:
        logger.warning("No CALVIN sequences to evaluate.")
        return 0.0

    gpu_ids = _resolve_gpu_ids(cfg.gpu_ids)
    actual_num_workers = min(cfg.num_workers, total_sequences)
    worker_gpu_map = [gpu_ids[i % len(gpu_ids)] for i in range(actual_num_workers)]

    logger.info(
        f"Launching {actual_num_workers} parallel CALVIN workers across GPUs {worker_gpu_map} "
        f"for {total_sequences} sequences (eval_dir: {eval_dir})"
    )

    ctx = mp.get_context("spawn")
    work_queues = [ctx.Queue() for _ in range(actual_num_workers)]
    event_queue = ctx.Queue()
    processes: List[mp.Process] = []

    orig_cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    try:
        for worker_id in range(actual_num_workers):
            gpu_id = worker_gpu_map[worker_id]
            if gpu_id is not None:
                os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            proc = ctx.Process(
                target=_calvin_worker_loop,
                args=(worker_id, cfg, eval_dir, work_queues[worker_id], event_queue),
                daemon=False,
            )
            proc.start()
            processes.append(proc)
    finally:
        if orig_cuda_visible is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = orig_cuda_visible

    eval_sr_path = os.path.join(eval_dir, "success_rate.txt")
    next_seq_idx = 0
    results_by_idx: Dict[int, int] = {}
    active_workers = set(range(actual_num_workers))
    ready_workers = set()
    pbar = tqdm(total=total_sequences, desc="CALVIN ABC->D", unit="seq")

    def _dispatch_next(wid: int) -> None:
        nonlocal next_seq_idx
        if next_seq_idx < total_sequences:
            init_state, seq = all_sequences[next_seq_idx]
            work_queues[wid].put((next_seq_idx, init_state, seq))
            next_seq_idx += 1
        else:
            work_queues[wid].put(None)
            active_workers.discard(wid)

    try:
        while len(results_by_idx) < total_sequences:
            try:
                msg = event_queue.get(timeout=2.0)
            except queue.Empty:
                for wid in list(active_workers):
                    proc = processes[wid]
                    if not proc.is_alive() and proc.exitcode != 0:
                        raise RuntimeError(
                            f"CALVIN worker {wid} (GPU {worker_gpu_map[wid]}) exited unexpectedly with code "
                            f"{proc.exitcode} (possible OOM or rendering error)."
                        )
                continue

            msg_type = msg["type"]
            wid = msg["worker_id"]

            if msg_type == "error":
                raise RuntimeError(
                    f"CALVIN worker {wid} (GPU {worker_gpu_map[wid]}) raised an exception:\n{msg['traceback']}"
                )

            if msg_type == "ready":
                ready_workers.add(wid)
                tqdm.write(
                    f"Worker {wid} ready on GPU {worker_gpu_map[wid]} ({len(ready_workers)}/{actual_num_workers})"
                )
                _dispatch_next(wid)
                continue

            if msg_type == "result":
                _dispatch_next(wid)

                seq_idx = msg["seq_idx"]
                results_by_idx[seq_idx] = msg["result"]

                completed_results = list(results_by_idx.values())
                sr_list = count_success(completed_results)
                avg_len = float(np.mean(completed_results))
                with open(eval_sr_path, "a") as f:
                    f.write(
                        f"{len(completed_results)}/{total_sequences} (seq {seq_idx}): "
                        + " ".join(f"{sr:.3f} |" for sr in sr_list)
                        + f" avg={avg_len:.3f}\n"
                    )

                pbar.update(1)
                pbar.set_description(
                    " ".join(f"{i + 1}/5: {v * 100:.1f}% |" for i, v in enumerate(sr_list)) + f" avg: {avg_len:.2f}"
                )
    finally:
        pbar.close()
        for wid in range(actual_num_workers):
            try:
                work_queues[wid].put_nowait(None)
            except Exception:
                pass
        for proc in processes:
            proc.join(timeout=15)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=5)

    ordered_results = [results_by_idx[i] for i in range(total_sequences)]
    return _summarize_and_save(ordered_results, all_sequences, eval_dir, time.time() - eval_start, cfg)


def _calvin_centralized_sim_worker(
    worker_id: int,
    cfg: CalvinEvalConfig,
    eval_dir: str,
    work_queue,
    event_queue,
    infer_req_queue,
    resp_recv_conn,
    shm_spec: Dict[str, Any],
    proprio_norm_stats: Optional[Dict[str, Any]],
) -> None:
    """Simulation + CPU preprocessing worker for centralized single-GPU dynamic-batch CALVIN evaluation."""
    env = None
    shm_handles = []
    try:
        import tensorflow as tf
        from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor

        try:
            tf.config.set_visible_devices([], "GPU")
            tf.config.threading.set_intra_op_parallelism_threads(1)
            tf.config.threading.set_inter_op_parallelism_threads(1)
        except Exception:
            pass

        seed_everything(cfg.seed)

        num_slots = int(shm_spec["num_slots"])
        pv_channels = int(shm_spec["pv_channels"])
        img_size = int(shm_spec["img_size"])
        action_chunk = int(shm_spec["action_chunk"])
        action_dim = int(shm_spec["action_dim"])
        proprio_dim = int(shm_spec["proprio_dim"])
        pv_dtype_tag = str(shm_spec["pv_dtype_tag"])
        pv_np_dtype = {"float32": np.float32, "float16": np.float16, "bfloat16": np.uint16}[pv_dtype_tag]

        pv_shm = shared_memory.SharedMemory(name=shm_spec["pv_name"])
        rgb_shm = shared_memory.SharedMemory(name=shm_spec["rgb_name"])
        proprio_shm = shared_memory.SharedMemory(name=shm_spec["proprio_name"])
        act_shm = shared_memory.SharedMemory(name=shm_spec["act_name"])
        traj_shm = shared_memory.SharedMemory(name=shm_spec["traj_name"])
        shm_handles = [pv_shm, rgb_shm, proprio_shm, act_shm, traj_shm]

        pv_buf = np.ndarray((num_slots, pv_channels, img_size, img_size), dtype=pv_np_dtype, buffer=pv_shm.buf)
        rgb_buf = np.ndarray((num_slots, img_size, img_size, 3), dtype=np.uint8, buffer=rgb_shm.buf)
        proprio_buf = np.ndarray((num_slots, proprio_dim), dtype=np.float64, buffer=proprio_shm.buf)
        act_buf = np.ndarray((num_slots, action_chunk, action_dim), dtype=np.float64, buffer=act_shm.buf)
        traj_buf = np.ndarray((num_slots, action_chunk, action_dim), dtype=np.float64, buffer=traj_shm.buf)

        img_processor = PrismaticImageProcessor.from_pretrained(cfg.pretrained_checkpoint)

        obs_space = {
            "rgb_obs": ["rgb_static", "rgb_gripper"],
            "depth_obs": [],
            "state_obs": ["robot_obs"],
            "actions": ["rel_actions"],
            "language": ["language"],
        }
        env = RawCalvinEnvWrapper(Path(cfg.calvin_path) / "task_ABC_D" / "validation", obs_space)

        conf_dir = Path(cfg.calvin_root) / "calvin_models" / "conf"
        task_oracle = hydra.utils.instantiate(
            OmegaConf.load(conf_dir / "callbacks/rollout/tasks/new_playtable_tasks.yaml")
        )
        val_annotations = OmegaConf.load(conf_dir / "annotations/new_playtable_validation.yaml")

        class _RemoteCalvinAdapter:
            def __init__(self) -> None:
                self.req_seq = 0
                self.seq_queries = 0

            def reset(self) -> None:
                pass

            def step(self, obs: Dict[str, Any], instruction: str) -> Tuple[List[np.ndarray], List[np.ndarray]]:
                raw_images = [obs["rgb_obs"]["rgb_static"]]
                if cfg.num_images_in_input > 1:
                    raw_images.append(obs["rgb_obs"]["rgb_gripper"])
                pil_images = prepare_images_for_policy(raw_images, center_crop=cfg.center_crop)
                primary_pil = pil_images[0]

                pv_tensors = [img_processor.apply_transform(im.convert("RGB")) for im in pil_images]
                pv_cat = torch.cat(pv_tensors, dim=0)
                if pv_dtype_tag == "float32":
                    pv_buf[worker_id] = pv_cat.to(torch.float32).numpy()
                elif pv_dtype_tag == "float16":
                    pv_buf[worker_id] = pv_cat.to(torch.float16).numpy()
                else:
                    pv_buf[worker_id] = pv_cat.to(torch.bfloat16).view(torch.uint16).numpy()
                rgb_buf[worker_id] = np.asarray(primary_pil.convert("RGB"), dtype=np.uint8)

                if cfg.use_proprio:
                    if proprio_norm_stats is None:
                        raise RuntimeError(
                            f"CALVIN worker {worker_id}: use_proprio=True but proprio_norm_stats is missing."
                        )
                    robot_obs = obs["robot_obs"]
                    proprio = np.concatenate([robot_obs[:7], robot_obs[-1:]])
                    proprio_buf[worker_id] = normalize_proprio(np.asarray(proprio, dtype=np.float32), proprio_norm_stats)

                self.req_seq += 1
                self.seq_queries += 1
                infer_req_queue.put((worker_id, str(instruction), self.req_seq, time.perf_counter()))
                reply_seq = resp_recv_conn.recv()
                if reply_seq is None:
                    raise RuntimeError(f"CALVIN worker {worker_id}: centralized inference server terminated.")
                if reply_seq != self.req_seq:
                    raise RuntimeError(f"CALVIN worker {worker_id}: reply seq mismatch ({reply_seq} != {self.req_seq}).")

                actions = act_buf[worker_id].copy()
                actions[:, -1] = 1.0 - actions[:, -1]
                trajs = traj_buf[worker_id].copy()
                horizon = min(len(actions), NUM_ACTIONS_CHUNK)
                return [actions[i] for i in range(horizon)], [trajs[i] for i in range(horizon)]

        adapter = _RemoteCalvinAdapter()
        event_queue.put({"type": "ready", "worker_id": worker_id})

        while True:
            job = work_queue.get()
            if job is None:
                break

            seq_idx, initial_state, eval_sequence = job
            adapter.seq_queries = 0
            t0 = time.time()
            completed = _evaluate_single_sequence(
                env,
                adapter,
                task_oracle,
                val_annotations,
                initial_state,
                eval_sequence,
                seq_idx,
                eval_dir,
                cfg,
                quiet=True,
                seed_cuda=False,
            )
            event_queue.put(
                {
                    "type": "result",
                    "worker_id": worker_id,
                    "seq_idx": seq_idx,
                    "result": int(completed),
                    "elapsed": time.time() - t0,
                    "num_queries": int(adapter.seq_queries),
                }
            )
    except BaseException:
        event_queue.put(
            {
                "type": "error",
                "worker_id": worker_id,
                "traceback": traceback.format_exc(),
            }
        )
    finally:
        if env is not None and hasattr(env, "close"):
            try:
                env.close()
            except Exception:
                pass
        for shm in shm_handles:
            try:
                shm.close()
            except Exception:
                pass


def _run_calvin_centralized_batch(cfg: CalvinEvalConfig) -> float:
    """Centralized single-GPU dynamic-batch CALVIN ABC -> D evaluation."""
    from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor

    eval_start = time.time()
    seed_everything(cfg.seed)

    timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    ckpt_name = Path(str(cfg.pretrained_checkpoint)).name
    run_dir_name = f"{timestamp}_{ckpt_name}_seed{cfg.seed}"
    if cfg.run_id_note:
        run_dir_name += f"--{cfg.run_id_note}"
    eval_dir = str(get_log_dir(os.path.join(cfg.local_log_dir, "rollouts", "calvin", run_dir_name)))
    os.makedirs(eval_dir, exist_ok=True)

    all_sequences = get_sequences(cfg.num_sequences)
    total_sequences = len(all_sequences)
    if total_sequences == 0:
        logger.warning("No CALVIN sequences to evaluate.")
        return 0.0

    gpu_ids = _resolve_gpu_ids(cfg.gpu_ids)
    server_gpu_id = gpu_ids[0]
    actual_num_workers = min(cfg.num_workers, total_sequences)

    img_proc_probe = PrismaticImageProcessor.from_pretrained(cfg.pretrained_checkpoint)
    channels_per_image = 6 if img_proc_probe.use_fused_vision_backbone else 3
    pv_channels = channels_per_image * cfg.num_images_in_input
    img_size = OASIS_IMAGE_SIZE
    action_chunk = NUM_ACTIONS_CHUNK
    action_dim = ACTION_DIM
    proprio_dim = PROPRIO_DIM

    proprio_norm_stats = None
    local_stats_path = os.path.join(str(cfg.pretrained_checkpoint), "dataset_statistics.json")
    policy_loaded_early: Optional[OASISPolicy] = None
    if os.path.isfile(local_stats_path):
        with open(local_stats_path, "r") as f:
            local_norm_stats = json.load(f)
        resolved_key = _resolve_stats_key(local_norm_stats, cfg.unnorm_key)
        if cfg.use_proprio:
            if "proprio" not in local_norm_stats[resolved_key]:
                raise KeyError(f"dataset_statistics['{resolved_key}'] is missing required 'proprio' stats.")
            proprio_norm_stats = local_norm_stats[resolved_key]["proprio"]
    else:
        policy_loaded_early = OASISPolicy(
            checkpoint_dir=cfg.pretrained_checkpoint,
            depth_ckpt_path=cfg.depth_ckpt_path,
            depth_encoder_name=cfg.depth_encoder_name,
            num_images_in_input=cfg.num_images_in_input,
            use_proprio=cfg.use_proprio,
            center_crop=cfg.center_crop,
            unnorm_key=cfg.unnorm_key,
            inference_dtype=cfg.inference_dtype,
        )
        if cfg.use_proprio:
            proprio_norm_stats = policy_loaded_early.norm_stats[policy_loaded_early.unnorm_key]["proprio"]

    model_torch_dtype = resolve_inference_dtype(cfg.inference_dtype)
    if model_torch_dtype == torch.float32:
        pv_dtype_tag, pv_np_dtype, staging_pv_dtype = "float32", np.float32, torch.float32
    elif model_torch_dtype == torch.float16:
        pv_dtype_tag, pv_np_dtype, staging_pv_dtype = "float16", np.float16, torch.float16
    else:
        pv_dtype_tag, pv_np_dtype, staging_pv_dtype = "bfloat16", np.uint16, torch.uint16

    logger.info(
        f"Launching centralized batch CALVIN eval: 1 model on GPU {server_gpu_id}, "
        f"{actual_num_workers} sim workers, max_batch_size={cfg.max_batch_size}, "
        f"batch_timeout_ms={cfg.batch_timeout_ms:.1f}, dtype={cfg.inference_dtype}, "
        f"temporal_ensemble={cfg.use_temporal_ensemble}, open_loop_steps={cfg.num_open_loop_steps} "
        f"({total_sequences} sequences, eval_dir: {eval_dir})"
    )

    pv_bytes = actual_num_workers * pv_channels * img_size * img_size * np.dtype(pv_np_dtype).itemsize
    rgb_bytes = actual_num_workers * img_size * img_size * 3 * np.dtype(np.uint8).itemsize
    proprio_bytes = actual_num_workers * proprio_dim * np.dtype(np.float64).itemsize
    act_bytes = actual_num_workers * action_chunk * action_dim * np.dtype(np.float64).itemsize
    traj_bytes = actual_num_workers * action_chunk * action_dim * np.dtype(np.float64).itemsize

    pv_shm = shared_memory.SharedMemory(create=True, size=pv_bytes)
    rgb_shm = shared_memory.SharedMemory(create=True, size=rgb_bytes)
    proprio_shm = shared_memory.SharedMemory(create=True, size=proprio_bytes)
    act_shm = shared_memory.SharedMemory(create=True, size=act_bytes)
    traj_shm = shared_memory.SharedMemory(create=True, size=traj_bytes)
    all_shms = [pv_shm, rgb_shm, proprio_shm, act_shm, traj_shm]

    pv_buf = np.ndarray((actual_num_workers, pv_channels, img_size, img_size), dtype=pv_np_dtype, buffer=pv_shm.buf)
    rgb_buf = np.ndarray((actual_num_workers, img_size, img_size, 3), dtype=np.uint8, buffer=rgb_shm.buf)
    proprio_buf = np.ndarray((actual_num_workers, proprio_dim), dtype=np.float64, buffer=proprio_shm.buf)
    act_buf = np.ndarray((actual_num_workers, action_chunk, action_dim), dtype=np.float64, buffer=act_shm.buf)
    traj_buf = np.ndarray((actual_num_workers, action_chunk, action_dim), dtype=np.float64, buffer=traj_shm.buf)

    shm_spec = {
        "num_slots": actual_num_workers,
        "pv_channels": pv_channels,
        "img_size": img_size,
        "action_chunk": action_chunk,
        "action_dim": action_dim,
        "proprio_dim": proprio_dim,
        "pv_dtype_tag": pv_dtype_tag,
        "pv_name": pv_shm.name,
        "rgb_name": rgb_shm.name,
        "proprio_name": proprio_shm.name,
        "act_name": act_shm.name,
        "traj_name": traj_shm.name,
    }

    ctx = mp.get_context("spawn")
    work_queues = [ctx.Queue() for _ in range(actual_num_workers)]
    event_queue = ctx.Queue()
    infer_req_queue = ctx.Queue()
    resp_recv_conns = []
    resp_send_conns = []
    for _ in range(actual_num_workers):
        r_conn, s_conn = ctx.Pipe(duplex=False)
        resp_recv_conns.append(r_conn)
        resp_send_conns.append(s_conn)

    processes: List[mp.Process] = []
    orig_cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    try:
        if server_gpu_id is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(server_gpu_id)
        for worker_id in range(actual_num_workers):
            proc = ctx.Process(
                target=_calvin_centralized_sim_worker,
                args=(
                    worker_id,
                    cfg,
                    eval_dir,
                    work_queues[worker_id],
                    event_queue,
                    infer_req_queue,
                    resp_recv_conns[worker_id],
                    shm_spec,
                    proprio_norm_stats,
                ),
                daemon=False,
            )
            proc.start()
            processes.append(proc)
            resp_recv_conns[worker_id].close()
    finally:
        if orig_cuda_visible is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = orig_cuda_visible

    eval_sr_path = os.path.join(eval_dir, "success_rate.txt")
    state_lock = threading.Lock()
    state: Dict[str, Any] = {
        "next_seq_idx": 0,
        "results_by_idx": {},
        "total_queries": 0,
        "in_flight_workers": 0,
        "error": None,
    }
    done_event = threading.Event()
    pbar = tqdm(total=total_sequences, desc="CALVIN-Batch ABC->D", unit="seq")

    def _coordinator_thread() -> None:
        active_workers = set(range(actual_num_workers))

        def _dispatch_next(wid: int) -> None:
            idx = state["next_seq_idx"]
            if idx < total_sequences:
                init_state, seq = all_sequences[idx]
                state["next_seq_idx"] = idx + 1
                work_queues[wid].put((idx, init_state, seq))
            else:
                work_queues[wid].put(None)
                active_workers.discard(wid)
                with state_lock:
                    state["in_flight_workers"] = max(0, state["in_flight_workers"] - 1)

        try:
            while len(state["results_by_idx"]) < total_sequences and not done_event.is_set():
                try:
                    msg = event_queue.get(timeout=1.0)
                except queue.Empty:
                    for wid in list(active_workers):
                        proc = processes[wid]
                        if not proc.is_alive() and proc.exitcode != 0:
                            raise RuntimeError(
                                f"CALVIN sim worker {wid} exited unexpectedly with code {proc.exitcode}."
                            )
                    continue

                msg_type = msg["type"]
                wid = msg["worker_id"]

                if msg_type == "error":
                    raise RuntimeError(f"CALVIN sim worker {wid} raised an exception:\n{msg['traceback']}")

                if msg_type == "ready":
                    with state_lock:
                        if state["next_seq_idx"] < total_sequences:
                            state["in_flight_workers"] += 1
                    _dispatch_next(wid)
                    continue

                if msg_type == "result":
                    _dispatch_next(wid)
                    seq_idx = msg["seq_idx"]
                    state["results_by_idx"][seq_idx] = msg["result"]
                    with state_lock:
                        state["total_queries"] += int(msg.get("num_queries", 0))

                    completed_results = list(state["results_by_idx"].values())
                    sr_list = count_success(completed_results)
                    avg_len = float(np.mean(completed_results))
                    with open(eval_sr_path, "a") as f:
                        f.write(
                            f"{len(completed_results)}/{total_sequences} (seq {seq_idx}): "
                            + " ".join(f"{sr:.3f} |" for sr in sr_list)
                            + f" avg={avg_len:.3f}\n"
                        )

                    pbar.update(1)
                    pbar.set_description(
                        " ".join(f"{i + 1}/5: {v * 100:.1f}% |" for i, v in enumerate(sr_list)) + f" avg: {avg_len:.2f}"
                    )
        except BaseException as exc:
            state["error"] = exc
            for s_conn in resp_send_conns:
                try:
                    s_conn.send(None)
                except Exception:
                    pass
        finally:
            done_event.set()

    coord_thread = threading.Thread(target=_coordinator_thread, daemon=True)
    coord_thread.start()

    batch_size_hist: Counter = Counter()
    gpu_fwd_ms_list: List[float] = []
    timeout_s = cfg.batch_timeout_ms / 1000.0
    first_batch_time: Optional[float] = None
    last_batch_time: Optional[float] = None

    try:
        if policy_loaded_early is not None:
            policy = policy_loaded_early
        else:
            local_gpu_idx = _resolve_local_gpu_index(server_gpu_id)
            if local_gpu_idx is not None:
                torch.cuda.set_device(local_gpu_idx)
            device = torch.device(f"cuda:{torch.cuda.current_device()}") if torch.cuda.is_available() else torch.device("cpu")
            policy = OASISPolicy(
                checkpoint_dir=cfg.pretrained_checkpoint,
                depth_ckpt_path=cfg.depth_ckpt_path,
                depth_encoder_name=cfg.depth_encoder_name,
                num_images_in_input=cfg.num_images_in_input,
                use_proprio=cfg.use_proprio,
                center_crop=cfg.center_crop,
                unnorm_key=cfg.unnorm_key,
                device=device,
                inference_dtype=cfg.inference_dtype,
            )

        device = policy.device
        pad_token_id = policy.processor.tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = policy.processor.tokenizer.eos_token_id

        prompt_tokens_cache: Dict[str, torch.LongTensor] = {}

        def _get_prompt_ids(instr: str) -> torch.LongTensor:
            toks = prompt_tokens_cache.get(instr)
            if toks is None:
                prompt_str = build_qwen_prompt(instr)
                toks = policy.processor.tokenizer(prompt_str, return_tensors="pt")["input_ids"].squeeze(0)
                prompt_tokens_cache[instr] = toks
            return toks

        pv_torch_view = torch.from_numpy(pv_buf)
        rgb_torch_view = torch.from_numpy(rgb_buf)
        use_pinned = device.type == "cuda"
        staging_pv = torch.empty(
            (cfg.max_batch_size, pv_channels, img_size, img_size), dtype=staging_pv_dtype, pin_memory=use_pinned
        )
        staging_rgb_u8 = torch.empty(
            (cfg.max_batch_size, img_size, img_size, 3), dtype=torch.uint8, pin_memory=use_pinned
        )
        staging_proprio_f32 = torch.empty(
            (cfg.max_batch_size, proprio_dim), dtype=torch.float32, pin_memory=use_pinned
        )

        with torch.inference_mode():
            while not done_event.is_set():
                try:
                    first_req = infer_req_queue.get(timeout=0.05)
                except queue.Empty:
                    continue

                batch = [first_req]
                t_first_pop = time.perf_counter()
                with state_lock:
                    cur_active = state["in_flight_workers"]
                target_b = min(cfg.max_batch_size, max(1, cur_active))
                deadline = t_first_pop + timeout_s

                while len(batch) < target_b:
                    try:
                        batch.append(infer_req_queue.get_nowait())
                        continue
                    except queue.Empty:
                        pass
                    with state_lock:
                        cur_active = state["in_flight_workers"]
                    target_b = min(cfg.max_batch_size, max(1, cur_active))
                    if len(batch) >= target_b:
                        break
                    remaining = deadline - time.perf_counter()
                    if remaining <= 0.0:
                        break
                    try:
                        batch.append(infer_req_queue.get(timeout=remaining))
                    except queue.Empty:
                        break

                t_batch_ready = time.perf_counter()
                if first_batch_time is None:
                    first_batch_time = t_batch_ready

                bsz = len(batch)
                batch_size_hist[bsz] += 1

                wids = []
                prompt_ids_list = []
                for wid, instr, seq, _ in batch:
                    wids.append(wid)
                    prompt_ids_list.append(_get_prompt_ids(instr))

                t_fwd_start = time.perf_counter()
                for idx, wid in enumerate(wids):
                    staging_pv[idx].copy_(pv_torch_view[wid])
                    staging_rgb_u8[idx].copy_(rgb_torch_view[wid])

                pv_gpu = staging_pv[:bsz].to(device=device, non_blocking=True)
                if pv_dtype_tag == "bfloat16":
                    pv_gpu = pv_gpu.view(torch.bfloat16)
                rgb_gpu = (
                    staging_rgb_u8[:bsz]
                    .to(device=device, non_blocking=True)
                    .permute(0, 3, 1, 2)
                    .to(dtype=torch.float32)
                    .div_(255.0)
                    .to(dtype=model_torch_dtype)
                )
                proprio_gpu = None
                if cfg.use_proprio:
                    for idx, wid in enumerate(wids):
                        staging_proprio_f32[idx].copy_(torch.as_tensor(proprio_buf[wid], dtype=torch.float32))
                    proprio_gpu = staging_proprio_f32[:bsz].to(device=device, non_blocking=True)

                actions_np, trajs_np = policy.predict_batch(
                    prompt_input_ids=prompt_ids_list,
                    pixel_values=pv_gpu,
                    rgb_images=rgb_gpu,
                    proprio=proprio_gpu,
                    pad_token_id=pad_token_id,
                )
                t_fwd_end = time.perf_counter()
                last_batch_time = t_fwd_end
                gpu_fwd_ms_list.append((t_fwd_end - t_fwd_start) * 1000.0)

                for idx, (wid, _, seq, _) in enumerate(batch):
                    act_buf[wid] = actions_np[idx]
                    traj_buf[wid] = trajs_np[idx]
                    resp_send_conns[wid].send(seq)
    finally:
        done_event.set()
        coord_thread.join(timeout=10.0)
        pbar.close()
        for wid in range(actual_num_workers):
            try:
                work_queues[wid].put_nowait(None)
            except Exception:
                pass
            try:
                resp_send_conns[wid].send(None)
            except Exception:
                pass
            try:
                resp_send_conns[wid].close()
            except Exception:
                pass
        for proc in processes:
            proc.join(timeout=15)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=5)
        for shm in all_shms:
            try:
                shm.close()
            except Exception:
                pass
            try:
                shm.unlink()
            except Exception:
                pass

    if state["error"] is not None:
        raise state["error"]

    ordered_results = [state["results_by_idx"][i] for i in range(total_sequences)]
    elapsed_total = time.time() - eval_start
    total_queries = int(state["total_queries"])
    total_batches = len(gpu_fwd_ms_list)
    total_reqs = sum(k * v for k, v in batch_size_hist.items())
    mean_b = total_reqs / total_batches if total_batches > 0 else 0.0
    rollout_elapsed = (
        (last_batch_time - first_batch_time)
        if (first_batch_time is not None and last_batch_time is not None and last_batch_time > first_batch_time)
        else elapsed_total
    )
    eff_obs_s = total_queries / rollout_elapsed if rollout_elapsed > 0 else 0.0
    gpu_total_s = sum(gpu_fwd_ms_list) / 1000.0
    gpu_mean_ms = float(np.mean(gpu_fwd_ms_list)) if gpu_fwd_ms_list else 0.0
    gpu_busy = (gpu_total_s / rollout_elapsed * 100.0) if rollout_elapsed > 0 else 0.0
    hist_str = "{" + ", ".join(f"{k}: {batch_size_hist[k]}" for k in sorted(batch_size_hist)) + "}"

    print(
        f"Batch stats: total_queries={total_queries}, avg_queries/seq={total_queries / total_sequences:.2f}, "
        f"rollout_only={rollout_elapsed:.1f}s ({total_sequences / (rollout_elapsed / 60.0):.2f} seq/min), "
        f"effective_obs/s={eff_obs_s:.2f}"
    )
    print(
        f"GPU stats: total_batches={total_batches}, mean_batch_size={mean_b:.2f}, "
        f"gpu_fwd_ms={gpu_mean_ms:.2f} (total={gpu_total_s:.1f}s, gpu_busy={gpu_busy:.1f}%), "
        f"batch_size_hist={hist_str}"
    )
    return _summarize_and_save(ordered_results, all_sequences, eval_dir, elapsed_total, cfg)


@draccus.wrap()
def evaluate(cfg: CalvinEvalConfig) -> None:
    assert cfg.num_workers >= 1, f"num_workers must be >= 1, got {cfg.num_workers}"
    cfg.traj_rotation_repr = resolve_traj_rotation_repr(cfg.pretrained_checkpoint, cfg.traj_rotation_repr)

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if cfg.centralized_batch_inference:
        if world_size > 1:
            raise ValueError("Cannot combine --centralized_batch_inference True with distributed launch (WORLD_SIZE > 1).")
        _run_calvin_centralized_batch(cfg)
        return

    if cfg.num_workers > 1:
        if world_size > 1:
            raise ValueError(
                "Cannot combine --num_workers > 1 with distributed launch (WORLD_SIZE > 1). "
                "Use either `python scripts/eval_calvin.py --num_workers N` (recommended) "
                "or `accelerate launch --num_processes N scripts/eval_calvin.py --num_workers 1`."
            )
        _run_calvin_parallel(cfg)
        return

    eval_start = time.time()
    seed_everything(cfg.seed)
    acc = Accelerator(kwargs_handlers=[InitProcessGroupKwargs(timeout=timedelta(seconds=3600))])
    if torch.cuda.is_available():
        torch.cuda.set_device(acc.local_process_index)
    device = acc.device

    policy = OASISPolicy(
        checkpoint_dir=cfg.pretrained_checkpoint,
        depth_ckpt_path=cfg.depth_ckpt_path,
        depth_encoder_name=cfg.depth_encoder_name,
        num_images_in_input=cfg.num_images_in_input,
        use_proprio=cfg.use_proprio,
        center_crop=cfg.center_crop,
        unnorm_key=cfg.unnorm_key,
        device=device,
        inference_dtype=cfg.inference_dtype,
    )
    adapter = OASISCalvinAdapter(policy)

    obs_space = {
        "rgb_obs": ["rgb_static", "rgb_gripper"],
        "depth_obs": [],
        "state_obs": ["robot_obs"],
        "actions": ["rel_actions"],
        "language": ["language"],
    }
    env = RawCalvinEnvWrapper(Path(cfg.calvin_path) / "task_ABC_D" / "validation", obs_space)

    conf_dir = Path(cfg.calvin_root) / "calvin_models" / "conf"
    task_oracle = hydra.utils.instantiate(OmegaConf.load(conf_dir / "callbacks/rollout/tasks/new_playtable_tasks.yaml"))
    val_annotations = OmegaConf.load(conf_dir / "annotations/new_playtable_validation.yaml")

    timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    ckpt_name = Path(str(cfg.pretrained_checkpoint)).name
    run_dir_name = f"{timestamp}_{ckpt_name}_seed{cfg.seed}"
    if cfg.run_id_note:
        run_dir_name += f"--{cfg.run_id_note}"
    eval_dir = str(get_log_dir(os.path.join(cfg.local_log_dir, "rollouts", "calvin", run_dir_name)))
    if acc.num_processes > 1:
        eval_dir_list = [eval_dir]
        broadcast_object_list(eval_dir_list, from_process=0)
        eval_dir = eval_dir_list[0]
    if acc.is_main_process:
        os.makedirs(eval_dir, exist_ok=True)
    acc.wait_for_everyone()

    all_sequences = get_sequences(cfg.num_sequences)
    indexed_shard = list(enumerate(all_sequences))[acc.process_index :: acc.num_processes]

    results = []
    indexed_results: List[Tuple[int, int]] = []
    pbar = tqdm(
        indexed_shard,
        position=acc.process_index,
        leave=True,
        desc=f"Rank {acc.process_index}" if acc.num_processes > 1 else None,
    )

    for seq_idx, (initial_state, eval_sequence) in pbar:
        completed = _evaluate_single_sequence(
            env,
            adapter,
            task_oracle,
            val_annotations,
            initial_state,
            eval_sequence,
            seq_idx,
            eval_dir,
            cfg,
            quiet=(acc.num_processes > 1),
        )
        results.append(completed)
        indexed_results.append((seq_idx, completed))
        sr_list = count_success(results)
        pbar.set_description(" ".join(f"{i + 1}/5: {v * 100:.1f}% |" for i, v in enumerate(sr_list)))

    acc.wait_for_everyone()
    if acc.num_processes > 1:
        gathered = gather_object(indexed_results)
        if acc.is_main_process:
            results_by_idx = {}
            for item in gathered:
                if isinstance(item, list):
                    for seq_idx, res in item:
                        results_by_idx[seq_idx] = res
                else:
                    seq_idx, res = item
                    results_by_idx[seq_idx] = res
            ordered_results = [results_by_idx[i] for i in range(len(all_sequences))]
            _summarize_and_save(ordered_results, all_sequences, eval_dir, time.time() - eval_start, cfg)
    else:
        _summarize_and_save(results, all_sequences, eval_dir, time.time() - eval_start, cfg)


if __name__ == "__main__":
    evaluate()
