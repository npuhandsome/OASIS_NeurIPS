"""
eval_libero.py

Evaluates a trained OASIS policy on LIBERO benchmark suites (Spatial, Object, Goal, Long),
with optional synchronous predicted SE(3) trajectory visualization overlaid on rollout MP4 videos.
"""

import json
import logging
import multiprocessing as mp
from multiprocessing import shared_memory
import os
import queue
import random
import sys
import threading
import time
import traceback
from collections import Counter, deque
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import draccus
import numpy as np
import torch
import tqdm
from libero.libero import benchmark

REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from oasis.data.preprocessing import (
    OASIS_IMAGE_SIZE,
    build_qwen_prompt,
    normalize_proprio,
    prepare_images_for_policy,
    resize_image_for_policy,
)
from oasis.eval.libero_utils import (
    apply_fixture_pose,
    collect_sequential_fixture_poses,
    create_libero_env,
    get_dummy_action,
    get_primary_image,
    get_wrist_image,
    postprocess_libero_action,
    quat2axisangle,
    save_rollout_mp4,
)
from oasis.eval.trajectory_vis import overlay_libero_trajectory
from oasis.models.policy import (
    OASISPolicy,
    configure_inference_backend,
    get_inference_backend_state,
    parse_inference_dtype,
    resolve_traj_rotation_repr,
)
from prismatic.vla.constants import ACTION_DIM, NUM_ACTIONS_CHUNK, PROPRIO_DIM

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


class TaskSuite(str, Enum):
    LIBERO_SPATIAL = "libero_spatial"
    LIBERO_OBJECT = "libero_object"
    LIBERO_GOAL = "libero_goal"
    LIBERO_10 = "libero_10"
    LIBERO_90 = "libero_90"


TASK_MAX_STEPS = {
    TaskSuite.LIBERO_SPATIAL: 220,
    TaskSuite.LIBERO_OBJECT: 320,
    TaskSuite.LIBERO_GOAL: 300,
    TaskSuite.LIBERO_10: 520,
    TaskSuite.LIBERO_90: 400,
}


@dataclass
class LiberoEvalConfig:
    # fmt: off
    pretrained_checkpoint: Union[str, Path] = "ckpt/oasis_checkpoint"
    depth_ckpt_path: Union[str, Path] = "pretrained_models/DA3METRIC-LARGE"
    depth_encoder_name: str = "vitl"
    num_images_in_input: int = 2
    use_proprio: bool = True
    center_crop: bool = True
    num_open_loop_steps: int = NUM_ACTIONS_CHUNK
    unnorm_key: str = ""

    # LIBERO settings
    task_suite_name: str = "libero_spatial"           # libero_spatial | libero_object | libero_goal | libero_10
    num_steps_wait: int = 10
    num_trials_per_task: int = 50
    initial_states_path: str = "DEFAULT"
    env_img_res: int = 256

    # Execution & visualization
    use_temporal_ensemble: Optional[bool] = None      # None -> True for libero_10 (Long), False for Spatial/Object/Goal
    save_rollout_video: bool = True                   # Save rollout MP4 videos with predicted SE(3) trajectory overlaid
    traj_rotation_repr: str = "auto"                  # "auto" (read oasis_meta.json, fallback "euler"), "euler", or "axis_angle"
    local_log_dir: str = "eval_logs"
    save_version: str = "oasis"
    run_id_note: Optional[str] = None
    seed: int = 7

    use_swanlab: bool = False
    swanlab_entity: str = "local"
    swanlab_project: str = "oasis-libero-eval"

    # Parallel evaluation & reproducibility controls (defaults target single 24GB GPU such as RTX 4090)
    num_workers: int = 16                             # Number of parallel worker processes (1 = serial when centralized=False)
    gpu_ids: Optional[str] = None                     # Comma-separated GPU IDs (e.g. "0,1,2,3"); None = auto
    task_ids: Optional[str] = None                    # Optional comma-separated task IDs (e.g. "0,1,2"); None = all
    episode_ids: Optional[str] = None                 # Optional trial IDs/ranges (e.g. "22" or "0,1,4-9"); None = all
    lazy_rgb: Optional[bool] = None                   # None = auto (skip non-query RGB when no video); False = render every step
    deterministic: bool = False                       # Strict deterministic CUDA algorithms & disable bf16/fp16 reduced reductions
    centralized_batch_inference: bool = True          # Single-GPU centralized dynamic-batch inference mode (default)
    max_batch_size: int = 8                           # Max dynamic batch size for centralized inference (16 on 80GB+ GPUs)
    batch_timeout_ms: float = 5.0                     # Max wait time (ms) to form a batch before flushing
    compile_lm: bool = False                          # torch.compile Qwen2 LM on static full-batch shape
    inference_dtype: str = "bfloat16"                 # Inference dtype: "bfloat16", "float32", "tf32", or "float16"
    # fmt: on

    def __post_init__(self) -> None:
        if not 0 <= self.seed < 2**32:
            raise ValueError("--seed must be an integer from 0 through 2**32 - 1.")
        if self.traj_rotation_repr not in ("auto", "euler", "axis_angle"):
            raise ValueError(
                f"Invalid traj_rotation_repr='{self.traj_rotation_repr}'. Expected 'auto', 'euler', or 'axis_angle'."
            )
        if self.lazy_rgb is True and self.save_rollout_video:
            raise ValueError("--lazy_rgb True cannot be combined with --save_rollout_video True.")
        if self.max_batch_size < 1:
            raise ValueError(f"--max_batch_size must be >= 1, got {self.max_batch_size}.")
        if self.batch_timeout_ms < 0.0:
            raise ValueError(f"--batch_timeout_ms must be >= 0, got {self.batch_timeout_ms}.")
        parse_inference_dtype(self.inference_dtype)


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


def _parse_task_ids(task_ids: Optional[str], num_tasks: int) -> List[int]:
    """Parse optional comma-separated task IDs and validate bounds."""
    if task_ids is None or str(task_ids).strip() == "":
        return list(range(num_tasks))

    selected: List[int] = []
    seen = set()
    for token in str(task_ids).split(","):
        token = token.strip()
        if not token:
            continue
        tid = int(token)
        assert 0 <= tid < num_tasks, f"task_id {tid} out of range [0, {num_tasks - 1}]"
        if tid not in seen:
            seen.add(tid)
            selected.append(tid)
    assert selected, "Parsed empty task_ids list!"
    return selected


def _parse_episode_ids(episode_ids: Optional[str], num_trials: int) -> List[int]:
    """Parse optional comma-separated trial indices or inclusive ranges (e.g. '22' or '0,1,4-9')."""
    if episode_ids is None or str(episode_ids).strip() == "":
        return list(range(num_trials))

    selected: List[int] = []
    seen = set()
    for token in str(episode_ids).split(","):
        token = token.strip()
        if not token:
            continue
        if "-" in token:
            parts = token.split("-", 1)
            start_idx, end_idx = int(parts[0].strip()), int(parts[1].strip())
            assert start_idx <= end_idx, f"Invalid episode_ids range: {token!r}"
            indices = range(start_idx, end_idx + 1)
        else:
            indices = [int(token)]
        for eid in indices:
            assert 0 <= eid < num_trials, f"episode_id {eid} out of range [0, {num_trials - 1}]"
            if eid not in seen:
                seen.add(eid)
                selected.append(eid)
    assert selected, "Parsed empty episode_ids list!"
    return selected


def _collect_env_versions() -> Dict[str, Optional[str]]:
    """Collect key simulator and runtime versions for reproducible evaluation headers."""
    versions: Dict[str, Optional[str]] = {
        "mujoco_gl": os.environ.get("MUJOCO_GL"),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    for pkg in ("mujoco", "robosuite", "PIL", "numpy", "transformers", "timm"):
        try:
            mod = __import__(pkg)
            versions[pkg.lower()] = getattr(mod, "__version__", None)
        except Exception:
            versions[pkg.lower()] = None
    return versions


def _write_episode_jsonl(jsonl_file, record: Dict[str, object]) -> None:
    if jsonl_file is not None:
        jsonl_file.write(json.dumps(record, ensure_ascii=False) + "\n")
        jsonl_file.flush()


def _collect_task_sequential_fixtures_worker(args: Tuple[str, int, int]) -> Tuple[int, Dict[int, Dict[str, object]]]:
    suite_key, tid, max_ep_count = args
    suite = benchmark.get_benchmark_dict()[suite_key]()
    return tid, collect_sequential_fixture_poses(suite.get_task(tid), max_ep_count, seed=0)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


def _base_suite_name(name: str) -> str:
    for suffix in ("_w_traj", "lerobot"):
        name = name.replace(suffix, "")
    return name


def _task_init_states(suite, task_id: int):
    # Official LIBERO initial states are serialized NumPy float arrays.
    numpy_types = [
        np.core.multiarray._reconstruct, np.ndarray, np.dtype,
        type(np.dtype("float64")), type(np.dtype("float32")),
    ]
    with torch.serialization.safe_globals(numpy_types):
        return suite.get_task_init_states(task_id)


def _prepare_obs(raw_obs: dict):
    primary = get_primary_image(raw_obs)
    wrist = get_wrist_image(raw_obs)
    policy_obs = {
        "full_image": resize_image_for_policy(primary, OASIS_IMAGE_SIZE),
        "wrist_image": resize_image_for_policy(wrist, OASIS_IMAGE_SIZE),
        "state": np.concatenate(
            (raw_obs["robot0_eef_pos"], quat2axisangle(raw_obs["robot0_eef_quat"]), raw_obs["robot0_gripper_qpos"])
        ),
    }
    return policy_obs, primary


def _record_frame(
    frames,
    img,
    traj,
    visualize: bool,
    rotation_repr: str = "euler",
    current_step: int = 0,
) -> None:
    frames.append(
        overlay_libero_trajectory(img, traj, rotation_repr=rotation_repr, current_step=current_step)
        if (visualize and traj is not None)
        else img
    )


def run_episode(
    cfg: LiberoEvalConfig,
    env,
    task_description: str,
    policy: Optional[OASISPolicy],
    initial_state=None,
    stats: Optional[Dict[str, int]] = None,
    policy_query_fn=None,
    fixture_pose: Optional[Dict[str, object]] = None,
):
    env.reset()
    if fixture_pose is not None:
        apply_fixture_pose(env, fixture_pose)
    obs = env.set_init_state(initial_state) if initial_state is not None else env.get_observation()

    suite_key = _base_suite_name(cfg.task_suite_name)
    max_steps = TASK_MAX_STEPS[suite_key]
    use_temporal = (
        cfg.use_temporal_ensemble if cfg.use_temporal_ensemble is not None else (suite_key == TaskSuite.LIBERO_10)
    )

    frames = []
    collect_frames = cfg.save_rollout_video
    t = 0
    success = False
    num_queries = 0

    # Optionally skip non-query RGB renders inside robosuite while advancing Observable clocks identically.
    inner_env = getattr(env, "env", None)
    observables = getattr(inner_env, "_observables", None) if inner_env is not None else None
    use_lazy_rgb = (not collect_frames) if cfg.lazy_rgb is None else bool(cfg.lazy_rgb)
    skip_render = use_lazy_rgb and (not collect_frames) and (observables is not None)
    rgb_obs_objs = [observables[k] for k in observables if "image" in k] if skip_render else []
    n_substeps = int(inner_env.control_timestep / inner_env.model_timestep) if skip_render else 0
    model_dt = inner_env.model_timestep if skip_render else 0.0

    def _step_env(action, render_rgb: bool = True):
        if not skip_render:
            return env.step(action)
        for o_obj in rgb_obs_objs:
            o_obj._enabled = render_rgb
            o_obj._active = render_rgb
        obs_out, reward_out, done_out, info_out = env.step(action)
        if not render_rgb:
            for o_obj in rgb_obs_objs:
                for _ in range(n_substeps):
                    o_obj._time_since_last_sample += model_dt
                    if (
                        not o_obj._sampled
                        and o_obj._sampling_timestep - o_obj._current_delay >= o_obj._time_since_last_sample
                    ):
                        o_obj._sampled = True
                        o_obj._current_delay = o_obj._delayer()
                    if o_obj._time_since_last_sample >= o_obj._sampling_timestep:
                        o_obj._time_since_last_sample %= o_obj._sampling_timestep
                        o_obj._sampled = False
        return obs_out, reward_out, done_out, info_out

    def _query(policy_obs):
        nonlocal num_queries
        num_queries += 1
        if policy_query_fn is not None:
            return policy_query_fn(policy_obs)
        return policy.predict(policy_obs, task_description, num_steps=cfg.num_open_loop_steps)

    try:
        if not use_temporal:
            action_queue = deque(maxlen=cfg.num_open_loop_steps)
            active_traj_chunk = None
            chunk_step_idx = 0

            while t < max_steps + cfg.num_steps_wait:
                if t < cfg.num_steps_wait:
                    obs, _, _, _ = _step_env(get_dummy_action(), render_rgb=(t == cfg.num_steps_wait - 1))
                    t += 1
                    continue

                vis_img = None
                if not action_queue:
                    policy_obs, vis_img = _prepare_obs(obs)
                    actions, trajs = _query(policy_obs)
                    action_queue.extend(actions)
                    if collect_frames:
                        active_traj_chunk = [np.array(pt, dtype=np.float64, copy=True) for pt in trajs]
                        chunk_step_idx = 0
                elif collect_frames:
                    vis_img = get_primary_image(obs)

                action = postprocess_libero_action(action_queue.popleft())
                if collect_frames:
                    _record_frame(
                        frames,
                        vis_img,
                        active_traj_chunk,
                        True,
                        cfg.traj_rotation_repr,
                        current_step=chunk_step_idx,
                    )
                    chunk_step_idx += 1

                obs, _, done, _ = _step_env(action.tolist(), render_rgb=(len(action_queue) == 0))
                if done:
                    success = True
                    break
                t += 1

            if stats is not None:
                stats["num_queries"] = num_queries
                stats["num_steps"] = t
            return success, frames

        # 3-step temporal smoothing (LIBERO-Long)
        action_buffers = deque(maxlen=3)
        traj_buffers = deque(maxlen=3)

        def _build_temporal_vis_chunk(cur_idx: int, blended_cur_pt: Optional[np.ndarray] = None):
            if not traj_buffers:
                return None
            chunk = [np.array(pt, dtype=np.float64, copy=True) for pt in traj_buffers[-1]]
            if blended_cur_pt is not None and 0 <= cur_idx < len(chunk):
                chunk[cur_idx] = blended_cur_pt
            return chunk

        while t < max_steps + cfg.num_steps_wait:
            if t < cfg.num_steps_wait:
                obs, _, _, _ = _step_env(get_dummy_action(), render_rgb=(t == cfg.num_steps_wait - 1))
                t += 1
                continue

            while len(action_buffers) < 2:
                policy_obs, vis_img = _prepare_obs(obs)
                actions, trajs = _query(policy_obs)
                action_buffers.append(actions)
                if collect_frames:
                    traj_buffers.append(trajs)

                action = postprocess_libero_action(action_buffers[0][0])
                if collect_frames:
                    _record_frame(
                        frames,
                        vis_img,
                        _build_temporal_vis_chunk(0),
                        True,
                        cfg.traj_rotation_repr,
                        current_step=0,
                    )
                obs, _, done, _ = _step_env(action.tolist(), render_rgb=True)
                t += 1
                if done:
                    success = True
                    break

                policy_obs, vis_img = _prepare_obs(obs)
                actions, trajs = _query(policy_obs)
                action_buffers.append(actions)
                if collect_frames:
                    traj_buffers.append(trajs)

                blended = np.array(action_buffers[0][1], dtype=np.float64, copy=True)
                blended[:3] = 0.5 * (action_buffers[0][1][:3] + action_buffers[1][0][:3])
                if collect_frames:
                    traj_cur = None
                    if len(traj_buffers) >= 2:
                        traj_cur = np.array(traj_buffers[0][1], dtype=np.float64, copy=True)
                        traj_cur[:3] = 0.5 * (traj_buffers[0][1][:3] + traj_buffers[1][0][:3])
                    _record_frame(
                        frames,
                        vis_img,
                        _build_temporal_vis_chunk(0, traj_cur),
                        True,
                        cfg.traj_rotation_repr,
                        current_step=0,
                    )
                obs, _, done, _ = _step_env(postprocess_libero_action(blended).tolist(), render_rgb=True)
                if done:
                    success = True
                    break
                t += 1

            if success:
                break

            policy_obs, vis_img = _prepare_obs(obs)
            actions, trajs = _query(policy_obs)
            action_buffers.append(actions)
            if collect_frames:
                traj_buffers.append(trajs)

            for step_in in range(2, 7):
                blended = np.array(action_buffers[0][step_in], dtype=np.float64, copy=True)
                blended[:3] = (
                    action_buffers[0][step_in][:3]
                    + action_buffers[1][step_in - 1][:3]
                    + action_buffers[2][step_in - 2][:3]
                ) / 3.0
                if collect_frames:
                    frame_img = vis_img if step_in == 2 else get_primary_image(obs)
                    traj_cur = None
                    if len(traj_buffers) >= 3:
                        traj_cur = np.array(traj_buffers[0][step_in], dtype=np.float64, copy=True)
                        traj_cur[:3] = (
                            traj_buffers[0][step_in][:3]
                            + traj_buffers[1][step_in - 1][:3]
                            + traj_buffers[2][step_in - 2][:3]
                        ) / 3.0
                    cur_idx = step_in - 2
                    _record_frame(
                        frames,
                        frame_img,
                        _build_temporal_vis_chunk(cur_idx, traj_cur),
                        True,
                        cfg.traj_rotation_repr,
                        current_step=cur_idx,
                    )
                obs, _, done, _ = _step_env(postprocess_libero_action(blended).tolist(), render_rgb=(step_in == 6))
                if done:
                    success = True
                    break
                t += 1

            if success:
                break

            policy_obs, vis_img = _prepare_obs(obs)
            actions, trajs = _query(policy_obs)
            action_buffers.append(actions)
            if collect_frames:
                traj_buffers.append(trajs)

            blended = np.array(action_buffers[0][7], dtype=np.float64, copy=True)
            blended[:3] = (action_buffers[0][7][:3] + action_buffers[1][6][:3] + action_buffers[2][0][:3]) / 3.0
            if collect_frames:
                traj_cur = None
                if len(traj_buffers) >= 3:
                    traj_cur = np.array(traj_buffers[0][7], dtype=np.float64, copy=True)
                    traj_cur[:3] = (traj_buffers[0][7][:3] + traj_buffers[1][6][:3] + traj_buffers[2][0][:3]) / 3.0
                _record_frame(
                    frames,
                    vis_img,
                    _build_temporal_vis_chunk(0, traj_cur),
                    True,
                    cfg.traj_rotation_repr,
                    current_step=0,
                )
            obs, _, done, _ = _step_env(postprocess_libero_action(blended).tolist(), render_rgb=True)
            if done:
                success = True
                break
            t += 1

            policy_obs, vis_img = _prepare_obs(obs)
            actions, trajs = _query(policy_obs)
            action_buffers.append(actions)
            if collect_frames:
                traj_buffers.append(trajs)

            blended = np.array(action_buffers[0][7], dtype=np.float64, copy=True)
            blended[:3] = (action_buffers[0][7][:3] + action_buffers[1][1][:3] + action_buffers[2][0][:3]) / 3.0
            if collect_frames:
                traj_cur = None
                if len(traj_buffers) >= 3:
                    traj_cur = np.array(traj_buffers[0][7], dtype=np.float64, copy=True)
                    traj_cur[:3] = (traj_buffers[0][7][:3] + traj_buffers[1][1][:3] + traj_buffers[2][0][:3]) / 3.0
                _record_frame(
                    frames,
                    vis_img,
                    _build_temporal_vis_chunk(0, traj_cur),
                    True,
                    cfg.traj_rotation_repr,
                    current_step=0,
                )
            obs, _, done, _ = _step_env(postprocess_libero_action(blended).tolist(), render_rgb=True)
            if done:
                success = True
                break
            t += 1

        if stats is not None:
            stats["num_queries"] = num_queries
            stats["num_steps"] = t
        return success, frames
    finally:
        if skip_render:
            for o_obj in rgb_obs_objs:
                o_obj._enabled = True
                o_obj._active = True


def _libero_worker_loop(
    worker_id: int,
    cfg: LiberoEvalConfig,
    suite_key: str,
    video_dir: str,
    timestamp: str,
    work_queue,
    event_queue,
    fixture_poses_by_task: Optional[Dict[int, Dict[int, Dict[str, object]]]] = None,
) -> None:
    """Persistent worker process: loads OASISPolicy once and runs LIBERO episodes from the coordinator."""
    env = None
    try:
        _set_seed(cfg.seed)
        unnorm_key = cfg.unnorm_key or cfg.task_suite_name
        policy = OASISPolicy(
            checkpoint_dir=cfg.pretrained_checkpoint,
            depth_ckpt_path=cfg.depth_ckpt_path,
            depth_encoder_name=cfg.depth_encoder_name,
            num_images_in_input=cfg.num_images_in_input,
            use_proprio=cfg.use_proprio,
            center_crop=cfg.center_crop,
            unnorm_key=unnorm_key,
            inference_dtype=cfg.inference_dtype,
            deterministic=cfg.deterministic,
        )

        task_suite = benchmark.get_benchmark_dict()[suite_key]()
        custom_init = None
        if cfg.initial_states_path != "DEFAULT":
            with open(cfg.initial_states_path, "r") as f:
                custom_init = json.load(f)

        event_queue.put({"type": "ready", "worker_id": worker_id})

        current_task_id: Optional[int] = None
        current_task = None
        task_description: Optional[str] = None
        init_states = None

        while True:
            job = work_queue.get()
            if job is None:
                break

            task_id, trial_idx, global_ep_id = job

            if task_id != current_task_id:
                if env is not None:
                    env.close()
                    del env
                    env = None
                current_task = task_suite.get_task(task_id)
                init_states = _task_init_states(task_suite, task_id)
                env, task_description = create_libero_env(current_task, resolution=cfg.env_img_res, seed=0)
                current_task_id = task_id

            if custom_init is not None:
                demo = custom_init[current_task.bddl_file][f"demo_{trial_idx}"]
                initial_state = np.array(demo["initial_state"])
            else:
                initial_state = init_states[trial_idx]

            t0 = time.time()
            ep_stats: Dict[str, int] = {}
            fixture_pose = (
                fixture_poses_by_task[task_id][trial_idx]
                if (fixture_poses_by_task is not None and task_id in fixture_poses_by_task)
                else None
            )
            _set_seed(cfg.seed)
            success, frames = run_episode(
                cfg,
                env,
                task_description,
                policy,
                initial_state=initial_state,
                stats=ep_stats,
                fixture_pose=fixture_pose,
            )

            mp4_path = None
            if cfg.save_rollout_video and frames:
                mp4_path = save_rollout_mp4(
                    frames, video_dir, global_ep_id, success, task_description, timestamp=timestamp
                )

            event_queue.put(
                {
                    "type": "result",
                    "worker_id": worker_id,
                    "task_id": task_id,
                    "trial_idx": trial_idx,
                    "global_ep_id": global_ep_id,
                    "task_description": task_description,
                    "success": bool(success),
                    "mp4_path": mp4_path,
                    "elapsed": time.time() - t0,
                    "num_queries": ep_stats.get("num_queries", 0),
                    "num_steps": ep_stats.get("num_steps", 0),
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
        if env is not None:
            try:
                env.close()
            except Exception:
                pass


def _run_libero_parallel(
    cfg: LiberoEvalConfig,
    suite_key: str,
    task_suite,
    selected_task_ids: List[int],
    selected_episode_ids: List[int],
    custom_init,
    video_dir: str,
    timestamp: str,
    log_file,
    tracker=None,
    fixture_poses_by_task: Optional[Dict[int, Dict[int, Dict[str, object]]]] = None,
    jsonl_file=None,
) -> Tuple[int, int]:
    """
    Parallel LIBERO evaluation using spawned workers and sticky-task work-stealing scheduling.

    Each worker caches its current task's MuJoCo environment across episodes to minimize environment
    re-creation overhead, and steals remaining episodes from other tasks once all tasks are started.
    """
    pending_episodes: Dict[int, deque] = {}
    task_descriptions: Dict[int, str] = {}
    task_total_episodes: Dict[int, int] = {}
    task_completed: Dict[int, int] = {}
    task_successes: Dict[int, int] = {}

    global_ep_counter = 0
    for task_id in selected_task_ids:
        task = task_suite.get_task(task_id)
        task_descriptions[task_id] = task.language
        ep_queue = deque()
        for trial_idx in selected_episode_ids:
            if custom_init is not None:
                demo = custom_init[task.bddl_file][f"demo_{trial_idx}"]
                if not demo["success"]:
                    continue
            global_ep_counter += 1
            ep_queue.append((trial_idx, global_ep_counter))

        pending_episodes[task_id] = ep_queue
        task_total_episodes[task_id] = len(ep_queue)
        task_completed[task_id] = 0
        task_successes[task_id] = 0

    total_scheduled = sum(task_total_episodes.values())
    if total_scheduled == 0:
        logger.warning("No episodes scheduled for LIBERO evaluation.")
        return 0, 0

    gpu_ids = _resolve_gpu_ids(cfg.gpu_ids)
    actual_num_workers = min(cfg.num_workers, total_scheduled)
    worker_gpu_map = [gpu_ids[i % len(gpu_ids)] for i in range(actual_num_workers)]

    header = (
        f"Launching {actual_num_workers} parallel LIBERO workers across GPUs {worker_gpu_map} "
        f"({len(selected_task_ids)} tasks, {total_scheduled} episodes total)"
    )
    logger.info(header)
    log_file.write(header + "\n")
    log_file.flush()

    started_tasks = set()

    def _pop_next_job(preferred_task_id: Optional[int]) -> Optional[Tuple[int, int, int]]:
        if preferred_task_id is not None and pending_episodes.get(preferred_task_id):
            trial_idx, gid = pending_episodes[preferred_task_id].popleft()
            return preferred_task_id, trial_idx, gid

        for tid in selected_task_ids:
            if tid not in started_tasks and pending_episodes[tid]:
                started_tasks.add(tid)
                trial_idx, gid = pending_episodes[tid].popleft()
                return tid, trial_idx, gid

        best_tid = None
        best_remaining = 0
        for tid in selected_task_ids:
            rem = len(pending_episodes[tid])
            if rem > best_remaining:
                best_remaining = rem
                best_tid = tid
        if best_tid is not None:
            started_tasks.add(best_tid)
            trial_idx, gid = pending_episodes[best_tid].popleft()
            return best_tid, trial_idx, gid

        return None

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
                target=_libero_worker_loop,
                args=(
                    worker_id,
                    cfg,
                    suite_key,
                    video_dir,
                    timestamp,
                    work_queues[worker_id],
                    event_queue,
                    fixture_poses_by_task,
                ),
                daemon=False,
            )
            proc.start()
            processes.append(proc)
    finally:
        if orig_cuda_visible is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = orig_cuda_visible

    total_episodes = 0
    total_successes = 0
    active_workers = set(range(actual_num_workers))
    ready_workers = set()
    pbar = tqdm.tqdm(total=total_scheduled, desc=f"LIBERO ({cfg.task_suite_name})", unit="ep")

    try:
        while total_episodes < total_scheduled:
            try:
                msg = event_queue.get(timeout=2.0)
            except queue.Empty:
                for wid in list(active_workers):
                    proc = processes[wid]
                    if not proc.is_alive() and proc.exitcode != 0:
                        raise RuntimeError(
                            f"LIBERO worker {wid} (GPU {worker_gpu_map[wid]}) exited unexpectedly with code "
                            f"{proc.exitcode} (possible OOM or EGL error)."
                        )
                continue

            msg_type = msg["type"]
            wid = msg["worker_id"]

            if msg_type == "error":
                raise RuntimeError(
                    f"LIBERO worker {wid} (GPU {worker_gpu_map[wid]}) raised an exception:\n{msg['traceback']}"
                )

            if msg_type == "ready":
                ready_workers.add(wid)
                tqdm.tqdm.write(
                    f"Worker {wid} ready on GPU {worker_gpu_map[wid]} ({len(ready_workers)}/{actual_num_workers})"
                )
                next_job = _pop_next_job(None)
                if next_job is not None:
                    work_queues[wid].put(next_job)
                else:
                    work_queues[wid].put(None)
                    active_workers.discard(wid)
                continue

            if msg_type == "result":
                tid = msg["task_id"]
                next_job = _pop_next_job(tid)
                if next_job is not None:
                    work_queues[wid].put(next_job)
                else:
                    work_queues[wid].put(None)
                    active_workers.discard(wid)

                success = msg["success"]
                total_episodes += 1
                task_completed[tid] += 1
                if success:
                    total_successes += 1
                    task_successes[tid] += 1

                log_file.write(
                    f"[Worker {wid} | Task {tid:02d} Ep {msg['trial_idx']:02d} | {msg['elapsed']:.1f}s] "
                    f"Success: {success} | Total: {total_successes}/{total_episodes} "
                    f"({total_successes / total_episodes * 100:.1f}%) | {msg['task_description']}\n"
                )
                if msg["mp4_path"] is not None:
                    log_file.write(f"Saved rollout MP4 at path {msg['mp4_path']}\n")
                log_file.flush()
                _write_episode_jsonl(
                    jsonl_file,
                    {
                        "task_id": tid,
                        "trial_idx": msg["trial_idx"],
                        "global_ep_id": msg["global_ep_id"],
                        "task_description": msg["task_description"],
                        "success": bool(success),
                        "num_steps": int(msg.get("num_steps", 0)),
                        "num_queries": int(msg.get("num_queries", 0)),
                        "elapsed_s": round(float(msg["elapsed"]), 3),
                        "worker_id": wid,
                        "mode": "parallel_b1",
                        "mp4_path": msg["mp4_path"],
                    },
                )

                pbar.update(1)
                pbar.set_postfix_str(
                    f"SR={total_successes / total_episodes * 100:.1f}% ({total_successes}/{total_episodes})"
                )

                if task_completed[tid] == task_total_episodes[tid]:
                    sr = task_successes[tid] / max(1, task_completed[tid])
                    task_msg = (
                        f"Task {tid:02d} ({task_descriptions[tid]}): "
                        f"{task_successes[tid]}/{task_completed[tid]} ({sr * 100:.1f}%)"
                    )
                    tqdm.tqdm.write(task_msg)
                    log_file.write(task_msg + "\n")
                    log_file.flush()
                    if tracker is not None:
                        tracker.log(
                            {
                                f"success_rate/{task_descriptions[tid]}": sr,
                                f"num_episodes/{task_descriptions[tid]}": task_completed[tid],
                            }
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

    logger.info("Per-task summary:")
    log_file.write("\nPer-task summary:\n")
    for tid in selected_task_ids:
        t_ep = task_completed[tid]
        t_succ = task_successes[tid]
        t_sr = t_succ / max(1, t_ep)
        line = f"  Task {tid:02d}: {t_succ:2d}/{t_ep:2d} ({t_sr * 100:5.1f}%) | {task_descriptions[tid]}"
        logger.info(line)
        log_file.write(line + "\n")
    log_file.flush()

    return total_episodes, total_successes


def _libero_centralized_sim_worker(
    worker_id: int,
    cfg: LiberoEvalConfig,
    suite_key: str,
    video_dir: str,
    timestamp: str,
    work_queue,
    event_queue,
    infer_req_queue,
    resp_recv_conn,
    shm_spec: Dict[str, object],
    proprio_norm_stats: Optional[Dict[str, object]],
    fixture_poses_by_task: Optional[Dict[int, Dict[int, Dict[str, object]]]] = None,
) -> None:
    """Simulation + CPU preprocessing worker for centralized single-GPU dynamic-batch inference."""
    env = None
    shm_handles = []
    try:
        import tensorflow as tf
        from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor

        try:
            tf.config.threading.set_intra_op_parallelism_threads(1)
            tf.config.threading.set_inter_op_parallelism_threads(1)
        except Exception:
            pass

        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)

        num_slots = int(shm_spec["num_slots"])
        pv_channels = int(shm_spec["pv_channels"])
        img_size = int(shm_spec["img_size"])
        action_chunk = int(shm_spec["action_chunk"])
        action_dim = int(shm_spec["action_dim"])
        proprio_dim = int(shm_spec["proprio_dim"])
        pv_dtype_tag = str(shm_spec["pv_dtype_tag"])

        pv_shm = shared_memory.SharedMemory(name=str(shm_spec["pv_name"]))
        rgb_shm = shared_memory.SharedMemory(name=str(shm_spec["rgb_name"]))
        proprio_shm = shared_memory.SharedMemory(name=str(shm_spec["proprio_name"]))
        act_shm = shared_memory.SharedMemory(name=str(shm_spec["act_name"]))
        traj_shm = shared_memory.SharedMemory(name=str(shm_spec["traj_name"]))
        shm_handles = [pv_shm, rgb_shm, proprio_shm, act_shm, traj_shm]

        pv_np_dtype = {"float32": np.float32, "float16": np.float16, "bfloat16": np.uint16}[pv_dtype_tag]
        pv_buf = np.ndarray((num_slots, pv_channels, img_size, img_size), dtype=pv_np_dtype, buffer=pv_shm.buf)
        rgb_buf = np.ndarray((num_slots, img_size, img_size, 3), dtype=np.uint8, buffer=rgb_shm.buf)
        proprio_buf = np.ndarray((num_slots, proprio_dim), dtype=np.float64, buffer=proprio_shm.buf)
        act_buf = np.ndarray((num_slots, action_chunk, action_dim), dtype=np.float64, buffer=act_shm.buf)
        traj_buf = np.ndarray((num_slots, action_chunk, action_dim), dtype=np.float64, buffer=traj_shm.buf)

        img_processor = PrismaticImageProcessor.from_pretrained(cfg.pretrained_checkpoint)

        task_suite = benchmark.get_benchmark_dict()[suite_key]()
        custom_init = None
        if cfg.initial_states_path != "DEFAULT":
            with open(cfg.initial_states_path, "r") as f:
                custom_init = json.load(f)

        event_queue.put({"type": "ready", "worker_id": worker_id})

        current_task_id: Optional[int] = None
        current_task = None
        task_description: Optional[str] = None
        init_states = None
        req_seq = 0

        def _remote_query_policy(policy_obs: dict):
            nonlocal req_seq
            raw_images = [policy_obs["full_image"]]
            if cfg.num_images_in_input > 1:
                raw_images.extend(policy_obs[k] for k in policy_obs.keys() if "wrist" in k and policy_obs[k] is not None)
            pil_images = prepare_images_for_policy(raw_images, center_crop=cfg.center_crop)
            primary_pil = pil_images[0]

            pv_tensors = [img_processor.apply_transform(img.convert("RGB")) for img in pil_images]
            pv_cat = torch.cat(pv_tensors, dim=0)
            if pv_dtype_tag == "float32":
                pv_buf[worker_id] = pv_cat.to(torch.float32).numpy()
            elif pv_dtype_tag == "float16":
                pv_buf[worker_id] = pv_cat.to(torch.float16).numpy()
            else:
                pv_buf[worker_id] = pv_cat.to(torch.bfloat16).view(torch.uint16).numpy()
            rgb_buf[worker_id] = np.asarray(primary_pil.convert("RGB"), dtype=np.uint8)

            if cfg.use_proprio and proprio_norm_stats is not None and policy_obs.get("state") is not None:
                proprio_buf[worker_id] = normalize_proprio(
                    np.asarray(policy_obs["state"], dtype=np.float32), proprio_norm_stats
                )

            req_seq += 1
            infer_req_queue.put((worker_id, current_task_id, req_seq, time.perf_counter()))
            reply_seq = resp_recv_conn.recv()
            if reply_seq is None:
                raise RuntimeError(f"Worker {worker_id}: centralized inference server terminated.")
            if reply_seq != req_seq:
                raise RuntimeError(f"Worker {worker_id}: reply seq mismatch ({reply_seq} != {req_seq}).")

            actions = act_buf[worker_id].copy()
            trajs = traj_buf[worker_id].copy()
            horizon = min(len(actions), cfg.num_open_loop_steps)
            return [actions[i] for i in range(horizon)], [trajs[i] for i in range(horizon)]

        while True:
            job = work_queue.get()
            if job is None:
                break

            task_id, trial_idx, global_ep_id = job

            if task_id != current_task_id:
                if env is not None:
                    env.close()
                    del env
                    env = None
                current_task = task_suite.get_task(task_id)
                init_states = _task_init_states(task_suite, task_id)
                env, task_description = create_libero_env(current_task, resolution=cfg.env_img_res, seed=0)
                current_task_id = task_id

            if custom_init is not None:
                demo = custom_init[current_task.bddl_file][f"demo_{trial_idx}"]
                initial_state = np.array(demo["initial_state"])
            else:
                initial_state = init_states[trial_idx]

            t0 = time.time()
            ep_stats: Dict[str, int] = {}
            fixture_pose = (
                fixture_poses_by_task[task_id][trial_idx]
                if (fixture_poses_by_task is not None and task_id in fixture_poses_by_task)
                else None
            )
            random.seed(cfg.seed)
            np.random.seed(cfg.seed)
            torch.manual_seed(cfg.seed)
            success, frames = run_episode(
                cfg,
                env,
                task_description,
                policy=None,
                initial_state=initial_state,
                stats=ep_stats,
                policy_query_fn=_remote_query_policy,
                fixture_pose=fixture_pose,
            )

            mp4_path = None
            if cfg.save_rollout_video and frames:
                mp4_path = save_rollout_mp4(
                    frames, video_dir, global_ep_id, success, task_description, timestamp=timestamp
                )

            event_queue.put(
                {
                    "type": "result",
                    "worker_id": worker_id,
                    "task_id": task_id,
                    "trial_idx": trial_idx,
                    "global_ep_id": global_ep_id,
                    "task_description": task_description,
                    "success": bool(success),
                    "mp4_path": mp4_path,
                    "elapsed": time.time() - t0,
                    "num_queries": ep_stats.get("num_queries", 0),
                    "num_steps": ep_stats.get("num_steps", 0),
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
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        for shm in shm_handles:
            try:
                shm.close()
            except Exception:
                pass


def _run_libero_centralized_batch(
    cfg: LiberoEvalConfig,
    suite_key: str,
    task_suite,
    selected_task_ids: List[int],
    selected_episode_ids: List[int],
    custom_init,
    video_dir: str,
    timestamp: str,
    log_file,
    tracker=None,
    fixture_poses_by_task: Optional[Dict[int, Dict[int, Dict[str, object]]]] = None,
    jsonl_file=None,
) -> Tuple[int, int]:
    """
    Centralized single-GPU dynamic-batch LIBERO evaluation.

    Loads ONE OASISPolicy on GPU in the main process while `num_workers` simulation workers
    run MuJoCo + CPU image preprocessing in parallel and communicate via zero-copy SharedMemory
    slots. The main GPU loop dynamically batches ready requests up to `cfg.max_batch_size`,
    flushing early on `cfg.batch_timeout_ms` or when all active workers have submitted.
    """
    from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor

    pending_episodes: Dict[int, deque] = {}
    task_descriptions: Dict[int, str] = {}
    task_total_episodes: Dict[int, int] = {}
    task_completed: Dict[int, int] = {}
    task_successes: Dict[int, int] = {}

    global_ep_counter = 0
    for task_id in selected_task_ids:
        task = task_suite.get_task(task_id)
        task_descriptions[task_id] = task.language
        ep_queue = deque()
        for trial_idx in selected_episode_ids:
            if custom_init is not None:
                demo = custom_init[task.bddl_file][f"demo_{trial_idx}"]
                if not demo["success"]:
                    continue
            global_ep_counter += 1
            ep_queue.append((trial_idx, global_ep_counter))

        pending_episodes[task_id] = ep_queue
        task_total_episodes[task_id] = len(ep_queue)
        task_completed[task_id] = 0
        task_successes[task_id] = 0

    total_scheduled = sum(task_total_episodes.values())
    if total_scheduled == 0:
        logger.warning("No episodes scheduled for LIBERO evaluation.")
        return 0, 0

    gpu_ids = _resolve_gpu_ids(cfg.gpu_ids)
    server_gpu_id = gpu_ids[0]
    actual_num_workers = min(cfg.num_workers, total_scheduled)

    # Probe image processor channel count and local proprio norm stats so simulation workers
    # can spawn concurrently with GPU model loading.
    img_proc_probe = PrismaticImageProcessor.from_pretrained(cfg.pretrained_checkpoint)
    channels_per_image = 6 if img_proc_probe.use_fused_vision_backbone else 3
    pv_channels = channels_per_image * cfg.num_images_in_input
    img_size = OASIS_IMAGE_SIZE
    action_chunk = NUM_ACTIONS_CHUNK
    action_dim = ACTION_DIM
    proprio_dim = PROPRIO_DIM

    unnorm_key = cfg.unnorm_key or cfg.task_suite_name
    proprio_norm_stats = None
    local_stats_path = os.path.join(str(cfg.pretrained_checkpoint), "dataset_statistics.json")
    policy_loaded_early: Optional[OASISPolicy] = None
    if os.path.isfile(local_stats_path):
        with open(local_stats_path, "r") as f:
            local_norm_stats = json.load(f)
        resolved_key = None
        for candidate in (
            unnorm_key,
            f"{unnorm_key}_w_traj",
            f"{unnorm_key}_no_noops",
            f"{unnorm_key}_w_traj_no_noops",
        ):
            if candidate in local_norm_stats:
                resolved_key = candidate
                break
        if resolved_key is None and len(local_norm_stats) == 1:
            resolved_key = next(iter(local_norm_stats.keys()))
        if cfg.use_proprio and resolved_key in local_norm_stats:
            proprio_norm_stats = local_norm_stats[resolved_key]["proprio"]
    else:
        policy_loaded_early = OASISPolicy(
            checkpoint_dir=cfg.pretrained_checkpoint,
            depth_ckpt_path=cfg.depth_ckpt_path,
            depth_encoder_name=cfg.depth_encoder_name,
            num_images_in_input=cfg.num_images_in_input,
            use_proprio=cfg.use_proprio,
            center_crop=cfg.center_crop,
            unnorm_key=unnorm_key,
            inference_dtype=cfg.inference_dtype,
            deterministic=cfg.deterministic,
        )
        if cfg.use_proprio:
            proprio_norm_stats = policy_loaded_early.norm_stats[policy_loaded_early.unnorm_key]["proprio"]

    _, model_torch_dtype, _ = configure_inference_backend(cfg.inference_dtype, deterministic=cfg.deterministic)
    if model_torch_dtype == torch.float32:
        pv_dtype_tag, pv_np_dtype, staging_pv_dtype = "float32", np.float32, torch.float32
    elif model_torch_dtype == torch.float16:
        pv_dtype_tag, pv_np_dtype, staging_pv_dtype = "float16", np.float16, torch.float16
    else:
        pv_dtype_tag, pv_np_dtype, staging_pv_dtype = "bfloat16", np.uint16, torch.uint16

    header = (
        f"Launching centralized batch LIBERO eval: 1 model on GPU {server_gpu_id} "
        f"(dtype={cfg.inference_dtype}), {actual_num_workers} sim workers, "
        f"max_batch_size={cfg.max_batch_size}, batch_timeout_ms={cfg.batch_timeout_ms:.1f} "
        f"({len(selected_task_ids)} tasks, {total_scheduled} episodes total)"
    )
    logger.info(header)
    log_file.write(header + "\n")
    log_file.flush()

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
    orig_lp_threads = os.environ.get("LP_NUM_THREADS")
    is_osmesa = os.environ.get("MUJOCO_GL", "").strip().lower() == "osmesa"
    try:
        if is_osmesa:
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
            if orig_lp_threads is None:
                os.environ["LP_NUM_THREADS"] = "2"
        elif server_gpu_id is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(server_gpu_id)
        for worker_id in range(actual_num_workers):
            proc = ctx.Process(
                target=_libero_centralized_sim_worker,
                args=(
                    worker_id,
                    cfg,
                    suite_key,
                    video_dir,
                    timestamp,
                    work_queues[worker_id],
                    event_queue,
                    infer_req_queue,
                    resp_recv_conns[worker_id],
                    shm_spec,
                    proprio_norm_stats,
                    fixture_poses_by_task,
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
        if orig_lp_threads is None:
            os.environ.pop("LP_NUM_THREADS", None)
        else:
            os.environ["LP_NUM_THREADS"] = orig_lp_threads

    started_tasks = set()
    task_elapsed_sum: Dict[int, float] = {tid: 0.0 for tid in selected_task_ids}
    task_elapsed_cnt: Dict[int, int] = {tid: 0 for tid in selected_task_ids}

    def _pop_next_job(preferred_task_id: Optional[int]) -> Optional[Tuple[int, int, int]]:
        if preferred_task_id is not None and pending_episodes.get(preferred_task_id):
            trial_idx, gid = pending_episodes[preferred_task_id].popleft()
            return preferred_task_id, trial_idx, gid

        for tid in selected_task_ids:
            if tid not in started_tasks and pending_episodes[tid]:
                started_tasks.add(tid)
                trial_idx, gid = pending_episodes[tid].popleft()
                return tid, trial_idx, gid

        total_cnt = sum(task_elapsed_cnt.values())
        default_avg_s = sum(task_elapsed_sum.values()) / total_cnt if total_cnt > 0 else 30.0
        best_tid = None
        best_score = 0.0
        for tid in selected_task_ids:
            rem = len(pending_episodes[tid])
            if rem <= 0:
                continue
            avg_s = task_elapsed_sum[tid] / task_elapsed_cnt[tid] if task_elapsed_cnt[tid] > 0 else default_avg_s
            score = rem * avg_s
            if score > best_score:
                best_score = score
                best_tid = tid
        if best_tid is not None:
            started_tasks.add(best_tid)
            trial_idx, gid = pending_episodes[best_tid].popleft()
            return best_tid, trial_idx, gid

        return None

    state_lock = threading.Lock()
    state = {
        "total_episodes": 0,
        "total_successes": 0,
        "total_queries": 0,
        "total_env_steps": 0,
        "in_flight_workers": 0,
        "first_ready_time": None,
        "all_ready_time": None,
        "error": None,
    }
    done_event = threading.Event()
    pbar = tqdm.tqdm(total=total_scheduled, desc=f"LIBERO-Batch ({cfg.task_suite_name})", unit="ep")

    def _coordinator_thread() -> None:
        active_workers = set(range(actual_num_workers))
        ready_workers = set()
        try:
            while state["total_episodes"] < total_scheduled and not done_event.is_set():
                try:
                    msg = event_queue.get(timeout=1.0)
                except queue.Empty:
                    for wid in list(active_workers):
                        proc = processes[wid]
                        if not proc.is_alive() and proc.exitcode != 0:
                            raise RuntimeError(
                                f"LIBERO sim worker {wid} exited unexpectedly with code {proc.exitcode}."
                            )
                    continue

                msg_type = msg["type"]
                wid = msg["worker_id"]

                if msg_type == "error":
                    raise RuntimeError(f"LIBERO sim worker {wid} raised an exception:\n{msg['traceback']}")

                if msg_type == "ready":
                    now = time.time()
                    ready_workers.add(wid)
                    with state_lock:
                        if state["first_ready_time"] is None:
                            state["first_ready_time"] = now
                        if len(ready_workers) == actual_num_workers:
                            state["all_ready_time"] = now
                    next_job = _pop_next_job(None)
                    if next_job is not None:
                        with state_lock:
                            state["in_flight_workers"] += 1
                        work_queues[wid].put(next_job)
                    else:
                        work_queues[wid].put(None)
                        active_workers.discard(wid)
                    continue

                if msg_type == "result":
                    tid = msg["task_id"]
                    task_elapsed_sum[tid] += float(msg.get("elapsed", 0.0))
                    task_elapsed_cnt[tid] += 1
                    next_job = _pop_next_job(tid)
                    if next_job is not None:
                        work_queues[wid].put(next_job)
                    else:
                        work_queues[wid].put(None)
                        active_workers.discard(wid)
                        with state_lock:
                            state["in_flight_workers"] = max(0, state["in_flight_workers"] - 1)

                    success = msg["success"]
                    with state_lock:
                        state["total_episodes"] += 1
                        state["total_queries"] += int(msg.get("num_queries", 0))
                        state["total_env_steps"] += int(msg.get("num_steps", 0))
                        if success:
                            state["total_successes"] += 1
                        tot_ep = state["total_episodes"]
                        tot_succ = state["total_successes"]

                    task_completed[tid] += 1
                    if success:
                        task_successes[tid] += 1

                    log_file.write(
                        f"[Worker {wid} | Task {tid:02d} Ep {msg['trial_idx']:02d} | {msg['elapsed']:.1f}s] "
                        f"Success: {success} | Total: {tot_succ}/{tot_ep} "
                        f"({tot_succ / tot_ep * 100:.1f}%) | {msg['task_description']}\n"
                    )
                    if msg["mp4_path"] is not None:
                        log_file.write(f"Saved rollout MP4 at path {msg['mp4_path']}\n")
                    log_file.flush()
                    _write_episode_jsonl(
                        jsonl_file,
                        {
                            "task_id": tid,
                            "trial_idx": msg["trial_idx"],
                            "global_ep_id": msg["global_ep_id"],
                            "task_description": msg["task_description"],
                            "success": bool(success),
                            "num_steps": int(msg.get("num_steps", 0)),
                            "num_queries": int(msg.get("num_queries", 0)),
                            "elapsed_s": round(float(msg["elapsed"]), 3),
                            "worker_id": wid,
                            "mode": "centralized_batch",
                            "mp4_path": msg["mp4_path"],
                        },
                    )

                    pbar.update(1)
                    pbar.set_postfix_str(f"SR={tot_succ / tot_ep * 100:.1f}% ({tot_succ}/{tot_ep})")

                    if task_completed[tid] == task_total_episodes[tid]:
                        sr = task_successes[tid] / max(1, task_completed[tid])
                        task_msg = (
                            f"Task {tid:02d} ({task_descriptions[tid]}): "
                            f"{task_successes[tid]}/{task_completed[tid]} ({sr * 100:.1f}%)"
                        )
                        tqdm.tqdm.write(task_msg)
                        log_file.write(task_msg + "\n")
                        log_file.flush()
                        if tracker is not None:
                            tracker.log(
                                {
                                    f"success_rate/{task_descriptions[tid]}": sr,
                                    f"num_episodes/{task_descriptions[tid]}": task_completed[tid],
                                }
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

    # Start coordinator immediately so workers create MuJoCo envs & queue first obs while GPU model loads
    coord_thread = threading.Thread(target=_coordinator_thread, daemon=True)
    coord_thread.start()

    batch_size_hist: Counter = Counter()
    form_wait_ms_list: List[float] = []
    req_queue_wait_ms_list: List[float] = []
    gpu_fwd_ms_list: List[float] = []
    timeout_s = cfg.batch_timeout_ms / 1000.0
    first_batch_time: Optional[float] = None
    last_batch_time: Optional[float] = None
    infer_loop_start_time: Optional[float] = None

    try:
        if policy_loaded_early is not None:
            policy = policy_loaded_early
        else:
            local_gpu_idx = _resolve_local_gpu_index(server_gpu_id)
            if local_gpu_idx is not None:
                torch.cuda.set_device(local_gpu_idx)
            policy = OASISPolicy(
                checkpoint_dir=cfg.pretrained_checkpoint,
                depth_ckpt_path=cfg.depth_ckpt_path,
                depth_encoder_name=cfg.depth_encoder_name,
                num_images_in_input=cfg.num_images_in_input,
                use_proprio=cfg.use_proprio,
                center_crop=cfg.center_crop,
                unnorm_key=unnorm_key,
                inference_dtype=cfg.inference_dtype,
                deterministic=cfg.deterministic,
            )

        device = policy.device
        pad_token_id = policy.processor.tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = policy.processor.tokenizer.eos_token_id

        prompt_tokens_by_task: Dict[int, torch.LongTensor] = {}
        for tid in selected_task_ids:
            prompt_str = build_qwen_prompt(task_descriptions[tid])
            prompt_tokens_by_task[tid] = policy.processor.tokenizer(prompt_str, return_tensors="pt")[
                "input_ids"
            ].squeeze(0)
        fixed_max_prompt_len = max(int(t.numel()) for t in prompt_tokens_by_task.values())

        compiled_lm = None
        if cfg.compile_lm and device.type == "cuda":
            lm_target = (
                policy.vlm.language_model.model
                if hasattr(policy.vlm.language_model, "model")
                else policy.vlm.language_model
            )
            compiled_lm = torch.compile(lm_target, mode="default")
            with torch.inference_mode():
                dummy_pv = torch.zeros(
                    (cfg.max_batch_size, pv_channels, img_size, img_size), device=device, dtype=model_torch_dtype
                )
                dummy_rgb = torch.zeros(
                    (cfg.max_batch_size, 3, img_size, img_size), device=device, dtype=model_torch_dtype
                )
                dummy_proprio = (
                    torch.zeros((cfg.max_batch_size, proprio_dim), device=device, dtype=torch.float32)
                    if cfg.use_proprio
                    else None
                )
                sample_tids = [selected_task_ids[i % len(selected_task_ids)] for i in range(cfg.max_batch_size)]
                dummy_prompts = [prompt_tokens_by_task[tid] for tid in sample_tids]
                policy.predict_batch(
                    prompt_input_ids=dummy_prompts,
                    pixel_values=dummy_pv,
                    rgb_images=dummy_rgb,
                    proprio=dummy_proprio,
                    pad_token_id=pad_token_id,
                    fixed_max_prompt_len=fixed_max_prompt_len,
                    compiled_language_model=compiled_lm,
                )
                torch.cuda.synchronize()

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

        infer_loop_start_time = time.time()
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
                form_wait_ms_list.append((t_batch_ready - t_first_pop) * 1000.0)

                wids = []
                prompt_ids_list = []
                for wid, tid, seq, t_submit in batch:
                    wids.append(wid)
                    prompt_ids_list.append(prompt_tokens_by_task[tid])
                    req_queue_wait_ms_list.append((t_batch_ready - t_submit) * 1000.0)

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

                use_compiled = (compiled_lm is not None) and (bsz == cfg.max_batch_size)
                actions_np, trajs_np = policy.predict_batch(
                    prompt_input_ids=prompt_ids_list,
                    pixel_values=pv_gpu,
                    rgb_images=rgb_gpu,
                    proprio=proprio_gpu,
                    pad_token_id=pad_token_id,
                    fixed_max_prompt_len=fixed_max_prompt_len if use_compiled else None,
                    compiled_language_model=compiled_lm if use_compiled else None,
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

    total_episodes = state["total_episodes"]
    total_successes = state["total_successes"]
    total_queries = state["total_queries"]
    total_env_steps = state["total_env_steps"]
    first_ready_time = state["first_ready_time"]

    logger.info("Per-task summary:")
    log_file.write("\nPer-task summary:\n")
    for tid in selected_task_ids:
        t_ep = task_completed[tid]
        t_succ = task_successes[tid]
        t_sr = t_succ / max(1, t_ep)
        line = f"  Task {tid:02d}: {t_succ:2d}/{t_ep:2d} ({t_sr * 100:5.1f}%) | {task_descriptions[tid]}"
        logger.info(line)
        log_file.write(line + "\n")

    if total_episodes > 0:
        avg_q = total_queries / total_episodes
        avg_steps = total_env_steps / total_episodes
        rollout_start = (
            max(first_ready_time, infer_loop_start_time)
            if (first_ready_time is not None and infer_loop_start_time is not None)
            else (infer_loop_start_time or first_ready_time)
        )
        rollout_s = time.time() - rollout_start if rollout_start is not None else 0.0
        rollout_ep_min = total_episodes / (rollout_s / 60.0) if rollout_s > 0 else 0.0
        eff_obs_s = total_queries / rollout_s if rollout_s > 0 else 0.0
        q_line = (
            f"Query stats: total_queries={total_queries}, avg_queries/ep={avg_q:.2f}, "
            f"avg_steps/ep={avg_steps:.1f}, rollout_only={rollout_s:.1f}s ({rollout_ep_min:.2f} ep/min), "
            f"effective_obs/s={eff_obs_s:.2f}"
        )
        logger.info(q_line)
        log_file.write(q_line + "\n")

    if batch_size_hist:
        total_batches = sum(batch_size_hist.values())
        total_batched_reqs = sum(b * c for b, c in batch_size_hist.items())
        mean_bsz = total_batched_reqs / total_batches
        hist_str = "{" + ", ".join(f"{b}: {batch_size_hist[b]}" for b in sorted(batch_size_hist)) + "}"
        fw = np.array(form_wait_ms_list, dtype=np.float64)
        qw = np.array(req_queue_wait_ms_list, dtype=np.float64)
        gf = np.array(gpu_fwd_ms_list, dtype=np.float64)
        span_s = (last_batch_time - first_batch_time) if (first_batch_time and last_batch_time) else 0.0
        gpu_busy_pct = (gf.sum() / 1000.0) / span_s * 100.0 if span_s > 0 else 0.0
        b_line = (
            f"Batch stats: total_batches={total_batches}, total_reqs={total_batched_reqs}, "
            f"mean_batch_size={mean_bsz:.2f}, batch_size_hist={hist_str}"
        )
        l_line = (
            f"Latency stats: form_wait_ms(mean/p50/p95/max)={fw.mean():.2f}/{np.percentile(fw, 50):.2f}/"
            f"{np.percentile(fw, 95):.2f}/{fw.max():.2f} | "
            f"req_queue_wait_ms(mean/p50/p95/max)={qw.mean():.2f}/{np.percentile(qw, 50):.2f}/"
            f"{np.percentile(qw, 95):.2f}/{qw.max():.2f} | "
            f"gpu_fwd_ms(mean/total_s)={gf.mean():.2f}/{gf.sum()/1000.0:.2f}s | gpu_busy={gpu_busy_pct:.1f}%"
        )
        logger.info(b_line)
        logger.info(l_line)
        log_file.write(b_line + "\n")
        log_file.write(l_line + "\n")
    log_file.flush()

    return total_episodes, total_successes


@draccus.wrap()
def evaluate(cfg: LiberoEvalConfig) -> float:
    assert cfg.num_workers >= 1, f"num_workers must be >= 1, got {cfg.num_workers}"
    cfg.traj_rotation_repr = resolve_traj_rotation_repr(cfg.pretrained_checkpoint, cfg.traj_rotation_repr)
    _set_seed(cfg.seed)
    canonical_dtype, _, backend_state = configure_inference_backend(
        cfg.inference_dtype, deterministic=cfg.deterministic
    )
    eval_start = time.time()

    suite_key = _base_suite_name(cfg.task_suite_name)
    assert suite_key in [s.value for s in TaskSuite], f"Invalid task_suite_name: {cfg.task_suite_name}"

    timestamp = time.strftime("%Y_%m_%d-%H_%M_%S")
    run_id = f"EVAL-{cfg.task_suite_name}-seed{cfg.seed}-{timestamp}"
    if cfg.run_id_note:
        run_id += f"--{cfg.run_id_note}"

    os.makedirs(cfg.local_log_dir, exist_ok=True)
    log_path = os.path.join(cfg.local_log_dir, f"{run_id}.txt")
    jsonl_path = os.path.join(cfg.local_log_dir, f"{run_id}.jsonl")
    video_dir = os.path.join(cfg.local_log_dir, "rollouts", cfg.save_version, run_id)

    tracker = None
    if cfg.use_swanlab:
        import swanlab

        swanlab.init(workspace=cfg.swanlab_entity, project=cfg.swanlab_project, experiment_name=run_id)
        tracker = swanlab

    task_suite = benchmark.get_benchmark_dict()[suite_key]()
    selected_task_ids = _parse_task_ids(cfg.task_ids, task_suite.n_tasks)
    selected_episode_ids = _parse_episode_ids(cfg.episode_ids, cfg.num_trials_per_task)

    custom_init = None
    if cfg.initial_states_path != "DEFAULT":
        with open(cfg.initial_states_path, "r") as f:
            custom_init = json.load(f)

    # Pure sequential serial runs naturally match OpenVLA/LIBERO `env.seed(0)` resets without pre-sampling.
    use_native_serial_resets = (
        (not cfg.centralized_batch_inference)
        and (cfg.num_workers == 1)
        and (custom_init is None)
        and (selected_episode_ids == list(range(len(selected_episode_ids))))
    )
    fixture_poses_by_task: Optional[Dict[int, Dict[int, Dict[str, object]]]] = None
    if not use_native_serial_resets:
        t_fix = time.time()
        max_ep_count = max(selected_episode_ids) + 1
        if len(selected_task_ids) <= 1:
            fixture_poses_by_task = {
                tid: collect_sequential_fixture_poses(task_suite.get_task(tid), max_ep_count, seed=0)
                for tid in selected_task_ids
            }
        else:
            n_fix_workers = min(len(selected_task_ids), 10)
            with mp.get_context("spawn").Pool(processes=n_fix_workers) as pool:
                pairs = pool.map(
                    _collect_task_sequential_fixtures_worker,
                    [(suite_key, tid, max_ep_count) for tid in selected_task_ids],
                )
            fixture_poses_by_task = dict(pairs)
        logger.info(
            f"Pre-sampled standard LIBERO env.seed(0) fixture poses for {len(selected_task_ids)} tasks "
            f"(up to {max_ep_count} episodes each) in {time.time() - t_fix:.2f}s"
        )

    collect_frames_flag = cfg.save_rollout_video
    effective_lazy_rgb = ((not collect_frames_flag) if cfg.lazy_rgb is None else bool(cfg.lazy_rgb)) and (
        not collect_frames_flag
    )
    run_meta = {
        "suite": cfg.task_suite_name,
        "seed": cfg.seed,
        "scene_protocol": "sequential",
        "inference_dtype": canonical_dtype,
        "deterministic": cfg.deterministic,
        "lazy_rgb": effective_lazy_rgb,
        "save_rollout_video": cfg.save_rollout_video,
        "traj_rotation_repr": cfg.traj_rotation_repr,
        "centralized_batch_inference": cfg.centralized_batch_inference,
        "num_workers": cfg.num_workers,
        "max_batch_size": cfg.max_batch_size if cfg.centralized_batch_inference else 1,
        "compile_lm": cfg.compile_lm,
        "selected_task_ids": selected_task_ids,
        "selected_episode_ids_count": len(selected_episode_ids),
        "checkpoint": str(cfg.pretrained_checkpoint),
        "depth_ckpt": str(cfg.depth_ckpt_path),
    }
    env_versions = _collect_env_versions()

    with open(log_path, "w") as log_file, open(jsonl_path, "w") as jsonl_file:
        log_file.write(f"Evaluation seed: {cfg.seed}\nCheckpoint: {cfg.pretrained_checkpoint}\n")
        log_file.write(f"RunConfig: {json.dumps(run_meta, ensure_ascii=False)}\n")
        log_file.write(f"BackendState: {json.dumps(backend_state, ensure_ascii=False)}\n")
        log_file.write(f"EnvVersions: {json.dumps(env_versions, ensure_ascii=False)}\n")
        log_file.flush()

        if cfg.centralized_batch_inference:
            total_episodes, total_successes = _run_libero_centralized_batch(
                cfg,
                suite_key,
                task_suite,
                selected_task_ids,
                selected_episode_ids,
                custom_init,
                video_dir,
                timestamp,
                log_file,
                tracker,
                fixture_poses_by_task=fixture_poses_by_task,
                jsonl_file=jsonl_file,
            )
        elif cfg.num_workers > 1:
            total_episodes, total_successes = _run_libero_parallel(
                cfg,
                suite_key,
                task_suite,
                selected_task_ids,
                selected_episode_ids,
                custom_init,
                video_dir,
                timestamp,
                log_file,
                tracker,
                fixture_poses_by_task=fixture_poses_by_task,
                jsonl_file=jsonl_file,
            )
        else:
            unnorm_key = cfg.unnorm_key or cfg.task_suite_name
            policy = OASISPolicy(
                checkpoint_dir=cfg.pretrained_checkpoint,
                depth_ckpt_path=cfg.depth_ckpt_path,
                depth_encoder_name=cfg.depth_encoder_name,
                num_images_in_input=cfg.num_images_in_input,
                use_proprio=cfg.use_proprio,
                center_crop=cfg.center_crop,
                unnorm_key=unnorm_key,
                inference_dtype=cfg.inference_dtype,
                deterministic=cfg.deterministic,
            )

            total_episodes = 0
            total_successes = 0

            for task_id in tqdm.tqdm(selected_task_ids):
                task = task_suite.get_task(task_id)
                init_states = _task_init_states(task_suite, task_id)
                env, task_description = create_libero_env(task, resolution=cfg.env_img_res, seed=0)

                task_episodes = 0
                task_successes = 0

                for trial_idx in tqdm.tqdm(selected_episode_ids, leave=False):
                    if custom_init is not None:
                        demo = custom_init[task.bddl_file][f"demo_{trial_idx}"]
                        if not demo["success"]:
                            continue
                        initial_state = np.array(demo["initial_state"])
                    else:
                        initial_state = init_states[trial_idx]

                    t0 = time.time()
                    ep_stats: Dict[str, int] = {}
                    fixture_pose = (
                        fixture_poses_by_task[task_id][trial_idx]
                        if (fixture_poses_by_task is not None and task_id in fixture_poses_by_task)
                        else None
                    )
                    _set_seed(cfg.seed)
                    success, frames = run_episode(
                        cfg,
                        env,
                        task_description,
                        policy,
                        initial_state=initial_state,
                        stats=ep_stats,
                        fixture_pose=fixture_pose,
                    )
                    elapsed_ep = time.time() - t0
                    task_episodes += 1
                    total_episodes += 1
                    if success:
                        task_successes += 1
                        total_successes += 1

                    mp4_path = None
                    if cfg.save_rollout_video and frames:
                        mp4_path = save_rollout_mp4(
                            frames, video_dir, total_episodes, success, task_description, timestamp=timestamp
                        )

                    log_file.write(f"\nTask: {task_description}\n")
                    log_file.write(f"Starting episode {task_episodes}...\n")
                    if mp4_path is not None:
                        log_file.write(f"Saved rollout MP4 at path {mp4_path}\n")
                    log_file.write(f"Success: {success}\n")
                    log_file.write(f"# episodes completed so far: {total_episodes}\n")
                    log_file.write(
                        f"# successes: {total_successes} ({total_successes / total_episodes * 100:.1f}%)\n"
                    )
                    log_file.flush()
                    _write_episode_jsonl(
                        jsonl_file,
                        {
                            "task_id": task_id,
                            "trial_idx": trial_idx,
                            "global_ep_id": total_episodes,
                            "task_description": task_description,
                            "success": bool(success),
                            "num_steps": int(ep_stats.get("num_steps", 0)),
                            "num_queries": int(ep_stats.get("num_queries", 0)),
                            "elapsed_s": round(float(elapsed_ep), 3),
                            "worker_id": 0,
                            "mode": "serial",
                            "mp4_path": mp4_path,
                        },
                    )

                env.close()
                sr = task_successes / max(1, task_episodes)
                msg = f"Task {task_id} ({task_description}): {task_successes}/{task_episodes} ({sr * 100:.1f}%)"
                logger.info(msg)
                log_file.write(msg + "\n")
                log_file.flush()
                if tracker is not None:
                    tracker.log(
                        {
                            f"success_rate/{task_description}": sr,
                            f"num_episodes/{task_description}": task_episodes,
                        }
                    )

        elapsed_total = time.time() - eval_start
        overall_sr = total_successes / max(1, total_episodes)
        summary = (
            f"Overall {cfg.task_suite_name}: {total_successes}/{total_episodes} "
            f"({overall_sr * 100:.2f}%) | elapsed: {elapsed_total:.1f}s ({elapsed_total / 60:.2f} min)"
        )
        logger.info(summary)
        log_file.write(summary + "\n")

        if tracker is not None:
            tracker.log(
                {
                    "success_rate/total": overall_sr,
                    "num_episodes/total": total_episodes,
                }
            )

    return overall_sr


if __name__ == "__main__":
    evaluate()
