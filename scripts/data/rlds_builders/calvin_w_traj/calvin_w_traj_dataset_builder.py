"""
calvin_w_traj_dataset_builder.py

TFDS/RLDS builder for CALVIN ABC -> D with camera-frame SE(3) trajectories
(axis-angle orientation: [u_norm, v_norm, depth, ax, ay, az, gripper]).

Output schema matches `prismatic/vla/datasets/rlds/oxe/configs.py` (`calvin_w_traj`)
and `calvin_dataset_transform` in `prismatic/vla/datasets/rlds/oxe/transforms.py`:
    - observation/image:       (200, 200, 3) uint8 RGB
    - observation/wrist_image: (84, 84, 3)   uint8 RGB
    - observation/joint_state: (7,)          float32
    - observation/state:       (7,)          float32 [ee_pos(3), ee_rot(3), gripper(1)]
    - action:                  (7,)          float32 [delta_ee_pos(3), delta_ee_rot(3), gripper(1)]
    - camera_ee_pose:          (7,)          float32 [u_norm, v_norm, depth, ax, ay, az, gripper]

Required environment variables when running `tfds build`:
    CALVIN_LEROBOT_DIR   Root of CALVIN LeRobot dataset (containing data/, videos/, meta/episodes.jsonl)
    CALVIN_TRAJ_DIR      Directory containing chunk_XXX/episode_*.npy from extract_trajectory.py calvin

Optional environment variables:
    CALVIN_EXTRINSIC_NPY  Custom 4x4 OpenGL extrinsic .npy (defaults to official CALVIN matrix)
    CALVIN_INTRINSIC_NPY  Custom 3x3 OpenCV intrinsic .npy (defaults to official CALVIN 256x256 matrix)
    CALVIN_NUM_WORKERS    Parallel conversion workers (default: 4)
"""

import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Iterator, List, Tuple

import imageio
import numpy as np
import pyarrow.parquet as pq
import tensorflow_datasets as tfds

BUILDERS_ROOT = str(Path(__file__).resolve().parents[1])
REPO_ROOT = str(Path(__file__).resolve().parents[4])
for p in (BUILDERS_ROOT, REPO_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from conversion_utils import MultiThreadedDatasetBuilder
from oasis.data.se3_trajectory import CALVIN_DEFAULT_EXTRINSIC_GL, CALVIN_DEFAULT_INTRINSIC_256

tfds.core.utils.gcs_utils._is_gcs_disabled = True
os.environ["NO_GCE_CHECK"] = "true"


def _read_video_rgb(video_path: str) -> np.ndarray:
    reader = imageio.get_reader(video_path)
    frames = [np.asarray(frame, dtype=np.uint8) for frame in reader]
    reader.close()
    if not frames:
        raise ValueError(f"Failed to read any frames from {video_path}")
    return np.stack(frames, axis=0)


def parse_calvin_episode_specs(
    paths: List[Tuple[int, str, str, str, str, str, np.ndarray, np.ndarray]],
) -> Iterator[Tuple[str, Any]]:
    """Parse CALVIN episode specification tuples into RLDS examples."""
    for ep_idx, parquet_path, base_video_path, wrist_video_path, traj_path, instruction, intrinsic, extrinsic in paths:
        camera_traj_data = np.load(traj_path).astype(np.float32)  # (T, 7)
        base_frames = _read_video_rgb(base_video_path)
        wrist_frames = _read_video_rgb(wrist_video_path)
        df = pq.read_table(parquet_path).to_pandas()

        num_steps = int(camera_traj_data.shape[0])
        if len(df) != num_steps or base_frames.shape[0] < num_steps or wrist_frames.shape[0] < num_steps:
            raise ValueError(
                f"Length mismatch in episode {ep_idx:06d}: "
                f"traj={num_steps}, parquet={len(df)}, base={base_frames.shape[0]}, wrist={wrist_frames.shape[0]}"
            )

        episode = []
        for t in range(num_steps):
            row = df.iloc[t]
            ee_pos = np.asarray(row["state.ee_pos"], dtype=np.float32).reshape(3)
            ee_rot = np.asarray(row["state.ee_rot"], dtype=np.float32).reshape(3)
            joint_state = np.asarray(row["state.joints"], dtype=np.float32).reshape(7)
            gripper_state = np.asarray(row["state.gripper"], dtype=np.float32).reshape(1)

            delta_pos = np.asarray(row["action.delta_ee_pos"], dtype=np.float32).reshape(3)
            delta_rot = np.asarray(row["action.delta_ee_rot"], dtype=np.float32).reshape(3)
            action_gripper = np.asarray(row["action.gripper"], dtype=np.float32).reshape(1)

            state_vec = np.concatenate([ee_pos, ee_rot, gripper_state], axis=0).astype(np.float32)
            action_vec = np.concatenate([delta_pos, delta_rot, action_gripper], axis=0).astype(np.float32)
            is_last = t == (num_steps - 1)

            episode.append(
                {
                    "observation": {
                        "image": base_frames[t],
                        "wrist_image": wrist_frames[t],
                        "joint_state": joint_state,
                        "state": state_vec,
                    },
                    "action": action_vec,
                    "camera_ee_pose": np.asarray(camera_traj_data[t], dtype=np.float32).reshape(7),
                    "discount": np.float32(1.0),
                    "reward": np.float32(1.0 if is_last else 0.0),
                    "is_first": t == 0,
                    "is_last": is_last,
                    "is_terminal": is_last,
                    "language_instruction": instruction,
                }
            )

        yield f"{ep_idx:06d}", {
            "steps": episode,
            "episode_metadata": {
                "agentview_intrinsics": intrinsic.astype(np.float32),
                "agentview_extrinsics": extrinsic.astype(np.float32),
            },
        }


class CalvinWTraj(MultiThreadedDatasetBuilder):
    """TFDS builder producing `calvin_w_traj` aligned with OASIS training transforms."""

    VERSION = tfds.core.Version("2.0.0")
    RELEASE_NOTES = {
        "2.0.0": "Aligned observation/state & action schema with OASIS training; axis-angle camera_ee_pose.",
    }
    N_WORKERS = int(os.environ.get("CALVIN_NUM_WORKERS", "4"))
    MAX_PATHS_IN_MEMORY = 200
    PARSE_FCN = parse_calvin_episode_specs

    def _info(self) -> tfds.core.DatasetInfo:
        return self.dataset_info_from_configs(
            features=tfds.features.FeaturesDict(
                {
                    "steps": tfds.features.Dataset(
                        {
                            "observation": tfds.features.FeaturesDict(
                                {
                                    "image": tfds.features.Image(
                                        shape=(200, 200, 3),
                                        dtype=np.uint8,
                                        encoding_format="jpeg",
                                        doc="Main static camera RGB observation.",
                                    ),
                                    "wrist_image": tfds.features.Image(
                                        shape=(84, 84, 3),
                                        dtype=np.uint8,
                                        encoding_format="jpeg",
                                        doc="Wrist camera RGB observation.",
                                    ),
                                    "joint_state": tfds.features.Tensor(
                                        shape=(7,), dtype=np.float32, doc="Robot joint states."
                                    ),
                                    "state": tfds.features.Tensor(
                                        shape=(7,),
                                        dtype=np.float32,
                                        doc="Concatenated [ee_pos(3), ee_rot(3), gripper(1)].",
                                    ),
                                }
                            ),
                            "action": tfds.features.Tensor(
                                shape=(7,),
                                dtype=np.float32,
                                doc="Concatenated [delta_ee_pos(3), delta_ee_rot(3), gripper(1)].",
                            ),
                            "camera_ee_pose": tfds.features.Tensor(
                                shape=(7,),
                                dtype=np.float32,
                                doc="Camera-frame EE pose [u_norm, v_norm, depth, ax, ay, az, gripper] (axis-angle).",
                            ),
                            "discount": tfds.features.Scalar(dtype=np.float32, doc="Discount, default 1."),
                            "reward": tfds.features.Scalar(dtype=np.float32, doc="Reward (1.0 on final step)."),
                            "is_first": tfds.features.Scalar(dtype=np.bool_, doc="True on first step."),
                            "is_last": tfds.features.Scalar(dtype=np.bool_, doc="True on last step."),
                            "is_terminal": tfds.features.Scalar(dtype=np.bool_, doc="True on terminal step."),
                            "language_instruction": tfds.features.Text(doc="Language instruction."),
                        }
                    ),
                    "episode_metadata": tfds.features.FeaturesDict(
                        {
                            "agentview_intrinsics": tfds.features.Tensor(
                                shape=(3, 3), dtype=np.float32, doc="Static camera intrinsics."
                            ),
                            "agentview_extrinsics": tfds.features.Tensor(
                                shape=(4, 4), dtype=np.float32, doc="Static camera extrinsics (OpenGL)."
                            ),
                        }
                    ),
                }
            )
        )

    def _split_paths(self):
        calvin_dir = os.environ.get("CALVIN_LEROBOT_DIR")
        traj_root = os.environ.get("CALVIN_TRAJ_DIR")
        if not calvin_dir or not traj_root:
            raise ValueError(
                "Set both CALVIN_LEROBOT_DIR and CALVIN_TRAJ_DIR environment variables before running `tfds build`."
            )

        extrinsic_npy = os.environ.get("CALVIN_EXTRINSIC_NPY")
        intrinsic_npy = os.environ.get("CALVIN_INTRINSIC_NPY")
        extrinsic = (
            np.load(extrinsic_npy).astype(np.float32).reshape(4, 4)
            if extrinsic_npy
            else CALVIN_DEFAULT_EXTRINSIC_GL.astype(np.float32)
        )
        intrinsic = (
            np.load(intrinsic_npy).astype(np.float32).reshape(3, 3)
            if intrinsic_npy
            else CALVIN_DEFAULT_INTRINSIC_256.astype(np.float32)
        )

        ins_dict = {}
        episodes_jsonl = os.path.join(calvin_dir, "meta", "episodes.jsonl")
        if os.path.isfile(episodes_jsonl):
            with open(episodes_jsonl, "r", encoding="utf-8") as f:
                for line in f:
                    rec = json.loads(line)
                    ins_dict[int(rec["episode_index"])] = rec.get("instruction", "")

        data_root = os.path.join(calvin_dir, "data")
        video_root = os.path.join(calvin_dir, "videos")
        chunk_dirs = sorted(
            d for d in os.listdir(data_root) if os.path.isdir(os.path.join(data_root, d)) and d.startswith("chunk-")
        )

        specs = []
        for chunk_name in chunk_dirs:
            m = re.match(r"chunk-(\d+)$", chunk_name)
            chunk_traj_name = f"chunk_{int(m.group(1)):03d}" if m else chunk_name.replace("-", "_")
            chunk_data_dir = os.path.join(data_root, chunk_name)
            base_vid_dir = os.path.join(video_root, chunk_name, "video.image_base")
            wrist_vid_dir = os.path.join(video_root, chunk_name, "video.image_wrist")
            traj_chunk_dir = os.path.join(traj_root, chunk_traj_name)

            for fn in sorted(os.listdir(chunk_data_dir)):
                if not fn.endswith(".parquet"):
                    continue
                stem = os.path.splitext(fn)[0]
                ep_match = re.search(r"(\d+)$", stem)
                ep_idx = int(ep_match.group(1)) if ep_match else len(specs)

                parquet_path = os.path.join(chunk_data_dir, fn)
                base_video_path = os.path.join(base_vid_dir, f"{stem}.mp4")
                wrist_video_path = os.path.join(wrist_vid_dir, f"{stem}.mp4")
                traj_path = os.path.join(traj_chunk_dir, f"{stem}.npy")
                if not os.path.isfile(traj_path):
                    raise FileNotFoundError(
                        f"Missing extracted CALVIN trajectory {traj_path}. "
                        "Run scripts/data/extract_trajectory.py calvin first."
                    )

                specs.append(
                    (
                        ep_idx,
                        parquet_path,
                        base_video_path,
                        wrist_video_path,
                        traj_path,
                        ins_dict.get(ep_idx, ""),
                        intrinsic,
                        extrinsic,
                    )
                )

        if not specs:
            raise FileNotFoundError(f"No CALVIN episodes found under {data_root}")
        return {"train": specs}
