"""
libero_w_traj.py

Shared base RLDS builder for LIBERO suites with camera-frame SE(3) trajectories
(axis-angle orientation: [u_norm, v_norm, depth, ax, ay, az, gripper]).

Required environment variables when running `tfds build`:
    LIBERO_HDF5_DIR   Directory containing LIBERO .hdf5 files (with intrinsic/extrinsic matrices)
    LIBERO_TRAJ_DIR   Directory containing extracted .npy trajectories from extract_trajectory.py

Optional environment variables:
    LIBERO_IMAGE_SIZE   RGB spatial size (default: 256)
    LIBERO_NUM_WORKERS  Number of parallel conversion workers (default: 8)
"""

import glob
import os
import re
from typing import Any, Iterator, List, Tuple

import h5py
import numpy as np
import tensorflow_datasets as tfds

from conversion_utils import MultiThreadedDatasetBuilder

tfds.core.utils.gcs_utils._is_gcs_disabled = True
os.environ["NO_GCE_CHECK"] = "true"

_LIBERO_SCENE_PREFIX_RE = re.compile(r"^(?:[A-Z]+(?:[ _][A-Z]+)*[ _])?SCENE\d+[ _]+")
_LIBERO_DEMO_SUFFIX_RE = re.compile(r"(?:\s+|_)demo\s*$")


def _task_from_h5_path(h5_path: str) -> str:
    base = os.path.basename(h5_path)
    if base.endswith(".hdf5"):
        base = base[:-5]
    text = base.replace("_", " ").strip()
    text = _LIBERO_SCENE_PREFIX_RE.sub("", text)
    text = _LIBERO_DEMO_SUFFIX_RE.sub("", text)
    return text.strip()


def _get_first_matrix(demo_grp, keys: List[str], shape: Tuple[int, int]) -> np.ndarray:
    for key in keys:
        ds = demo_grp.get(key, None)
        if ds is not None:
            return np.asarray(ds[...], dtype=np.float64).reshape(shape)
    return np.eye(shape[0], shape[1], dtype=np.float64)


def parse_libero_hdf5_paths(paths: List[Tuple[str, str]]) -> Iterator[Tuple[str, Any]]:
    """Parse (h5_path, traj_root_dir) pairs and yield RLDS episodes."""
    for h5_path, traj_root_dir in paths:
        language = _task_from_h5_path(h5_path)
        h5_name = os.path.basename(h5_path)
        h5_stem = os.path.splitext(h5_name)[0]
        traj_dir = os.path.join(traj_root_dir, h5_stem)

        with h5py.File(h5_path, "r") as f:
            data_grp = f["data"]
            for demo_key in sorted(data_grp.keys()):
                demo_suffix = demo_key[5:] if demo_key.startswith("demo_") else demo_key
                traj_file = os.path.join(traj_dir, f"{demo_suffix}.npy")
                if not os.path.isfile(traj_file):
                    raise FileNotFoundError(
                        f"Missing extracted trajectory file {traj_file}. "
                        "Run scripts/data/extract_trajectory.py libero first."
                    )
                camera_traj_data = np.load(traj_file).astype(np.float32)  # (T, 7)

                demo = data_grp[demo_key]
                obs = demo["obs"]

                agent_rgb = obs["agentview_rgb"]
                eih_rgb = obs["eye_in_hand_rgb"]

                actions = demo["actions"]
                rewards = demo["rewards"]
                dones = demo["dones"]

                ee_pos = obs["ee_pos"]
                ee_ori = obs["ee_ori"]
                joint_states = obs["joint_states"]
                gripper_states = obs["gripper_states"]

                agent_k = _get_first_matrix(demo, ["intrinsic_matrix"], (3, 3))
                agent_t = _get_first_matrix(demo, ["extrinsic_matrix"], (4, 4))

                num_steps = int(actions.shape[0])
                if camera_traj_data.shape != (num_steps, 7):
                    raise ValueError(
                        f"Shape mismatch for {h5_path}:{demo_key}: "
                        f"camera_ee_pose={camera_traj_data.shape}, actions={actions.shape}"
                    )

                episode = []
                for t in range(num_steps):
                    rgb_agent = agent_rgb[t][::-1, ::-1, :].astype(np.uint8)
                    rgb_eih = eih_rgb[t][::-1, ::-1, :].astype(np.uint8)

                    state_vec = np.concatenate(
                        [
                            np.asarray(ee_pos[t], dtype=np.float32).reshape(-1)[:3],
                            np.asarray(ee_ori[t], dtype=np.float32).reshape(-1)[:3],
                            np.asarray(gripper_states[t], dtype=np.float32).reshape(-1)[:2],
                        ]
                    ).astype(np.float32)

                    episode.append(
                        {
                            "observation": {
                                "image": rgb_agent,
                                "wrist_image": rgb_eih,
                                "joint_state": np.asarray(joint_states[t], dtype=np.float32).reshape(-1)[:7],
                                "state": state_vec,
                            },
                            "action": np.asarray(actions[t], dtype=np.float32).reshape(-1)[:7],
                            "camera_ee_pose": np.asarray(camera_traj_data[t], dtype=np.float32).reshape(7),
                            "discount": np.float32(1.0),
                            "reward": np.float32(rewards[t]),
                            "is_first": t == 0,
                            "is_last": t == (num_steps - 1),
                            "is_terminal": bool(dones[t]) or (t == (num_steps - 1)),
                            "language_instruction": language,
                        }
                    )

                yield f"{h5_name}:{demo_key}", {
                    "steps": episode,
                    "episode_metadata": {
                        "hdf5_file_path": h5_name,
                        "numpy_file_path": os.path.relpath(traj_file, traj_root_dir),
                        "demo_key": demo_key,
                        "agentview_intrinsics": agent_k,
                        "agentview_extrinsics": agent_t,
                    },
                }


class BaseLiberoWTrajBuilder(MultiThreadedDatasetBuilder):
    """Base TFDS builder for LIBERO suites with axis-angle camera-frame SE(3) trajectories."""

    VERSION = tfds.core.Version("3.1.0")
    RELEASE_NOTES = {
        "2.0.0": "Camera-frame SE(3) trajectories with 3D axis-angle orientation.",
        "3.0.0": "Camera observations contain only the agentview and wrist RGB images.",
        "3.1.0": "Episode identifiers and source paths are relative to their input directories.",
    }
    DEFAULT_IMAGE_SIZE = 256
    N_WORKERS = int(os.environ.get("LIBERO_NUM_WORKERS", "8"))
    MAX_PATHS_IN_MEMORY = 100
    PARSE_FCN = parse_libero_hdf5_paths

    @classmethod
    def _image_size(cls) -> int:
        return int(os.environ.get("LIBERO_IMAGE_SIZE", str(cls.DEFAULT_IMAGE_SIZE)))

    def _info(self) -> tfds.core.DatasetInfo:
        size = self._image_size()
        return self.dataset_info_from_configs(
            features=tfds.features.FeaturesDict(
                {
                    "steps": tfds.features.Dataset(
                        {
                            "observation": tfds.features.FeaturesDict(
                                {
                                    "image": tfds.features.Image(
                                        shape=(size, size, 3),
                                        dtype=np.uint8,
                                        encoding_format="jpeg",
                                        doc="Agentview RGB observation (180-deg rotated).",
                                    ),
                                    "wrist_image": tfds.features.Image(
                                        shape=(size, size, 3),
                                        dtype=np.uint8,
                                        encoding_format="jpeg",
                                        doc="Eye-in-hand RGB observation (180-deg rotated).",
                                    ),
                                    "joint_state": tfds.features.Tensor(
                                        shape=(7,), dtype=np.float32, doc="Joint states."
                                    ),
                                    "state": tfds.features.Tensor(
                                        shape=(8,),
                                        dtype=np.float32,
                                        doc="Concatenated [ee_pos(3), ee_ori(3), gripper_states(2)].",
                                    ),
                                }
                            ),
                            "action": tfds.features.Tensor(
                                shape=(7,), dtype=np.float32, doc="Robot action from source data."
                            ),
                            "camera_ee_pose": tfds.features.Tensor(
                                shape=(7,),
                                dtype=np.float32,
                                doc="Camera-frame EE pose [u_norm, v_norm, depth, ax, ay, az, gripper] (axis-angle).",
                            ),
                            "discount": tfds.features.Scalar(dtype=np.float32, doc="Discount, default 1."),
                            "reward": tfds.features.Scalar(dtype=np.float32, doc="Reward per step."),
                            "is_first": tfds.features.Scalar(dtype=np.bool_, doc="True on first step."),
                            "is_last": tfds.features.Scalar(dtype=np.bool_, doc="True on last step."),
                            "is_terminal": tfds.features.Scalar(dtype=np.bool_, doc="True on terminal step."),
                            "language_instruction": tfds.features.Text(doc="Language instruction."),
                        }
                    ),
                    "episode_metadata": tfds.features.FeaturesDict(
                        {
                            "hdf5_file_path": tfds.features.Text(doc="Path relative to LIBERO_HDF5_DIR."),
                            "numpy_file_path": tfds.features.Text(doc="Path relative to LIBERO_TRAJ_DIR."),
                            "demo_key": tfds.features.Text(doc="HDF5 demo group key (e.g., demo_0)."),
                            "agentview_intrinsics": tfds.features.Tensor(
                                shape=(3, 3), dtype=np.float64, doc="Agentview camera intrinsics."
                            ),
                            "agentview_extrinsics": tfds.features.Tensor(
                                shape=(4, 4), dtype=np.float64, doc="Agentview camera extrinsics."
                            ),
                        }
                    ),
                }
            )
        )

    def _split_paths(self):
        hdf5_dir = os.environ.get("LIBERO_HDF5_DIR")
        traj_dir = os.environ.get("LIBERO_TRAJ_DIR")
        if not hdf5_dir or not traj_dir:
            raise ValueError(
                "Set both LIBERO_HDF5_DIR and LIBERO_TRAJ_DIR environment variables before running `tfds build`."
            )
        h5_files = sorted(glob.glob(os.path.join(hdf5_dir, "*.hdf5")))
        if not h5_files:
            raise FileNotFoundError(f"No .hdf5 files found in LIBERO_HDF5_DIR={hdf5_dir}")
        return {"train": [(p, traj_dir) for p in h5_files]}
