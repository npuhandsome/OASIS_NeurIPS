"""
custom_w_traj_dataset_builder.py

Generic TFDS/RLDS builder for custom / real-robot HDF5 datasets with camera-frame
7D SE(3) trajectories (axis-angle orientation: [u_norm, v_norm, depth, ax, ay, az, gripper]).

Output schema matches `custom_w_traj` in `prismatic/vla/datasets/rlds/oxe/configs.py`
and `custom_dataset_transform` in `prismatic/vla/datasets/rlds/oxe/transforms.py`:
    - observation/image:       (H, W, 3)   uint8 RGB (primary third-person camera, upright OpenCV)
    - observation/wrist_image: (Hw, Ww, 3) uint8 RGB (wrist camera, required for dual-view input)
    - observation/joint_state: (7,)        float32   (optional; zeros if absent)
    - observation/state:       (8,)        float32   [ee_pos(3), ee_ori_3d(3), gripper(2)]
    - action:                  (7,)        float32   [dx, dy, dz, drx, dry, drz, gripper]
    - camera_ee_pose:          (7,)        float32   [u_norm, v_norm, depth, ax, ay, az, gripper]

Required environment variable when running `tfds build`:
    CUSTOM_HDF5_DIR          Directory containing .hdf5 / .h5 files (per-episode or data/demo_*)

Optional environment variables:
    CUSTOM_TRAJ_DIR          Directory containing pre-extracted .npy trajectories from
                             `scripts/data/extract_trajectory.py custom`. If omitted, the builder
                             uses `camera_ee_pose` inside HDF5 (if present) or computes it on the
                             fly from robot EE poses + camera intrinsics/extrinsics.
    CUSTOM_INTRINSIC_NPY     Path to 3x3 OpenCV camera intrinsic .npy (optional if in HDF5)
    CUSTOM_EXTRINSIC_NPY     Path to 4x4 camera extrinsic .npy (optional if in HDF5)
    CUSTOM_EXTRINSIC_TYPE    world_to_cam_cv (default) | cam_to_world_cv | cam_to_world_gl
    CUSTOM_EE_ORI_REPR       axis_angle (default) | euler_sxyz | quat_xyzw | quat_wxyz
    CUSTOM_GRIPPER_SOURCE    action (default) | state
    CUSTOM_GRIPPER_THRESHOLD Float threshold for binary trajectory gripper (default: 0.5)
    CUSTOM_ALIGN_NEXT_STEP   true (default) | false
    CUSTOM_DEFAULT_INSTRUCTION Fallback language instruction when absent in HDF5
    CUSTOM_NUM_WORKERS       Parallel conversion workers (default: 4)
"""

import glob
import os
import sys
from pathlib import Path
from typing import Any, Iterator, List, Optional, Tuple

import h5py
import numpy as np
import tensorflow_datasets as tfds

BUILDERS_ROOT = str(Path(__file__).resolve().parents[1])
DATA_SCRIPTS_ROOT = str(Path(__file__).resolve().parents[2])
REPO_ROOT = str(Path(__file__).resolve().parents[4])
for p in (BUILDERS_ROOT, DATA_SCRIPTS_ROOT, REPO_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from conversion_utils import MultiThreadedDatasetBuilder
from extract_trajectory import _iter_custom_h5_episodes, _pick_h5_dataset, extract_custom_episode_poses
from oasis.data.se3_trajectory import (
    extrinsic_to_world_to_camera_cv,
    orientation_to_rotmat,
    rotmat_to_axis_angle,
)

tfds.core.utils.gcs_utils._is_gcs_disabled = True
os.environ["NO_GCE_CHECK"] = "true"


def _decode_str(val: Any) -> str:
    if isinstance(val, (bytes, np.bytes_)):
        return val.decode("utf-8")
    if isinstance(val, np.ndarray):
        if val.ndim == 0:
            return _decode_str(val.item())
        if val.size > 0:
            return _decode_str(val.reshape(-1)[0])
        return ""
    return str(val)


def _resolve_language_instruction(ep_grp, root_grp, h5_path: str, default_instr: str, num_steps: int) -> List[str]:
    """Resolve per-step language instructions from HDF5 dataset, attrs, env default, or filename."""
    for key in ("language_instruction", "instruction", "task"):
        if key in ep_grp:
            raw = ep_grp[key][...]
            arr = np.asarray(raw)
            if arr.ndim >= 1 and arr.shape[0] == num_steps:
                return [_decode_str(arr[t]).strip() for t in range(num_steps)]
            text = _decode_str(raw).strip()
            if text:
                return [text] * num_steps

    for grp in (ep_grp, root_grp):
        if grp is None:
            continue
        for attr_key in ("language_instruction", "instruction", "task"):
            if attr_key in grp.attrs:
                text = _decode_str(grp.attrs[attr_key]).strip()
                if text:
                    return [text] * num_steps

    if default_instr.strip():
        return [default_instr.strip()] * num_steps

    stem = os.path.splitext(os.path.basename(h5_path))[0]
    fallback = stem.replace("_", " ").strip()
    return [fallback] * num_steps


def _pad_or_trim_1d(vec: np.ndarray, target_dim: int) -> np.ndarray:
    flat = np.asarray(vec, dtype=np.float32).reshape(-1)
    if flat.shape[0] >= target_dim:
        return flat[:target_dim].copy()
    out = np.zeros((target_dim,), dtype=np.float32)
    out[: flat.shape[0]] = flat
    return out


def _build_state_vec(
    t: int,
    obs,
    ee_pos_all: Optional[np.ndarray],
    ee_ori_all: Optional[np.ndarray],
    gripper_all: Optional[np.ndarray],
    state_all: Optional[np.ndarray],
    action_t: np.ndarray,
    ee_ori_repr: str,
) -> np.ndarray:
    """Assemble standardized 8D proprio state [ee_pos(3), ee_ori_3d(3), gripper(2)]."""
    if ee_pos_all is not None and ee_ori_all is not None:
        pos = np.asarray(ee_pos_all[t], dtype=np.float32).reshape(-1)[:3]
        raw_ori = np.asarray(ee_ori_all[t], dtype=np.float64).reshape(-1)
        if ee_ori_repr in ("quat_xyzw", "quat_wxyz") or raw_ori.shape[0] == 4:
            ori_3d = rotmat_to_axis_angle(orientation_to_rotmat(raw_ori, repr_type=ee_ori_repr)).astype(np.float32)
        else:
            ori_3d = raw_ori[:3].astype(np.float32)
        if gripper_all is not None:
            grip_2d = _pad_or_trim_1d(gripper_all[t], 2)
        else:
            grip_2d = np.array([float(action_t[-1]), 0.0], dtype=np.float32)
        return np.concatenate([pos, ori_3d, grip_2d], axis=0).astype(np.float32)

    if state_all is not None:
        return _pad_or_trim_1d(state_all[t], 8)

    raise KeyError(
        "Custom HDF5 episode must provide either ('observations/ee_pos' + 'observations/ee_ori') "
        "or 'observations/state'."
    )


def _resolve_traj_file(traj_root_dir: str, h5_stem: str, demo_key: Optional[str]) -> str:
    if demo_key is None:
        return os.path.join(traj_root_dir, f"{h5_stem}.npy")
    demo_suffix = demo_key[5:] if demo_key.startswith("demo_") else demo_key
    return os.path.join(traj_root_dir, h5_stem, f"{demo_suffix}.npy")


def parse_custom_hdf5_paths(
    paths: List[Tuple[str, Optional[str], Optional[np.ndarray], Optional[np.ndarray], str, str, str, float, bool, str]],
) -> Iterator[Tuple[str, Any]]:
    """Parse custom real-robot HDF5 files and yield RLDS episodes."""
    for (
        h5_path,
        traj_root_dir,
        default_intrinsic,
        default_extrinsic,
        extrinsic_type,
        ee_ori_repr,
        gripper_source,
        gripper_threshold,
        align_next_step,
        default_instruction,
    ) in paths:
        h5_name = os.path.basename(h5_path)
        h5_stem = os.path.splitext(h5_name)[0]

        with h5py.File(h5_path, "r") as f:
            for demo_key, ep_grp in _iter_custom_h5_episodes(f):
                obs = _pick_h5_dataset(ep_grp, ("observations", "obs"))
                if obs is None:
                    raise KeyError(f"Missing 'observations' or 'obs' group in {h5_path} ({demo_key})")

                rgb_ds = _pick_h5_dataset(obs, ("image", "agentview_rgb", "rgb", "primary_image", "rgb_static"))
                if rgb_ds is None:
                    raise KeyError(f"Missing primary RGB dataset in {h5_path} ({demo_key})")
                wrist_ds = _pick_h5_dataset(
                    obs, ("wrist_image", "eye_in_hand_rgb", "hand_image", "image_wrist", "rgb_gripper")
                )
                if wrist_ds is None:
                    raise KeyError(
                        f"Missing wrist RGB dataset (e.g., 'observations/wrist_image') in {h5_path} ({demo_key}). "
                        "OASIS requires dual-view (third-person + wrist) RGB observations."
                    )

                act_ds = _pick_h5_dataset(ep_grp, ("action", "actions"))
                if act_ds is None:
                    raise KeyError(f"Missing 'action' (or 'actions') dataset in {h5_path} ({demo_key})")
                actions = np.asarray(act_ds[...], dtype=np.float32)
                if actions.ndim != 2 or actions.shape[1] != 7:
                    raise ValueError(
                        f"Expected action shape (T, 7) in {h5_path} ({demo_key}), got {actions.shape}"
                    )
                num_steps = int(actions.shape[0])

                # Resolve camera intrinsics & extrinsics for metadata and optional on-the-fly trajectory extraction
                k_ds = _pick_h5_dataset(ep_grp, ("intrinsic_matrix", "camera_intrinsics", "intrinsics"))
                if k_ds is None:
                    k_ds = _pick_h5_dataset(f, ("intrinsic_matrix", "camera_intrinsics", "intrinsics"))
                intrinsic = (
                    np.asarray(k_ds[...], dtype=np.float64).reshape(3, 3)
                    if k_ds is not None
                    else (default_intrinsic.copy() if default_intrinsic is not None else np.eye(3, dtype=np.float64))
                )

                ext_ds = _pick_h5_dataset(ep_grp, ("extrinsic_matrix", "camera_extrinsics", "extrinsics"))
                if ext_ds is None:
                    ext_ds = _pick_h5_dataset(f, ("extrinsic_matrix", "camera_extrinsics", "extrinsics"))
                raw_extrinsic = (
                    np.asarray(ext_ds[...], dtype=np.float64).reshape(4, 4)
                    if ext_ds is not None
                    else (default_extrinsic.copy() if default_extrinsic is not None else None)
                )
                t_cw_cv = (
                    extrinsic_to_world_to_camera_cv(raw_extrinsic, extrinsic_type=extrinsic_type)
                    if raw_extrinsic is not None
                    else np.eye(4, dtype=np.float64)
                )

                # Resolve 7D camera_ee_pose: CUSTOM_TRAJ_DIR > embedded HDF5 > on-the-fly computation
                if traj_root_dir:
                    traj_file = _resolve_traj_file(traj_root_dir, h5_stem, demo_key)
                    if not os.path.isfile(traj_file):
                        raise FileNotFoundError(
                            f"Missing extracted trajectory file {traj_file}. "
                            "Run scripts/data/extract_trajectory.py custom first or unset CUSTOM_TRAJ_DIR."
                        )
                    camera_traj_data = np.load(traj_file).astype(np.float32)
                elif "camera_ee_pose" in ep_grp:
                    camera_traj_data = np.asarray(ep_grp["camera_ee_pose"][...], dtype=np.float32)
                else:
                    camera_traj_data = extract_custom_episode_poses(
                        ep_grp=ep_grp,
                        intrinsic=default_intrinsic,
                        extrinsic=default_extrinsic,
                        extrinsic_type=extrinsic_type,
                        ee_ori_repr=ee_ori_repr,
                        gripper_source=gripper_source,
                        gripper_threshold=gripper_threshold,
                        align_next_step=align_next_step,
                        root_grp=f,
                    )

                if camera_traj_data.shape != (num_steps, 7):
                    raise ValueError(
                        f"Shape mismatch in {h5_path} ({demo_key}): "
                        f"camera_ee_pose={camera_traj_data.shape}, actions={actions.shape}"
                    )

                ee_pos_ds = _pick_h5_dataset(obs, ("ee_pos", "eef_pos"))
                ee_ori_ds = _pick_h5_dataset(obs, ("ee_ori", "ee_rot", "eef_ori", "ee_quat"))
                gripper_ds = _pick_h5_dataset(obs, ("gripper_state", "gripper_states", "gripper"))
                state_ds = _pick_h5_dataset(obs, ("state",))
                joint_ds = _pick_h5_dataset(obs, ("joint_state", "joint_states", "qpos", "joints"))

                ee_pos_all = np.asarray(ee_pos_ds[...]) if ee_pos_ds is not None else None
                ee_ori_all = np.asarray(ee_ori_ds[...]) if ee_ori_ds is not None else None
                gripper_all = np.asarray(gripper_ds[...]) if gripper_ds is not None else None
                state_all = np.asarray(state_ds[...]) if state_ds is not None else None
                joint_all = np.asarray(joint_ds[...]) if joint_ds is not None else None

                rewards_ds = _pick_h5_dataset(ep_grp, ("reward", "rewards"))
                dones_ds = _pick_h5_dataset(ep_grp, ("done", "dones", "is_terminal"))
                rewards = np.asarray(rewards_ds[...], dtype=np.float32) if rewards_ds is not None else None
                dones = np.asarray(dones_ds[...], dtype=bool) if dones_ds is not None else None

                instructions = _resolve_language_instruction(
                    ep_grp=ep_grp,
                    root_grp=f,
                    h5_path=h5_path,
                    default_instr=default_instruction,
                    num_steps=num_steps,
                )

                episode = []
                for t in range(num_steps):
                    rgb_primary = np.asarray(rgb_ds[t], dtype=np.uint8)
                    rgb_wrist = np.asarray(wrist_ds[t], dtype=np.uint8)
                    action_t = actions[t]
                    state_vec = _build_state_vec(
                        t=t,
                        obs=obs,
                        ee_pos_all=ee_pos_all,
                        ee_ori_all=ee_ori_all,
                        gripper_all=gripper_all,
                        state_all=state_all,
                        action_t=action_t,
                        ee_ori_repr=ee_ori_repr,
                    )
                    joint_vec = (
                        _pad_or_trim_1d(joint_all[t], 7) if joint_all is not None else np.zeros((7,), dtype=np.float32)
                    )
                    is_last = t == (num_steps - 1)
                    reward_t = float(rewards[t]) if rewards is not None else (1.0 if is_last else 0.0)
                    is_term = bool(dones[t]) if dones is not None else is_last

                    episode.append(
                        {
                            "observation": {
                                "image": rgb_primary,
                                "wrist_image": rgb_wrist,
                                "joint_state": joint_vec,
                                "state": state_vec,
                            },
                            "action": action_t,
                            "camera_ee_pose": np.asarray(camera_traj_data[t], dtype=np.float32).reshape(7),
                            "discount": np.float32(1.0),
                            "reward": np.float32(reward_t),
                            "is_first": t == 0,
                            "is_last": is_last,
                            "is_terminal": is_term or is_last,
                            "language_instruction": instructions[t],
                        }
                    )

                ep_id = f"{h5_name}:{demo_key}" if demo_key is not None else h5_name
                yield ep_id, {
                    "steps": episode,
                    "episode_metadata": {
                        "hdf5_file_path": h5_name,
                        "demo_key": demo_key or "",
                        "agentview_intrinsics": intrinsic.astype(np.float64),
                        "agentview_extrinsics": t_cw_cv.astype(np.float64),
                    },
                }


class CustomWTraj(MultiThreadedDatasetBuilder):
    """Generic TFDS builder producing `custom_w_traj` aligned with OASIS training transforms."""

    VERSION = tfds.core.Version("1.0.0")
    RELEASE_NOTES = {
        "1.0.0": "Generic HDF5 real-robot builder with OpenCV camera-frame 3D axis-angle SE(3) trajectories.",
    }
    N_WORKERS = int(os.environ.get("CUSTOM_NUM_WORKERS", "4"))
    MAX_PATHS_IN_MEMORY = 100
    PARSE_FCN = parse_custom_hdf5_paths

    def _info(self) -> tfds.core.DatasetInfo:
        return self.dataset_info_from_configs(
            features=tfds.features.FeaturesDict(
                {
                    "steps": tfds.features.Dataset(
                        {
                            "observation": tfds.features.FeaturesDict(
                                {
                                    "image": tfds.features.Image(
                                        shape=(None, None, 3),
                                        dtype=np.uint8,
                                        encoding_format="jpeg",
                                        doc="Primary third-person camera RGB observation (upright OpenCV).",
                                    ),
                                    "wrist_image": tfds.features.Image(
                                        shape=(None, None, 3),
                                        dtype=np.uint8,
                                        encoding_format="jpeg",
                                        doc="Wrist camera RGB observation (required for dual-view input).",
                                    ),
                                    "joint_state": tfds.features.Tensor(
                                        shape=(7,),
                                        dtype=np.float32,
                                        doc="Robot joint positions (zero-padded to 7D if shorter or absent).",
                                    ),
                                    "state": tfds.features.Tensor(
                                        shape=(8,),
                                        dtype=np.float32,
                                        doc="Proprioceptive state [ee_pos(3), ee_ori_3d(3), gripper(2)].",
                                    ),
                                }
                            ),
                            "action": tfds.features.Tensor(
                                shape=(7,),
                                dtype=np.float32,
                                doc="7D robot action [dx, dy, dz, drx, dry, drz, gripper].",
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
                            "hdf5_file_path": tfds.features.Text(doc="Source HDF5 filename relative to CUSTOM_HDF5_DIR."),
                            "demo_key": tfds.features.Text(doc="Demo group key for multi-demo HDF5 (empty if single-episode)."),
                            "agentview_intrinsics": tfds.features.Tensor(
                                shape=(3, 3), dtype=np.float64, doc="Primary camera OpenCV intrinsics (3x3)."
                            ),
                            "agentview_extrinsics": tfds.features.Tensor(
                                shape=(4, 4),
                                dtype=np.float64,
                                doc="World/base-to-OpenCV-camera extrinsics T_cw_cv (4x4).",
                            ),
                        }
                    ),
                }
            )
        )

    def _split_paths(self):
        hdf5_dir = os.environ.get("CUSTOM_HDF5_DIR")
        if not hdf5_dir:
            raise ValueError(
                "Set CUSTOM_HDF5_DIR environment variable before running `tfds build`."
            )

        h5_files = sorted(
            glob.glob(os.path.join(hdf5_dir, "*.hdf5")) + glob.glob(os.path.join(hdf5_dir, "*.h5"))
        )
        if not h5_files:
            raise FileNotFoundError(f"No .hdf5/.h5 files found in CUSTOM_HDF5_DIR={hdf5_dir}")

        traj_dir = os.environ.get("CUSTOM_TRAJ_DIR") or None
        intrinsic_npy = os.environ.get("CUSTOM_INTRINSIC_NPY") or None
        extrinsic_npy = os.environ.get("CUSTOM_EXTRINSIC_NPY") or None
        intrinsic = np.load(intrinsic_npy).astype(np.float64).reshape(3, 3) if intrinsic_npy else None
        extrinsic = np.load(extrinsic_npy).astype(np.float64).reshape(4, 4) if extrinsic_npy else None

        extrinsic_type = os.environ.get("CUSTOM_EXTRINSIC_TYPE", "world_to_cam_cv")
        ee_ori_repr = os.environ.get("CUSTOM_EE_ORI_REPR", "axis_angle")
        gripper_source = os.environ.get("CUSTOM_GRIPPER_SOURCE", "action")
        gripper_threshold = float(os.environ.get("CUSTOM_GRIPPER_THRESHOLD", "0.5"))
        align_next_step = os.environ.get("CUSTOM_ALIGN_NEXT_STEP", "true").lower() not in ("0", "false", "no")
        default_instruction = os.environ.get("CUSTOM_DEFAULT_INSTRUCTION", "")

        specs = [
            (
                p,
                traj_dir,
                intrinsic,
                extrinsic,
                extrinsic_type,
                ee_ori_repr,
                gripper_source,
                gripper_threshold,
                align_next_step,
                default_instruction,
            )
            for p in h5_files
        ]
        return {"train": specs}
