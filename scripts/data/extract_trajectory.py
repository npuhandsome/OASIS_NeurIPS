"""
extract_trajectory.py

Extract camera-frame 7D SE(3) end-effector trajectories with axis-angle orientation:
    [u_norm, v_norm, depth, ax, ay, az, gripper]

Supports LIBERO (HDF5 with camera intrinsics/extrinsics), CALVIN (LeRobot parquet),
and custom real-robot HDF5 datasets.

Examples:
    # LIBERO
    python scripts/data/extract_trajectory.py libero \
        --hdf5_dir /path/to/libero_spatial_hdf5 \
        --out_dir /path/to/libero_ee_pose/libero_spatial

    # CALVIN
    python scripts/data/extract_trajectory.py calvin \
        --calvin_dir /path/to/Calvin_dataset_lerobot \
        --out_dir /path/to/calvin_ee_pose

    # Custom / Real-Robot HDF5
    python scripts/data/extract_trajectory.py custom \
        --hdf5_dir /path/to/real_hdf5 \
        --out_dir /path/to/real_traj_npy \
        --intrinsic_npy /path/to/intrinsic_3x3.npy \
        --extrinsic_npy /path/to/extrinsic_4x4.npy \
        --extrinsic_type world_to_cam_cv \
        --ee_ori_repr axis_angle
"""

import argparse
import os
import re
import sys
from pathlib import Path
from typing import Optional

import numpy as np

REPO_ROOT = str(Path(__file__).resolve().parents[2])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from oasis.data.se3_trajectory import (
    CALVIN_DEFAULT_EXTRINSIC_GL,
    CALVIN_DEFAULT_INTRINSIC_256,
    calvin_world_to_camera_pose,
    custom_world_to_camera_pose,
    extrinsic_to_world_to_camera_cv,
    libero_world_to_camera_pose,
    world_to_camera_cv,
)


def extract_libero_hdf5(
    h5_path: str,
    out_root: str,
    camera_height: Optional[int] = None,
    camera_width: Optional[int] = None,
) -> int:
    """Extract per-demo (T, 7) axis-angle camera-frame trajectories from one LIBERO HDF5 file."""
    import h5py

    base = os.path.splitext(os.path.basename(h5_path))[0]
    out_dir = os.path.join(out_root, base)
    os.makedirs(out_dir, exist_ok=True)

    num_demos = 0
    with h5py.File(h5_path, "r") as f:
        data_grp = f["data"]
        for demo_key in sorted(data_grp.keys()):
            demo = data_grp[demo_key]
            extrinsic = np.asarray(demo["extrinsic_matrix"][...], dtype=np.float64).reshape(4, 4)
            intrinsic = np.asarray(demo["intrinsic_matrix"][...], dtype=np.float64).reshape(3, 3)
            actions = np.asarray(demo["actions"][...], dtype=np.float64)
            obs = demo["obs"]
            ee_pos_all = np.asarray(obs["ee_pos"][...], dtype=np.float64)
            ee_ori_all = np.asarray(obs["ee_ori"][...], dtype=np.float64)

            if camera_height is not None and camera_width is not None:
                img_h, img_w = camera_height, camera_width
            else:
                rgb_shape = obs["agentview_rgb"].shape
                img_h, img_w = int(rgb_shape[1]), int(rgb_shape[2])

            num_steps = actions.shape[0]
            num_obs = ee_pos_all.shape[0]
            poses = np.zeros((num_steps, 7), dtype=np.float32)

            for t in range(num_steps):
                # Align step t with the resulting EE state at t+1 (clamped if obs length == T)
                next_idx = min(t + 1, num_obs - 1)
                gripper = 1.0 if float(actions[t, -1]) == 1.0 else 0.0
                poses[t] = libero_world_to_camera_pose(
                    ee_pos_w=ee_pos_all[next_idx],
                    ee_axisangle_w=ee_ori_all[next_idx],
                    intrinsic=intrinsic,
                    extrinsic_wc=extrinsic,
                    camera_height=img_h,
                    camera_width=img_w,
                    gripper=gripper,
                )

            demo_suffix = demo_key[5:] if demo_key.startswith("demo_") else demo_key
            out_path = os.path.join(out_dir, f"{demo_suffix}.npy")
            np.save(out_path, poses)
            num_demos += 1

    return num_demos


def run_libero(args: argparse.Namespace) -> None:
    h5_files = sorted(
        os.path.join(args.hdf5_dir, fn)
        for fn in os.listdir(args.hdf5_dir)
        if fn.endswith(".hdf5")
    )
    if not h5_files:
        raise FileNotFoundError(f"No .hdf5 files found under {args.hdf5_dir}")

    total_demos = 0
    for idx, h5_path in enumerate(h5_files, 1):
        count = extract_libero_hdf5(
            h5_path,
            out_root=args.out_dir,
            camera_height=args.camera_height,
            camera_width=args.camera_width,
        )
        total_demos += count
        print(f"[{idx}/{len(h5_files)}] {os.path.basename(h5_path)}: saved {count} demos")

    print(f"Done. Extracted {total_demos} LIBERO demos (axis-angle) into {args.out_dir}")


def extract_calvin_episode(
    parquet_path: str,
    out_path: str,
    intrinsic: np.ndarray,
    t_cw_cv: np.ndarray,
    camera_height: int,
    camera_width: int,
) -> int:
    """Extract one CALVIN episode (T, 7) axis-angle camera-frame trajectory from a parquet file."""
    import pyarrow.parquet as pq

    df = pq.read_table(parquet_path).to_pandas()
    num_steps = len(df)
    if num_steps == 0:
        raise ValueError(f"Empty episode parquet: {parquet_path}")

    poses = np.zeros((num_steps, 7), dtype=np.float32)

    if num_steps == 1:
        row = df.iloc[0]
        g_raw = float(np.asarray(row["state.gripper"], dtype=np.float64).reshape(-1)[0])
        poses[0] = calvin_world_to_camera_pose(
            ee_pos_w=np.asarray(row["state.ee_pos"], dtype=np.float64),
            ee_euler_sxyz_w=np.asarray(row["state.ee_rot"], dtype=np.float64),
            intrinsic=intrinsic,
            t_cw_cv=t_cw_cv,
            camera_height=camera_height,
            camera_width=camera_width,
            gripper=1.0 if g_raw > 0.0 else 0.0,
        )
    else:
        for t in range(num_steps - 1):
            row_curr = df.iloc[t]
            row_next = df.iloc[t + 1]
            g_raw = float(np.asarray(row_curr["state.gripper"], dtype=np.float64).reshape(-1)[0])
            poses[t] = calvin_world_to_camera_pose(
                ee_pos_w=np.asarray(row_next["state.ee_pos"], dtype=np.float64),
                ee_euler_sxyz_w=np.asarray(row_next["state.ee_rot"], dtype=np.float64),
                intrinsic=intrinsic,
                t_cw_cv=t_cw_cv,
                camera_height=camera_height,
                camera_width=camera_width,
                gripper=1.0 if g_raw > 0.0 else 0.0,
            )

        # Final frame: keep previous pose and update final gripper indicator
        last_pose = poses[num_steps - 2].copy()
        g_last = float(np.asarray(df.iloc[-1]["state.gripper"], dtype=np.float64).reshape(-1)[0])
        last_pose[-1] = 1.0 if g_last > 0.0 else 0.0
        poses[num_steps - 1] = last_pose

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.save(out_path, poses)
    return num_steps


def run_calvin(args: argparse.Namespace) -> None:
    extrinsic_gl = (
        np.load(args.extrinsic_npy).astype(np.float64).reshape(4, 4)
        if args.extrinsic_npy
        else CALVIN_DEFAULT_EXTRINSIC_GL
    )
    intrinsic = (
        np.load(args.intrinsic_npy).astype(np.float64).reshape(3, 3)
        if args.intrinsic_npy
        else CALVIN_DEFAULT_INTRINSIC_256
    )
    t_cw_cv = world_to_camera_cv(extrinsic_gl)

    data_root = os.path.join(args.calvin_dir, "data")
    if not os.path.isdir(data_root):
        raise FileNotFoundError(f"Expected CALVIN LeRobot data directory at {data_root}")

    chunk_dirs = sorted(
        d for d in os.listdir(data_root) if os.path.isdir(os.path.join(data_root, d)) and d.startswith("chunk-")
    )
    if not chunk_dirs:
        raise FileNotFoundError(f"No chunk-* directories found under {data_root}")

    processed = 0
    for chunk_name in chunk_dirs:
        m = re.match(r"chunk-(\d+)$", chunk_name)
        chunk_out_name = f"chunk_{int(m.group(1)):03d}" if m else chunk_name.replace("-", "_")
        chunk_in_dir = os.path.join(data_root, chunk_name)

        parquet_files = sorted(fn for fn in os.listdir(chunk_in_dir) if fn.endswith(".parquet"))
        for fn in parquet_files:
            stem = os.path.splitext(fn)[0]
            in_path = os.path.join(chunk_in_dir, fn)
            out_path = os.path.join(args.out_dir, chunk_out_name, f"{stem}.npy")
            extract_calvin_episode(
                parquet_path=in_path,
                out_path=out_path,
                intrinsic=intrinsic,
                t_cw_cv=t_cw_cv,
                camera_height=args.camera_height,
                camera_width=args.camera_width,
            )
            processed += 1
            if processed % 500 == 0:
                print(f"Processed {processed} CALVIN episodes...")

    print(f"Done. Extracted {processed} CALVIN episodes (axis-angle) into {args.out_dir}")


def _pick_h5_dataset(group, candidate_keys):
    for key in candidate_keys:
        if key in group:
            return group[key]
    return None


def _iter_custom_h5_episodes(h5_file):
    """Yield `(demo_key_or_none, episode_group)` for either per-episode or multi-demo HDF5 files."""
    if "data" in h5_file and hasattr(h5_file["data"], "keys"):
        data_grp = h5_file["data"]
        # Multi-demo HDF5 layout: data/demo_0, data/demo_1, ...
        demo_keys = sorted(k for k in data_grp.keys() if hasattr(data_grp[k], "keys"))
        if demo_keys:
            for dk in demo_keys:
                yield dk, data_grp[dk]
            return
    yield None, h5_file


def extract_custom_episode_poses(
    ep_grp,
    intrinsic: Optional[np.ndarray] = None,
    extrinsic: Optional[np.ndarray] = None,
    extrinsic_type: str = "world_to_cam_cv",
    ee_ori_repr: str = "axis_angle",
    gripper_source: str = "action",
    gripper_threshold: float = 0.5,
    align_next_step: bool = True,
    camera_height: Optional[int] = None,
    camera_width: Optional[int] = None,
    root_grp=None,
) -> np.ndarray:
    """Compute (T, 7) axis-angle camera-frame SE(3) poses for one custom HDF5 episode group."""
    obs = _pick_h5_dataset(ep_grp, ("observations", "obs"))
    if obs is None:
        raise KeyError("Expected 'observations' or 'obs' group in custom HDF5 episode.")

    rgb_ds = _pick_h5_dataset(obs, ("image", "agentview_rgb", "rgb", "primary_image", "rgb_static"))
    if rgb_ds is None:
        raise KeyError("Expected primary RGB dataset (e.g., 'observations/image') in custom HDF5.")

    act_ds = _pick_h5_dataset(ep_grp, ("action", "actions"))
    if act_ds is None:
        raise KeyError("Expected 'action' (or 'actions') dataset in custom HDF5.")
    actions = np.asarray(act_ds[...], dtype=np.float64)

    ee_pos_ds = _pick_h5_dataset(obs, ("ee_pos", "eef_pos"))
    ee_ori_ds = _pick_h5_dataset(obs, ("ee_ori", "ee_rot", "eef_ori", "ee_quat"))
    state_ds = _pick_h5_dataset(obs, ("state",))

    if ee_pos_ds is not None:
        ee_pos_all = np.asarray(ee_pos_ds[...], dtype=np.float64)
    elif state_ds is not None:
        ee_pos_all = np.asarray(state_ds[...], dtype=np.float64)[:, :3]
    else:
        raise KeyError("Expected 'observations/ee_pos' (or 'observations/state' with [:3] as EE xyz).")

    if ee_ori_ds is not None:
        ee_ori_all = np.asarray(ee_ori_ds[...], dtype=np.float64)
    elif state_ds is not None:
        ori_dim = 4 if ee_ori_repr in ("quat_xyzw", "quat_wxyz") else 3
        ee_ori_all = np.asarray(state_ds[...], dtype=np.float64)[:, 3 : 3 + ori_dim]
    else:
        raise KeyError("Expected 'observations/ee_ori' (or 'observations/state' with orientation slice).")

    # Resolve camera intrinsics and extrinsics (per-episode HDF5 > file-level HDF5 > CLI/env default)
    k_ds = _pick_h5_dataset(ep_grp, ("intrinsic_matrix", "camera_intrinsics", "intrinsics"))
    if k_ds is None and root_grp is not None:
        k_ds = _pick_h5_dataset(root_grp, ("intrinsic_matrix", "camera_intrinsics", "intrinsics"))
    k_mat = np.asarray(k_ds[...], dtype=np.float64).reshape(3, 3) if k_ds is not None else intrinsic
    if k_mat is None:
        raise ValueError(
            "Camera intrinsics not found. Store 'intrinsic_matrix' (3x3) in HDF5 or pass --intrinsic_npy."
        )

    ext_ds = _pick_h5_dataset(ep_grp, ("extrinsic_matrix", "camera_extrinsics", "extrinsics"))
    if ext_ds is None and root_grp is not None:
        ext_ds = _pick_h5_dataset(root_grp, ("extrinsic_matrix", "camera_extrinsics", "extrinsics"))
    ext_mat = np.asarray(ext_ds[...], dtype=np.float64).reshape(4, 4) if ext_ds is not None else extrinsic
    if ext_mat is None:
        raise ValueError(
            "Camera extrinsics not found. Store 'extrinsic_matrix' (4x4) in HDF5 or pass --extrinsic_npy."
        )

    t_cw_cv = extrinsic_to_world_to_camera_cv(ext_mat, extrinsic_type=extrinsic_type)

    if camera_height is not None and camera_width is not None:
        img_h, img_w = int(camera_height), int(camera_width)
    else:
        img_h, img_w = int(rgb_ds.shape[1]), int(rgb_ds.shape[2])

    gripper_ds = _pick_h5_dataset(obs, ("gripper_state", "gripper_states", "gripper"))
    gripper_state_all = np.asarray(gripper_ds[...], dtype=np.float64) if gripper_ds is not None else None

    num_steps = int(actions.shape[0])
    num_obs = int(ee_pos_all.shape[0])
    poses = np.zeros((num_steps, 7), dtype=np.float32)

    for t in range(num_steps):
        pose_idx = min(t + 1, num_obs - 1) if align_next_step else min(t, num_obs - 1)
        if gripper_source == "state" and gripper_state_all is not None:
            g_raw = float(np.asarray(gripper_state_all[min(t, len(gripper_state_all) - 1)]).reshape(-1)[0])
        else:
            g_raw = float(actions[t, -1])
        gripper = 1.0 if g_raw > gripper_threshold else 0.0

        poses[t] = custom_world_to_camera_pose(
            ee_pos_w=ee_pos_all[pose_idx],
            ee_ori_w=ee_ori_all[pose_idx],
            intrinsic=k_mat,
            t_cw_cv=t_cw_cv,
            camera_height=img_h,
            camera_width=img_w,
            gripper=gripper,
            ee_ori_repr=ee_ori_repr,
        )

    return poses


def extract_custom_hdf5(
    h5_path: str,
    out_root: str,
    intrinsic: Optional[np.ndarray] = None,
    extrinsic: Optional[np.ndarray] = None,
    extrinsic_type: str = "world_to_cam_cv",
    ee_ori_repr: str = "axis_angle",
    gripper_source: str = "action",
    gripper_threshold: float = 0.5,
    align_next_step: bool = True,
    camera_height: Optional[int] = None,
    camera_width: Optional[int] = None,
) -> int:
    """Extract (T, 7) axis-angle camera-frame trajectories from a custom real-robot HDF5 file."""
    import h5py

    os.makedirs(out_root, exist_ok=True)
    stem = os.path.splitext(os.path.basename(h5_path))[0]
    count = 0

    with h5py.File(h5_path, "r") as f:
        for demo_key, ep_grp in _iter_custom_h5_episodes(f):
            poses = extract_custom_episode_poses(
                ep_grp=ep_grp,
                intrinsic=intrinsic,
                extrinsic=extrinsic,
                extrinsic_type=extrinsic_type,
                ee_ori_repr=ee_ori_repr,
                gripper_source=gripper_source,
                gripper_threshold=gripper_threshold,
                align_next_step=align_next_step,
                camera_height=camera_height,
                camera_width=camera_width,
                root_grp=f,
            )
            if demo_key is None:
                out_path = os.path.join(out_root, f"{stem}.npy")
            else:
                demo_suffix = demo_key[5:] if demo_key.startswith("demo_") else demo_key
                out_dir = os.path.join(out_root, stem)
                os.makedirs(out_dir, exist_ok=True)
                out_path = os.path.join(out_dir, f"{demo_suffix}.npy")
            np.save(out_path, poses)
            count += 1

    return count


def run_custom(args: argparse.Namespace) -> None:
    intrinsic = np.load(args.intrinsic_npy).astype(np.float64).reshape(3, 3) if args.intrinsic_npy else None
    extrinsic = np.load(args.extrinsic_npy).astype(np.float64).reshape(4, 4) if args.extrinsic_npy else None

    h5_files = sorted(
        os.path.join(args.hdf5_dir, fn)
        for fn in os.listdir(args.hdf5_dir)
        if fn.endswith(".hdf5") or fn.endswith(".h5")
    )
    if not h5_files:
        raise FileNotFoundError(f"No .hdf5/.h5 files found under {args.hdf5_dir}")

    total_eps = 0
    for idx, h5_path in enumerate(h5_files, 1):
        count = extract_custom_hdf5(
            h5_path=h5_path,
            out_root=args.out_dir,
            intrinsic=intrinsic,
            extrinsic=extrinsic,
            extrinsic_type=args.extrinsic_type,
            ee_ori_repr=args.ee_ori_repr,
            gripper_source=args.gripper_source,
            gripper_threshold=args.gripper_threshold,
            align_next_step=not args.no_align_next_step,
            camera_height=args.camera_height,
            camera_width=args.camera_width,
        )
        total_eps += count
        if idx % 20 == 0 or idx == len(h5_files):
            print(f"[{idx}/{len(h5_files)}] {os.path.basename(h5_path)}: extracted {total_eps} episode(s) so far")

    print(f"Done. Extracted {total_eps} custom episode(s) (axis-angle) into {args.out_dir}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract camera-frame 7D SE(3) trajectories (axis-angle orientation) for OASIS."
    )
    sub = parser.add_subparsers(dest="benchmark", required=True)

    p_libero = sub.add_parser("libero", help="Extract trajectories from LIBERO HDF5 files.")
    p_libero.add_argument("--hdf5_dir", type=str, required=True, help="Directory containing LIBERO .hdf5 files.")
    p_libero.add_argument("--out_dir", type=str, required=True, help="Output directory for per-demo .npy trajectories.")
    p_libero.add_argument(
        "--camera_height",
        type=int,
        default=None,
        help="Override image height for pixel normalization (defaults to agentview_rgb height).",
    )
    p_libero.add_argument(
        "--camera_width",
        type=int,
        default=None,
        help="Override image width for pixel normalization (defaults to agentview_rgb width).",
    )

    p_calvin = sub.add_parser("calvin", help="Extract trajectories from CALVIN LeRobot parquet dataset.")
    p_calvin.add_argument("--calvin_dir", type=str, required=True, help="Root of CALVIN LeRobot dataset.")
    p_calvin.add_argument("--out_dir", type=str, required=True, help="Output directory for chunk_XXX/episode_*.npy.")
    p_calvin.add_argument("--camera_height", type=int, default=256, help="Image height corresponding to intrinsics.")
    p_calvin.add_argument("--camera_width", type=int, default=256, help="Image width corresponding to intrinsics.")
    p_calvin.add_argument("--extrinsic_npy", type=str, default=None, help="Optional custom 4x4 OpenGL extrinsic .npy.")
    p_calvin.add_argument("--intrinsic_npy", type=str, default=None, help="Optional custom 3x3 OpenCV intrinsic .npy.")

    p_custom = sub.add_parser("custom", help="Extract trajectories from custom / real-robot HDF5 files.")
    p_custom.add_argument("--hdf5_dir", type=str, required=True, help="Directory containing custom .hdf5/.h5 files.")
    p_custom.add_argument("--out_dir", type=str, required=True, help="Output directory for .npy trajectories.")
    p_custom.add_argument(
        "--intrinsic_npy",
        type=str,
        default=None,
        help="Path to 3x3 OpenCV camera intrinsic .npy (optional if stored inside HDF5 as 'intrinsic_matrix').",
    )
    p_custom.add_argument(
        "--extrinsic_npy",
        type=str,
        default=None,
        help="Path to 4x4 camera extrinsic .npy (optional if stored inside HDF5 as 'extrinsic_matrix').",
    )
    p_custom.add_argument(
        "--extrinsic_type",
        choices=["world_to_cam_cv", "cam_to_world_cv", "cam_to_world_gl"],
        default="world_to_cam_cv",
        help="Convention of extrinsic matrix (default: world_to_cam_cv, i.e., OpenCV T_cw).",
    )
    p_custom.add_argument(
        "--ee_ori_repr",
        choices=["axis_angle", "euler_sxyz", "quat_xyzw", "quat_wxyz"],
        default="axis_angle",
        help="Representation of robot base-frame EE orientation in HDF5 (default: axis_angle).",
    )
    p_custom.add_argument(
        "--gripper_source",
        choices=["action", "state"],
        default="action",
        help="Whether to binarize trajectory gripper indicator from action[-1] or obs/gripper_state[0].",
    )
    p_custom.add_argument(
        "--gripper_threshold",
        type=float,
        default=0.5,
        help="Threshold above which gripper indicator is 1.0 (default: 0.5 for [0,1]; use 0.0 for [-1,1]).",
    )
    p_custom.add_argument(
        "--no_align_next_step",
        action="store_true",
        help="Align step t to EE pose at t instead of resulting pose at t+1.",
    )
    p_custom.add_argument(
        "--camera_height",
        type=int,
        default=None,
        help="Override image height for pixel normalization (defaults to primary RGB height).",
    )
    p_custom.add_argument(
        "--camera_width",
        type=int,
        default=None,
        help="Override image width for pixel normalization (defaults to primary RGB width).",
    )

    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.benchmark == "libero":
        run_libero(args)
    elif args.benchmark == "calvin":
        run_calvin(args)
    elif args.benchmark == "custom":
        run_custom(args)
    else:
        raise ValueError(f"Unknown benchmark: {args.benchmark}")


if __name__ == "__main__":
    main()
