"""
verify_trajectory.py

Offline visual verification of extracted camera-frame 7D SE(3) trajectories
([u_norm, v_norm, depth, ax, ay, az, gripper]) overlaid onto LIBERO or CALVIN frames.

Examples:
    # Verify one LIBERO demo -> MP4 video
    python scripts/data/verify_trajectory.py libero \
        --hdf5 /path/to/task_demo.hdf5 \
        --traj_npy /path/to/task_demo/0.npy \
        --demo_key demo_0 \
        --out libero_verify.mp4

    # Verify one CALVIN episode -> MP4 video
    python scripts/data/verify_trajectory.py calvin \
        --video /path/to/videos/chunk-000/video.image_base/episode_000000.mp4 \
        --traj_npy /path/to/calvin_ee_pose/chunk_000/episode_000000.npy \
        --out calvin_verify.mp4

    # Verify one custom/real-robot HDF5 episode -> MP4 video
    python scripts/data/verify_trajectory.py custom \
        --hdf5 /path/to/episode_000000.hdf5 \
        --traj_npy /path/to/custom_traj_npy/episode_000000.npy \
        --out custom_verify.mp4

    # Verify directly from a built RLDS dataset (overlays 8-step future SE(3) chunk + 3D axes)
    python scripts/data/verify_trajectory.py rlds \
        --rlds_dir /path/to/rlds_root/libero_goal_w_traj \
        --episode_idx 0 \
        --chunk_len 8 \
        --rotation_repr axis_angle \
        --out verify_rlds.mp4
"""

import argparse
import os
import sys
from pathlib import Path

import imageio
import numpy as np

REPO_ROOT = str(Path(__file__).resolve().parents[2])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from oasis.eval.trajectory_vis import overlay_calvin_trajectory, overlay_libero_trajectory


def verify_libero(args: argparse.Namespace) -> None:
    import h5py

    trajs = np.load(args.traj_npy)
    with h5py.File(args.hdf5, "r") as f:
        demo_keys = sorted(f["data"].keys())
        demo_key = args.demo_key or demo_keys[0]
        rgb = f["data"][demo_key]["obs"]["agentview_rgb"][...]

    num_frames = min(rgb.shape[0], trajs.shape[0])
    if args.max_frames is not None:
        num_frames = min(num_frames, args.max_frames)

    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    with imageio.get_writer(args.out, fps=args.fps) as writer:
        for t in range(num_frames):
            frame = rgb[t][::-1, ::-1].astype(np.uint8)
            vis = overlay_libero_trajectory(frame, trajs[t], rotation_repr=args.rotation_repr)
            writer.append_data(vis)

    print(f"Saved LIBERO verification video ({num_frames} frames, {args.rotation_repr}) to {args.out}")


def verify_calvin(args: argparse.Namespace) -> None:
    trajs = np.load(args.traj_npy)
    reader = imageio.get_reader(args.video)

    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    written = 0
    with imageio.get_writer(args.out, fps=args.fps) as writer:
        for t, frame in enumerate(reader):
            if t >= trajs.shape[0]:
                break
            if args.max_frames is not None and t >= args.max_frames:
                break
            vis = overlay_calvin_trajectory(np.asarray(frame, dtype=np.uint8), trajs[t], rotation_repr=args.rotation_repr)
            writer.append_data(vis)
            written += 1
    reader.close()

    print(f"Saved CALVIN verification video ({written} frames, {args.rotation_repr}) to {args.out}")


def verify_custom(args: argparse.Namespace) -> None:
    import h5py

    with h5py.File(args.hdf5, "r") as f:
        if "data" in f and hasattr(f["data"], "keys"):
            demo_keys = sorted(f["data"].keys())
            demo_key = args.demo_key or demo_keys[0]
            ep_grp = f["data"][demo_key]
        else:
            ep_grp = f

        obs = ep_grp["observations"] if "observations" in ep_grp else ep_grp["obs"]
        rgb_key = next(
            (k for k in ("image", "agentview_rgb", "rgb", "primary_image", "rgb_static") if k in obs),
            None,
        )
        if rgb_key is None:
            raise KeyError(f"Could not find primary RGB key under observations in {args.hdf5}")
        rgb = obs[rgb_key][...]

        if args.traj_npy:
            trajs = np.load(args.traj_npy)
        elif "camera_ee_pose" in ep_grp:
            trajs = ep_grp["camera_ee_pose"][...]
        else:
            raise ValueError("Pass --traj_npy or store 'camera_ee_pose' directly inside the HDF5 file.")

    num_frames = min(rgb.shape[0], trajs.shape[0])
    if args.max_frames is not None:
        num_frames = min(num_frames, args.max_frames)

    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    chunk_len = max(1, int(args.chunk_len))
    with imageio.get_writer(args.out, fps=args.fps) as writer:
        for t in range(num_frames):
            frame = np.asarray(rgb[t], dtype=np.uint8)
            end_idx = min(t + chunk_len, trajs.shape[0])
            chunk = trajs[t:end_idx]
            if chunk.shape[0] < chunk_len:
                pad = np.repeat(chunk[-1:], chunk_len - chunk.shape[0], axis=0)
                chunk = np.concatenate([chunk, pad], axis=0)
            # Standard upright OpenCV camera convention matches overlay_calvin_trajectory (y_sign=+1)
            vis = overlay_calvin_trajectory(frame, chunk if chunk_len > 1 else chunk[0], rotation_repr=args.rotation_repr)
            writer.append_data(vis)

    print(
        f"Saved custom HDF5 verification video ({num_frames} frames, chunk={chunk_len}, "
        f"{args.rotation_repr}) to {args.out}"
    )


def _resolve_tfds_version_dir(rlds_dir: str) -> Path:
    root = Path(rlds_dir)
    if (root / "dataset_info.json").is_file():
        return root
    candidates = [p for p in root.iterdir() if p.is_dir() and (p / "dataset_info.json").is_file()]
    if not candidates:
        raise FileNotFoundError(f"No TFDS dataset_info.json found under {rlds_dir}")

    def _ver_key(p: Path):
        return tuple(int(x) for x in p.name.split(".")) if all(x.isdigit() for x in p.name.split(".")) else (0,)

    return sorted(candidates, key=_ver_key)[-1]


def verify_rlds(args: argparse.Namespace) -> None:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import tensorflow_datasets as tfds

    ver_dir = _resolve_tfds_version_dir(args.rlds_dir)
    builder = tfds.builder_from_directory(str(ver_dir))
    ds_name = builder.info.name

    bench = args.benchmark_type
    if bench == "auto":
        bench = "calvin" if ("calvin" in ds_name.lower() or "custom" in ds_name.lower()) else "libero"
    overlay_fn = overlay_calvin_trajectory if bench in ("calvin", "custom") else overlay_libero_trajectory

    ds = builder.as_dataset(split="train", shuffle_files=False)
    ep = None
    for idx, item in enumerate(ds):
        if idx == args.episode_idx:
            ep = item
            break
    if ep is None:
        raise IndexError(f"episode_idx={args.episode_idx} out of range for {ds_name}")

    steps = list(ep["steps"].as_numpy_iterator())
    num_frames = len(steps)
    if args.max_frames is not None:
        num_frames = min(num_frames, args.max_frames)

    trajs = np.stack([s["camera_ee_pose"] for s in steps], axis=0).astype(np.float64)
    lang = steps[0]["language_instruction"].decode("utf-8") if steps else ""

    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    chunk_len = max(1, int(args.chunk_len))
    with imageio.get_writer(args.out, fps=args.fps) as writer:
        for t in range(num_frames):
            frame = np.asarray(steps[t]["observation"]["image"], dtype=np.uint8)
            end_idx = min(t + chunk_len, len(steps))
            chunk = trajs[t:end_idx]
            if chunk.shape[0] < chunk_len:
                pad = np.repeat(chunk[-1:], chunk_len - chunk.shape[0], axis=0)
                chunk = np.concatenate([chunk, pad], axis=0)
            vis = overlay_fn(frame, chunk if chunk_len > 1 else chunk[0], rotation_repr=args.rotation_repr)
            writer.append_data(vis)

    print(
        f"Saved RLDS verification video ({ds_name} ep={args.episode_idx}, {num_frames} frames, "
        f"chunk={chunk_len}, {args.rotation_repr}, lang={lang!r}) to {args.out}"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Verify camera-frame SE(3) trajectory overlays offline.")
    sub = parser.add_subparsers(dest="benchmark", required=True)

    p_libero = sub.add_parser("libero", help="Overlay LIBERO trajectory .npy onto HDF5 RGB frames.")
    p_libero.add_argument("--hdf5", type=str, required=True, help="Path to LIBERO .hdf5 file.")
    p_libero.add_argument("--traj_npy", type=str, required=True, help="Path to extracted (T, 7) .npy trajectory.")
    p_libero.add_argument("--demo_key", type=str, default=None, help="Demo key inside HDF5 (default: first demo).")
    p_libero.add_argument("--out", type=str, default="libero_traj_verify.mp4", help="Output MP4 path.")
    p_libero.add_argument("--fps", type=int, default=20)
    p_libero.add_argument("--max_frames", type=int, default=None)
    p_libero.add_argument("--rotation_repr", choices=["axis_angle", "euler"], default="axis_angle")

    p_calvin = sub.add_parser("calvin", help="Overlay CALVIN trajectory .npy onto static camera MP4.")
    p_calvin.add_argument("--video", type=str, required=True, help="Path to CALVIN base-camera episode MP4.")
    p_calvin.add_argument("--traj_npy", type=str, required=True, help="Path to extracted (T, 7) .npy trajectory.")
    p_calvin.add_argument("--out", type=str, default="calvin_traj_verify.mp4", help="Output MP4 path.")
    p_calvin.add_argument("--fps", type=int, default=20)
    p_calvin.add_argument("--max_frames", type=int, default=None)
    p_calvin.add_argument("--rotation_repr", choices=["axis_angle", "euler"], default="axis_angle")

    p_custom = sub.add_parser("custom", help="Overlay custom OpenCV SE(3) trajectory onto HDF5 RGB frames.")
    p_custom.add_argument("--hdf5", type=str, required=True, help="Path to custom .hdf5/.h5 episode file.")
    p_custom.add_argument(
        "--traj_npy",
        type=str,
        default=None,
        help="Path to extracted (T, 7) .npy trajectory (optional if stored in HDF5 as 'camera_ee_pose').",
    )
    p_custom.add_argument("--demo_key", type=str, default=None, help="Demo key inside multi-demo HDF5 (optional).")
    p_custom.add_argument("--chunk_len", type=int, default=8, help="Future trajectory horizon to overlay (default: 8).")
    p_custom.add_argument("--out", type=str, default="custom_traj_verify.mp4", help="Output MP4 path.")
    p_custom.add_argument("--fps", type=int, default=20)
    p_custom.add_argument("--max_frames", type=int, default=None)
    p_custom.add_argument("--rotation_repr", choices=["axis_angle", "euler"], default="axis_angle")

    p_rlds = sub.add_parser("rlds", help="Overlay SE(3) trajectory chunk directly from a built TFDS/RLDS dataset.")
    p_rlds.add_argument("--rlds_dir", type=str, required=True, help="Path to RLDS dataset dir (or version dir).")
    p_rlds.add_argument("--episode_idx", type=int, default=0, help="0-based episode index to render.")
    p_rlds.add_argument("--chunk_len", type=int, default=8, help="Future trajectory horizon to overlay (default: 8).")
    p_rlds.add_argument("--benchmark_type", choices=["auto", "libero", "calvin", "custom"], default="auto")
    p_rlds.add_argument("--out", type=str, default="rlds_traj_verify.mp4", help="Output MP4 path.")
    p_rlds.add_argument("--fps", type=int, default=20)
    p_rlds.add_argument("--max_frames", type=int, default=None)
    p_rlds.add_argument("--rotation_repr", choices=["axis_angle", "euler"], default="axis_angle")

    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.benchmark == "libero":
        verify_libero(args)
    elif args.benchmark == "calvin":
        verify_calvin(args)
    elif args.benchmark == "custom":
        verify_custom(args)
    elif args.benchmark == "rlds":
        verify_rlds(args)
    else:
        raise ValueError(f"Unknown benchmark: {args.benchmark}")


if __name__ == "__main__":
    main()
