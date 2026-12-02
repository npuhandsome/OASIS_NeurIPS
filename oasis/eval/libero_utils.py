"""
libero_utils.py

LIBERO simulation environment utilities for OASIS evaluation.
"""

import math
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import imageio
import numpy as np
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from libero.libero.envs.env_wrapper import ControlEnv


def create_libero_env(task, resolution: int = 256, seed: int = 0) -> Tuple[OffScreenRenderEnv, str]:
    """Instantiate a LIBERO OffScreenRenderEnv and return (env, language_instruction)."""
    bddl_path = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    env = OffScreenRenderEnv(
        bddl_file_name=bddl_path,
        camera_heights=resolution,
        camera_widths=resolution,
    )
    env.seed(seed)
    return env, task.language


def collect_sequential_fixture_poses(task, num_episodes: int, seed: int = 0) -> Dict[int, Dict[str, Any]]:
    """Pre-sample sequential `env.seed(0)` fixture poses (`body_pos`/`body_quat`) for a LIBERO task.

    Uses a lightweight camera-less `ControlEnv` so poses match sequential `OffScreenRenderEnv.reset()`
    without GPU/EGL overhead, allowing parallel or out-of-order workers to restore identical scenes.
    """
    bddl_path = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    env = ControlEnv(
        bddl_file_name=bddl_path,
        use_camera_obs=False,
        has_offscreen_renderer=False,
        has_renderer=False,
    )
    try:
        env.seed(seed)
        body_names = tuple(env.sim.model.body_id2name(i) for i in range(env.sim.model.nbody))
        poses: Dict[int, Dict[str, Any]] = {}
        for ep in range(num_episodes):
            env.reset()
            poses[ep] = {
                "body_names": body_names,
                "body_pos": env.sim.model.body_pos.copy(),
                "body_quat": env.sim.model.body_quat.copy(),
            }
        return poses
    finally:
        env.close()


def apply_fixture_pose(env, fixture_pose: Dict[str, Any]) -> None:
    """Validate MuJoCo body layout and restore saved static fixture `body_pos`/`body_quat`."""
    current_names = tuple(env.sim.model.body_id2name(i) for i in range(env.sim.model.nbody))
    expected_names = fixture_pose["body_names"]
    assert current_names == expected_names, (
        f"LIBERO fixture body layout mismatch: expected {len(expected_names)} bodies, got {len(current_names)}."
    )
    env.sim.model.body_pos[:] = fixture_pose["body_pos"]
    env.sim.model.body_quat[:] = fixture_pose["body_quat"]
    env.sim.forward()


def get_dummy_action() -> List[float]:
    return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]


def get_primary_image(obs: dict) -> np.ndarray:
    """Extract agentview RGB image rotated 180 degrees to match training preprocessing."""
    return obs["agentview_image"][::-1, ::-1]


def get_wrist_image(obs: dict) -> np.ndarray:
    """Extract eye-in-hand RGB image rotated 180 degrees to match training preprocessing."""
    return obs["robot0_eye_in_hand_image"][::-1, ::-1]


def quat2axisangle(quat: np.ndarray) -> np.ndarray:
    """Convert (x, y, z, w) quaternion to axis-angle exponential coordinates."""
    w = float(np.clip(quat[3], -1.0, 1.0))
    den = math.sqrt(max(0.0, 1.0 - w * w))
    if math.isclose(den, 0.0):
        return np.zeros(3, dtype=np.float64)
    return (np.asarray(quat[:3], dtype=np.float64) * 2.0 * math.acos(w)) / den


def postprocess_libero_action(action: np.ndarray) -> np.ndarray:
    """Normalize gripper action from [0, 1] -> [-1, +1], binarize, and invert sign for LIBERO."""
    out = np.array(action, dtype=np.float64, copy=True)
    out[-1] = -np.sign(2.0 * out[-1] - 1.0)
    return out


def save_rollout_mp4(
    frames: List[np.ndarray],
    out_dir: str,
    episode_idx: int,
    success: bool,
    task_description: str,
    timestamp: Optional[str] = None,
) -> str:
    os.makedirs(out_dir, exist_ok=True)
    ts = timestamp or time.strftime("%Y_%m_%d-%H_%M_%S")
    slug = task_description.lower().replace(" ", "_").replace("\n", "_").replace(".", "_")[:50]
    mp4_path = os.path.join(out_dir, f"{ts}--episode={episode_idx}--success={success}--task={slug}.mp4")
    with imageio.get_writer(mp4_path, fps=30) as writer:
        for frame in frames:
            writer.append_data(frame)
    return mp4_path
