"""
serve_policy.py

Launch the OASIS WebSocket + msgpack inference server for real-robot deployment.

Usage:
    CUDA_VISIBLE_DEVICES=0 python realworld_deployment/serve_policy.py \
        --pretrained_checkpoint /path/to/merged_checkpoint \
        --unnorm_key <dataset_key> \
        --depth_ckpt_path pretrained_models/DA3METRIC-LARGE \
        --port 8000
"""

import logging
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Union

import draccus
import numpy as np

REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from oasis.models.policy import OASISPolicy
from prismatic.vla.constants import ACTION_DIM, NUM_ACTIONS_CHUNK, PROPRIO_DIM
from realworld_deployment.websocket_policy import WebsocketPolicyServer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


@dataclass
class ServeConfig:
    host: str = "0.0.0.0"
    port: int = 8000
    pretrained_checkpoint: Union[str, Path] = ""
    unnorm_key: str = ""
    depth_ckpt_path: Union[str, Path] = "pretrained_models/DA3METRIC-LARGE"
    depth_encoder_name: str = "vitl"
    num_images_in_input: int = 2
    use_proprio: bool = True
    proprio_dim: int = PROPRIO_DIM
    center_crop: bool = True
    num_open_loop_steps: int = NUM_ACTIONS_CHUNK
    inference_dtype: str = "bfloat16"
    deterministic: bool = False
    warmup: bool = True


class OASISServingPolicy:
    """Thread-safe inference adapter wrapping `OASISPolicy` for WebSocket serving."""

    def __init__(self, cfg: ServeConfig, policy: Optional[Any] = None) -> None:
        self.cfg = cfg
        self._infer_lock = threading.Lock()
        if policy is not None:
            self.policy = policy
        else:
            assert cfg.pretrained_checkpoint, "Specify --pretrained_checkpoint."
            self.policy = OASISPolicy(
                checkpoint_dir=cfg.pretrained_checkpoint,
                depth_ckpt_path=cfg.depth_ckpt_path,
                depth_encoder_name=cfg.depth_encoder_name,
                num_images_in_input=cfg.num_images_in_input,
                use_proprio=cfg.use_proprio,
                proprio_dim=cfg.proprio_dim,
                center_crop=cfg.center_crop,
                unnorm_key=cfg.unnorm_key or None,
                inference_dtype=cfg.inference_dtype,
                deterministic=cfg.deterministic,
            )
        logger.info(
            f"Loaded OASISPolicy (unnorm_key={getattr(self.policy, 'unnorm_key', self.cfg.unnorm_key)}, "
            f"dtype={getattr(self.policy, 'inference_mode', self.cfg.inference_dtype)}, "
            f"traj_rotation_repr={getattr(self.policy, 'traj_rotation_repr', 'euler')})"
        )
        if cfg.warmup and policy is None:
            self._warmup()

    def _warmup(self) -> None:
        """Run one dummy inference at startup so CUDA kernels are warm before serving requests."""
        try:
            t0 = time.perf_counter()
            dummy_obs: Dict[str, Any] = {"full_image": np.zeros((224, 224, 3), dtype=np.uint8)}
            if self.cfg.num_images_in_input > 1:
                dummy_obs["wrist_image"] = np.zeros((224, 224, 3), dtype=np.uint8)
            if self.cfg.use_proprio:
                dummy_obs["state"] = np.zeros((self.cfg.proprio_dim,), dtype=np.float32)
            with self._infer_lock:
                self.policy.predict(dummy_obs, "warmup", num_steps=self.cfg.num_open_loop_steps)
            logger.info(f"Warmup forward pass completed in {(time.perf_counter() - t0) * 1000.0:.1f} ms")
        except Exception as exc:
            logger.warning(f"Startup warmup skipped due to error: {exc}")

    @property
    def metadata(self) -> Dict[str, Any]:
        return {
            "action_chunk_size": int(self.cfg.num_open_loop_steps),
            "action_dim": int(ACTION_DIM),
            "proprio_dim": int(self.cfg.proprio_dim),
            "use_proprio": bool(self.cfg.use_proprio),
            "num_images_in_input": int(self.cfg.num_images_in_input),
            "unnorm_key": getattr(self.policy, "unnorm_key", self.cfg.unnorm_key),
            "inference_dtype": getattr(self.policy, "inference_mode", self.cfg.inference_dtype),
            "traj_rotation_repr": getattr(self.policy, "traj_rotation_repr", "euler"),
        }

    def infer(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        # Accept flat dicts or nested {"observation": {...}, "task_description": ...}
        obs_src = payload.get("observation", payload) if isinstance(payload.get("observation"), dict) else payload

        primary = obs_src.get("full_image")
        if primary is None:
            primary = obs_src.get("left_image")
        if primary is None:
            primary = obs_src.get("image")
        if primary is None:
            raise KeyError("Observation must include 'full_image' (or 'left_image' / 'image').")

        obs: Dict[str, Any] = {"full_image": np.asarray(primary, dtype=np.uint8)}
        if obs_src.get("wrist_image") is not None:
            obs["wrist_image"] = np.asarray(obs_src["wrist_image"], dtype=np.uint8)

        if obs_src.get("state") is not None:
            obs["state"] = np.asarray(obs_src["state"], dtype=np.float32)
        elif obs_src.get("gripper_state") is not None and obs_src.get("gripper_width") is not None:
            g_state = np.asarray(obs_src["gripper_state"], dtype=np.float32).reshape(-1)
            g_width = np.atleast_1d(np.asarray(obs_src["gripper_width"], dtype=np.float32)).reshape(-1)
            obs["state"] = np.concatenate([g_state, g_width]).astype(np.float32)

        instruction = payload.get("instruction")
        if instruction is None:
            instruction = payload.get(
                "task_description", obs_src.get("instruction", obs_src.get("task_description", ""))
            )
        instruction = str(instruction)

        num_steps = int(payload.get("num_steps", self.cfg.num_open_loop_steps))
        with self._infer_lock:
            actions, trajs = self.policy.predict(obs, instruction, num_steps=num_steps)

        return {
            "actions": np.asarray(actions, dtype=np.float32),
            "predicted_trajs": np.asarray(trajs, dtype=np.float32),
        }


@draccus.wrap()
def main(cfg: ServeConfig) -> None:
    serving_policy = OASISServingPolicy(cfg)
    server = WebsocketPolicyServer(policy=serving_policy, host=cfg.host, port=cfg.port)
    server.serve_forever()


if __name__ == "__main__":
    main()
