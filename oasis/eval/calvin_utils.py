"""
calvin_utils.py

Clean CALVIN environment wrapper and OASIS policy adapter for ABC -> D evaluation.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import gym
import numpy as np
from calvin_env.envs.play_table_env import get_env

from oasis.models.policy import OASISPolicy


class RawCalvinEnvWrapper(gym.Wrapper):
    """Thin gym wrapper around CALVIN's PlayTableEnv returning raw numpy observations."""

    def __init__(self, val_dir: Union[str, Path], observation_space: Dict[str, Any], show_gui: bool = False) -> None:
        env = get_env(Path(val_dir), show_gui=show_gui, obs_space=observation_space)
        super().__init__(env)
        self.relative_actions = "rel_actions" in observation_space["actions"]

    def seed(self, seed: Optional[int] = None) -> List[int]:
        seeds = self.env.seed(seed)
        # CALVIN replaces the Gym generator, but its scene and objects retain the original reference.
        scene = self.env.scene
        scene.np_random = self.env.np_random
        for obj in scene.movable_objects:
            obj.np_random = scene.np_random
        return seeds

    def step(self, action: Any):
        if self.relative_actions:
            assert len(action) == 7
        return self.env.step(action)

    def reset(self, scene_obs: Any = None, robot_obs: Any = None):
        if scene_obs is not None or robot_obs is not None:
            return self.env.reset(robot_obs=robot_obs, scene_obs=scene_obs)
        return self.env.reset()

    def get_info(self):
        return self.env.get_info()

    def get_obs(self):
        return self.env.get_obs()


class OASISCalvinAdapter:
    """Adapts `OASISPolicy` to CALVIN's observation dictionary and gripper convention."""

    def __init__(self, policy: OASISPolicy) -> None:
        self.policy = policy

    def reset(self) -> None:
        pass

    def step(self, obs: Dict[str, Any], instruction: str) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        robot_obs = obs["robot_obs"]
        proprio = np.concatenate([robot_obs[:7], robot_obs[-1:]])
        policy_obs = {
            "full_image": obs["rgb_obs"]["rgb_static"],
            "wrist_image": obs["rgb_obs"]["rgb_gripper"],
            "state": proprio,
        }
        actions, trajs = self.policy.predict(policy_obs, instruction)

        # Invert gripper channel from OpenVLA [0, 1] training convention to CALVIN convention
        adjusted_actions = []
        for act in actions:
            a = np.array(act, copy=True)
            a[-1] = 1.0 - a[-1]
            adjusted_actions.append(a)
        return adjusted_actions, trajs


def postprocess_calvin_action(action: np.ndarray) -> np.ndarray:
    """Map gripper action from [0, 1] -> [-1, +1], binarize (0.0 -> +1.0), and invert sign for CALVIN."""
    out = np.array(action, dtype=np.float64, copy=True)
    sign = float(np.sign(2.0 * out[-1] - 1.0))
    if sign == 0.0:
        sign = 1.0
    out[-1] = -sign
    return out
