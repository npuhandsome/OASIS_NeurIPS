"""Reproducible random streams for benchmark rollouts."""

import random

import numpy as np
import torch
from accelerate.utils import set_seed


def derive_rollout_seed(eval_seed: int, *indices: int) -> int:
    """Derive a deterministic rollout seed from the evaluation seed and benchmark indices."""
    return int(np.random.SeedSequence([eval_seed, *indices]).generate_state(1)[0])


def seed_rollout(env, eval_seed: int, *indices: int, seed_cuda: bool = True) -> None:
    """Seed the simulator and policy RNGs by benchmark indices, independent of worker assignment."""
    rollout_seed = derive_rollout_seed(eval_seed, *indices)
    if seed_cuda:
        set_seed(rollout_seed)
    else:
        random.seed(rollout_seed)
        np.random.seed(rollout_seed)
        torch.manual_seed(rollout_seed)
    env.seed(rollout_seed)
