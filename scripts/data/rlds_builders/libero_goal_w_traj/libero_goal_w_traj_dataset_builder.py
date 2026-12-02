"""TFDS builder for `libero_goal_w_traj` (axis-angle camera-frame SE(3) trajectory)."""

import sys
from pathlib import Path

BUILDERS_ROOT = str(Path(__file__).resolve().parents[1])
if BUILDERS_ROOT not in sys.path:
    sys.path.insert(0, BUILDERS_ROOT)

from libero_w_traj import BaseLiberoWTrajBuilder


class LiberoGoalWTraj(BaseLiberoWTrajBuilder):
    """LIBERO-Goal with camera-frame SE(3) trajectory (axis-angle)."""
