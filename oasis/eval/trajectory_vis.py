"""
trajectory_vis.py

Synchronous overlay rendering of OASIS's predicted camera-frame SE(3) trajectory
(full 8-step waypoint curve with past/future styling + 3D orientation axes) onto RGB rollout frames.
"""

import math
from typing import Sequence, Tuple, Union

import numpy as np
from PIL import Image, ImageDraw

from oasis.data.se3_trajectory import axis_angle_to_rotmat, euler_sxyz_to_rotmat


def _rotation_from_traj(rot_params: np.ndarray, rotation_repr: str) -> np.ndarray:
    """Decode camera-frame 3D orientation parameters as either axis-angle or sxyz Euler angles."""
    if rotation_repr == "axis_angle":
        return axis_angle_to_rotmat(rot_params)
    if rotation_repr == "euler":
        return euler_sxyz_to_rotmat(rot_params)
    raise ValueError(f"Unsupported rotation_repr='{rotation_repr}'. Expected 'axis_angle' or 'euler'.")


def _lerp_color(
    c0: Tuple[int, int, int], c1: Tuple[int, int, int], t: float
) -> Tuple[int, int, int]:
    t = max(0.0, min(1.0, float(t)))
    return (
        int(round(c0[0] + (c1[0] - c0[0]) * t)),
        int(round(c0[1] + (c1[1] - c0[1]) * t)),
        int(round(c0[2] + (c1[2] - c0[2]) * t)),
    )


def _draw_arrow(
    draw: ImageDraw.ImageDraw,
    origin: Tuple[int, int],
    end: Tuple[float, float],
    color: Tuple[int, int, int],
    width: int = 3,
    arrow_size: float = 9.0,
) -> None:
    ox, oy = origin
    ex, ey = end
    draw.line([(ox, oy), (ex, ey)], fill=color, width=width)

    if math.hypot(ex - ox, ey - oy) < 1e-3:
        return
    angle = math.atan2(ey - oy, ex - ox)
    arrow_angle = math.pi / 7.0
    p1 = (ex - arrow_size * math.cos(angle - arrow_angle), ey - arrow_size * math.sin(angle - arrow_angle))
    p2 = (ex - arrow_size * math.cos(angle + arrow_angle), ey - arrow_size * math.sin(angle + arrow_angle))
    draw.polygon([(ex, ey), p1, p2], fill=color)


def _draw_dot(
    draw: ImageDraw.ImageDraw,
    pt: Tuple[int, int],
    radius: float,
    fill: Tuple[int, int, int],
    outline: Tuple[int, int, int] = (20, 20, 20),
) -> None:
    x, y = pt
    draw.ellipse(
        [(x - radius, y - radius), (x + radius, y + radius)],
        fill=fill,
        outline=outline,
        width=1,
    )


def _draw_triad(
    draw: ImageDraw.ImageDraw,
    origin: Tuple[int, int],
    rot: np.ndarray,
    y_sign: float,
    scale: float,
    width: int,
    arrow_size: float,
    axis_order: Tuple[int, int, int],
    dim_factor: float = 1.0,
) -> None:
    base_colors = ((255, 45, 45), (45, 235, 75), (55, 130, 255))
    ox, oy = origin
    for axis_idx in axis_order:
        vec = rot[:, axis_idx]
        c = base_colors[axis_idx]
        if dim_factor < 1.0:
            c = tuple(int(round(ch * dim_factor + 70 * (1.0 - dim_factor))) for ch in c)
        _draw_arrow(
            draw,
            (ox, oy),
            (ox + float(vec[0]) * scale, oy + y_sign * float(vec[1]) * scale),
            c,
            width=width,
            arrow_size=arrow_size,
        )


def _normalize_traj_chunk(predicted_traj: Union[np.ndarray, Sequence[np.ndarray]]) -> np.ndarray:
    arr = np.asarray(predicted_traj, dtype=np.float64)
    if arr.ndim == 1:
        return arr[None, :]
    if arr.ndim == 2 and arr.shape[1] >= 6:
        return arr
    raise ValueError(f"Expected predicted_traj of shape (7,) or (K, 7), got {arr.shape}.")


def _overlay_trajectory_chunk(
    img: np.ndarray,
    predicted_traj: Union[np.ndarray, Sequence[np.ndarray]],
    rotation_repr: str,
    current_step: int,
    y_sign: float,
    axis_order: Tuple[int, int, int],
) -> np.ndarray:
    """Render full predicted SE(3) chunk: faded traversed segment (0..current_step) + highlighted future (current_step..K-1)."""
    chunk = _normalize_traj_chunk(predicted_traj)
    k_steps = chunk.shape[0]
    cur = int(np.clip(current_step, 0, k_steps - 1))

    height, width = img.shape[:2]
    pts = [
        (
            int(np.clip(float(chunk[i, 0]) * width, 0, width - 1)),
            int(np.clip(float(chunk[i, 1]) * height, 0, height - 1)),
        )
        for i in range(k_steps)
    ]

    pil_img = Image.fromarray(img.copy()).convert("RGBA")
    overlay = Image.new("RGBA", pil_img.size, (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)

    # 1. Traversed past segment [0 .. cur]: soft faded amber-gray curve & small dots
    if cur > 0:
        for i in range(cur):
            alpha = int(round(75 + 75 * ((i + 1) / max(1, cur))))
            odraw.line([pts[i], pts[i + 1]], fill=(195, 195, 185, alpha), width=2)
        for i in range(cur):
            alpha = int(round(85 + 80 * ((i + 1) / max(1, cur))))
            x, y = pts[i]
            odraw.ellipse([(x - 2, y - 2), (x + 2, y + 2)], fill=(205, 200, 175, alpha))

    pil_img = Image.alpha_composite(pil_img, overlay).convert("RGB")
    draw = ImageDraw.Draw(pil_img)

    # 2. Highlighted future segment [cur .. K-1]: vivid yellow -> electric cyan gradient curve & waypoint dots
    future_len = k_steps - 1 - cur
    c_start = (255, 225, 0)     # bright yellow at current timestamp
    c_end = (0, 235, 255)       # electric cyan at horizon end (t+7)

    if future_len > 0:
        for i in range(cur, k_steps - 1):
            frac = (i - cur + 0.5) / future_len
            seg_color = _lerp_color(c_start, c_end, frac)
            # Subtle dark casing for contrast on bright backgrounds
            draw.line([pts[i], pts[i + 1]], fill=(20, 20, 20), width=5)
            draw.line([pts[i], pts[i + 1]], fill=seg_color, width=3)

        for i in range(cur + 1, k_steps - 1):
            frac = (i - cur) / future_len
            _draw_dot(draw, pts[i], radius=2.8, fill=_lerp_color(c_start, c_end, frac))

    # 3. Single 3D orientation triad at the horizon end (t+7) so the trajectory curve stays uncluttered
    end_idx = k_steps - 1
    rot_end = _rotation_from_traj(chunk[end_idx, 3:6], rotation_repr=rotation_repr)
    _draw_triad(
        draw,
        pts[end_idx],
        rot_end,
        y_sign=y_sign,
        scale=30.0 if k_steps == 1 else 28.0,
        width=3,
        arrow_size=9.0,
        axis_order=axis_order,
        dim_factor=1.0,
    )
    if cur < end_idx:
        _draw_dot(draw, pts[cur], radius=3.5, fill=c_start)
        _draw_dot(draw, pts[end_idx], radius=4.0, fill=c_end)
    else:
        _draw_dot(draw, pts[end_idx], radius=4.0, fill=c_start if k_steps == 1 else c_end)

    return np.array(pil_img)


def overlay_libero_trajectory(
    img: np.ndarray,
    predicted_traj: Union[np.ndarray, Sequence[np.ndarray]],
    rotation_repr: str = "euler",
    current_step: int = 0,
) -> np.ndarray:
    """Overlay predicted SE(3) trajectory onto a LIBERO frame.

    Supports either a single 7D waypoint `(7,)` or a full multi-step chunk `(K, 7)`.
    When a multi-step chunk is provided, `[0..current_step]` is drawn faded and
    `[current_step..K-1]` is highlighted with a yellow->cyan gradient and 3D orientation axes.
    """
    return _overlay_trajectory_chunk(
        img=img,
        predicted_traj=predicted_traj,
        rotation_repr=rotation_repr,
        current_step=current_step,
        y_sign=-1.0,
        axis_order=(0, 1, 2),
    )


def overlay_calvin_trajectory(
    img: np.ndarray,
    predicted_traj: Union[np.ndarray, Sequence[np.ndarray]],
    rotation_repr: str = "euler",
    current_step: int = 0,
) -> np.ndarray:
    """Overlay predicted SE(3) trajectory onto a CALVIN frame.

    Supports either a single 7D waypoint `(7,)` or a full multi-step chunk `(K, 7)`.
    When a multi-step chunk is provided, `[0..current_step]` is drawn faded and
    `[current_step..K-1]` is highlighted with a yellow->cyan gradient and 3D orientation axes.
    """
    return _overlay_trajectory_chunk(
        img=img,
        predicted_traj=predicted_traj,
        rotation_repr=rotation_repr,
        current_step=current_step,
        y_sign=1.0,
        axis_order=(2, 1, 0),
    )
