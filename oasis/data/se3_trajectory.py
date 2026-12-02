"""
se3_trajectory.py

Pure-NumPy SO(3)/SE(3) geometry and camera-frame end-effector trajectory extraction
utilities for OASIS (LIBERO and CALVIN).

Camera-frame trajectory vector format (7D, float32):
    [u_norm, v_norm, depth, ax, ay, az, gripper]

where:
    - (u_norm, v_norm): normalized 2D pixel projection of the end-effector origin
    - depth: camera-frame Z depth (meters)
    - (ax, ay, az): camera-frame end-effector orientation as a 3D axis-angle
      rotation vector (exponential coordinates on so(3), radians, ||w|| in [0, pi])
    - gripper: binary gripper indicator in {0.0, 1.0}
"""

from typing import Tuple

import numpy as np


# Official CALVIN static camera extrinsics (camera pose in world, OpenGL convention)
# P_w = R_wc_gl @ P_c_gl + t_wc_gl
CALVIN_DEFAULT_EXTRINSIC_GL = np.array(
    [
        [0.72324455, -0.03026059, 0.68992877, 2.87145938],
        [0.51412338, 0.69061059, -0.50865924, -2.16660230],
        [-0.46107975, 0.72259355, 0.51503795, 2.55515995],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

# Official CALVIN static camera intrinsics (OpenCV convention, corresponding to 256x256)
CALVIN_DEFAULT_INTRINSIC_256 = np.array(
    [
        [1463.04669, 0.0, 128.0],
        [0.0, 1463.04669, 128.0],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

# OpenGL camera (x right, y up, -z forward) -> OpenCV camera (x right, y down, +z forward)
_T_CV_FROM_GL = np.diag([1.0, -1.0, -1.0, 1.0])


def make_se3(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    """Build a 4x4 homogeneous transform matrix from a 3x3 rotation and 3D translation."""
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = np.asarray(rotation, dtype=np.float64)
    mat[:3, 3] = np.asarray(translation, dtype=np.float64).reshape(3)
    return mat


def invert_se3(transform: np.ndarray) -> np.ndarray:
    """Invert a 4x4 rigid-body SE(3) transformation matrix."""
    transform = np.asarray(transform, dtype=np.float64)
    rot = transform[:3, :3]
    trans = transform[:3, 3]
    inv = np.eye(4, dtype=np.float64)
    inv[:3, :3] = rot.T
    inv[:3, 3] = -rot.T @ trans
    return inv


def axis_angle_to_rotmat(axis_angle: np.ndarray) -> np.ndarray:
    """Convert a 3D axis-angle rotation vector (radians) to a 3x3 rotation matrix via Rodrigues."""
    vec = np.asarray(axis_angle, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(vec))
    wx, wy, wz = vec
    skew = np.array(
        [
            [0.0, -wz, wy],
            [wz, 0.0, -wx],
            [-wy, wx, 0.0],
        ],
        dtype=np.float64,
    )
    if theta < 1e-8:
        # Second-order Taylor expansion of exp([w]_x), accurate to O(theta^3)
        return np.eye(3, dtype=np.float64) + skew + 0.5 * (skew @ skew)

    k = skew / theta
    return np.eye(3, dtype=np.float64) + np.sin(theta) * k + (1.0 - np.cos(theta)) * (k @ k)


def rotmat_to_axis_angle(rotation: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix in SO(3) to a 3D axis-angle vector (radians, ||w|| in [0, pi]).

    Uses Shepperd's quaternion extraction followed by 2*atan2(||q_v||, q_w), avoiding
    arccos precision loss near both theta = 0 and theta = pi.
    """
    r = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    trace = r[0, 0] + r[1, 1] + r[2, 2]

    if trace > 0.0:
        s = 2.0 * np.sqrt(max(trace + 1.0, 0.0))
        w = 0.25 * s
        x = (r[2, 1] - r[1, 2]) / s
        y = (r[0, 2] - r[2, 0]) / s
        z = (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] >= r[1, 1] and r[0, 0] >= r[2, 2]:
        s = 2.0 * np.sqrt(max(1.0 + r[0, 0] - r[1, 1] - r[2, 2], 0.0))
        w = (r[2, 1] - r[1, 2]) / s
        x = 0.25 * s
        y = (r[0, 1] + r[1, 0]) / s
        z = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] >= r[2, 2]:
        s = 2.0 * np.sqrt(max(1.0 + r[1, 1] - r[0, 0] - r[2, 2], 0.0))
        w = (r[0, 2] - r[2, 0]) / s
        x = (r[0, 1] + r[1, 0]) / s
        y = 0.25 * s
        z = (r[1, 2] + r[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(max(1.0 + r[2, 2] - r[0, 0] - r[1, 1], 0.0))
        w = (r[1, 0] - r[0, 1]) / s
        x = (r[0, 2] + r[2, 0]) / s
        y = (r[1, 2] + r[2, 1]) / s
        z = 0.25 * s

    q = np.array([w, x, y, z], dtype=np.float64)
    q_norm = float(np.linalg.norm(q))
    if q_norm > 0.0:
        q /= q_norm
    if q[0] < 0.0:
        q = -q

    qv = q[1:4]
    qv_norm = float(np.linalg.norm(qv))
    if qv_norm < 1e-8:
        return 2.0 * qv
    theta = 2.0 * float(np.arctan2(qv_norm, q[0]))
    return (theta / qv_norm) * qv


def euler_sxyz_to_rotmat(euler_xyz: np.ndarray) -> np.ndarray:
    """Convert static/extrinsic XYZ Euler angles (rx, ry, rz) to R = Rz(rz) @ Ry(ry) @ Rx(rx)."""
    rx, ry, rz = [float(v) for v in np.asarray(euler_xyz, dtype=np.float64).reshape(3)]
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)

    rot_x = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    rot_y = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    rot_z = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rot_z @ rot_y @ rot_x


def quat_to_rotmat(quat: np.ndarray, order: str = "xyzw") -> np.ndarray:
    """Convert a unit quaternion to a 3x3 rotation matrix.

    Args:
        quat: 4-element quaternion array.
        order: Either ``"xyzw"`` (ROS / SciPy convention) or ``"wxyz"`` (MuJoCo / Isaac convention).
    """
    q = np.asarray(quat, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(q))
    if norm <= 0.0:
        raise ValueError("Cannot convert zero-norm quaternion to rotation matrix.")
    q = q / norm
    if order == "xyzw":
        x, y, z, w = q
    elif order == "wxyz":
        w, x, y, z = q
    else:
        raise ValueError(f"Unsupported quaternion order={order!r}; expected 'xyzw' or 'wxyz'.")

    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def orientation_to_rotmat(ori: np.ndarray, repr_type: str = "axis_angle") -> np.ndarray:
    """Convert a 3D orientation representation to a 3x3 SO(3) rotation matrix."""
    if repr_type == "axis_angle":
        return axis_angle_to_rotmat(ori)
    if repr_type == "euler_sxyz":
        return euler_sxyz_to_rotmat(ori)
    if repr_type == "quat_xyzw":
        return quat_to_rotmat(ori, order="xyzw")
    if repr_type == "quat_wxyz":
        return quat_to_rotmat(ori, order="wxyz")
    if repr_type == "rotmat":
        return np.asarray(ori, dtype=np.float64).reshape(3, 3)
    raise ValueError(
        f"Unsupported ee_ori_repr={repr_type!r}; expected one of "
        "'axis_angle', 'euler_sxyz', 'quat_xyzw', 'quat_wxyz', 'rotmat'."
    )


def world_to_camera_cv(extrinsic_wc_gl: np.ndarray) -> np.ndarray:
    """Convert an OpenGL camera-in-world pose T_wc_gl to a world-to-OpenCV-camera transform T_cw_cv."""
    return _T_CV_FROM_GL @ invert_se3(extrinsic_wc_gl)


def extrinsic_to_world_to_camera_cv(extrinsic: np.ndarray, extrinsic_type: str = "world_to_cam_cv") -> np.ndarray:
    """Normalize a 4x4 camera extrinsic matrix into a world-to-OpenCV-camera transform T_cw_cv.

    Args:
        extrinsic: 4x4 homogeneous transform matrix.
        extrinsic_type:
            - ``"world_to_cam_cv"``: T_cw in OpenCV convention (p_c = R @ p_w + t, e.g. cv2.solvePnP).
            - ``"cam_to_world_cv"``: T_wc in OpenCV convention (camera optical frame pose in robot base).
            - ``"cam_to_world_gl"``: T_wc in OpenGL convention (e.g. PyBullet / CALVIN / MuJoCo camera pose).
    """
    mat = np.asarray(extrinsic, dtype=np.float64).reshape(4, 4)
    if extrinsic_type == "world_to_cam_cv":
        return mat
    if extrinsic_type == "cam_to_world_cv":
        return invert_se3(mat)
    if extrinsic_type == "cam_to_world_gl":
        return world_to_camera_cv(mat)
    raise ValueError(
        f"Unsupported extrinsic_type={extrinsic_type!r}; expected one of "
        "'world_to_cam_cv', 'cam_to_world_cv', 'cam_to_world_gl'."
    )


# ---------------------------------------------------------------------------
# LIBERO camera-frame SE(3) trajectory projection (axis-angle orientation)
# ---------------------------------------------------------------------------


def libero_camera_transform_matrix(extrinsic_wc: np.ndarray, intrinsic: np.ndarray) -> np.ndarray:
    """Compute LIBERO world-to-pixel 4x4 projection matrix K_4x4 @ T_cw."""
    k_exp = np.eye(4, dtype=np.float64)
    k_exp[:3, :3] = np.asarray(intrinsic, dtype=np.float64).reshape(3, 3)
    return k_exp @ invert_se3(extrinsic_wc)


def libero_project_world_to_pixel(
    points_w: np.ndarray,
    world_to_pixel_transform: np.ndarray,
    camera_height: int,
    camera_width: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Project 3D world point(s) (..., 3) onto 180-deg-flipped LIBERO RGB pixels and depth."""
    pts = np.asarray(points_w, dtype=np.float64)
    assert pts.shape[-1] == 3, f"Expected points with last dim 3, got {pts.shape}"
    homo = np.concatenate([pts, np.ones(pts.shape[:-1] + (1,), dtype=np.float64)], axis=-1)
    mat_shape = [1] * (homo.ndim - 1) + [4, 4]
    proj = np.matmul(world_to_pixel_transform.reshape(mat_shape), homo[..., None])[..., 0]
    depth = proj[..., 2]
    proj = proj / proj[..., 2:3]
    px_py = proj[..., :2].round().astype(int)
    pixels = np.concatenate(
        [
            camera_width - 1 - px_py[..., 0:1].clip(0, camera_width - 1),
            px_py[..., 1:2].clip(0, camera_height - 1),
        ],
        axis=-1,
    )
    return pixels, depth


def libero_world_to_camera_pose(
    ee_pos_w: np.ndarray,
    ee_axisangle_w: np.ndarray,
    intrinsic: np.ndarray,
    extrinsic_wc: np.ndarray,
    camera_height: int,
    camera_width: int,
    gripper: float,
) -> np.ndarray:
    """Compute LIBERO 7D camera-frame pose [u_norm, v_norm, depth, ax, ay, az, gripper]."""
    rot_ee_w = axis_angle_to_rotmat(ee_axisangle_w)
    t_cw = invert_se3(extrinsic_wc)
    t_ee_w = make_se3(rot_ee_w, ee_pos_w)
    t_ee_c = t_cw @ t_ee_w
    rotvec_c = rotmat_to_axis_angle(t_ee_c[:3, :3])

    world_to_pixel = libero_camera_transform_matrix(extrinsic_wc, intrinsic)
    pixels, depth = libero_project_world_to_pixel(
        ee_pos_w, world_to_pixel, camera_height=camera_height, camera_width=camera_width
    )
    px, py = pixels.reshape(2)
    u_norm = float(px) / float(camera_width - 1)
    v_norm = float(py) / float(camera_height - 1)
    depth_val = float(np.asarray(depth).reshape(-1)[0])

    return np.array(
        [u_norm, v_norm, depth_val, rotvec_c[0], rotvec_c[1], rotvec_c[2], float(gripper)],
        dtype=np.float32,
    )


# ---------------------------------------------------------------------------
# CALVIN camera-frame SE(3) trajectory projection (axis-angle orientation)
# ---------------------------------------------------------------------------


def calvin_project_camera_to_pixel(points_c: np.ndarray, intrinsic: np.ndarray) -> np.ndarray:
    """Project OpenCV camera-frame 3D point(s) (3,) or (N, 3) to unclipped pixel coordinates (u, v)."""
    pts = np.asarray(points_c, dtype=np.float64)
    squeezed = pts.ndim == 1
    if squeezed:
        pts = pts[None, :]

    x_c, y_c, z_c = pts[:, 0], pts[:, 1], pts[:, 2]
    z_safe = np.where(z_c > 1e-8, z_c, 1e-8)
    uv_h = (intrinsic @ np.vstack([x_c / z_safe, y_c / z_safe, np.ones_like(z_c)])).T
    pixels = uv_h[:, :2]
    return pixels[0] if squeezed else pixels


def calvin_world_to_camera_pose(
    ee_pos_w: np.ndarray,
    ee_euler_sxyz_w: np.ndarray,
    intrinsic: np.ndarray,
    t_cw_cv: np.ndarray,
    camera_height: int,
    camera_width: int,
    gripper: float,
) -> np.ndarray:
    """Compute CALVIN 7D camera-frame pose [u_norm, v_norm, depth, ax, ay, az, gripper]."""
    rot_ee_w = euler_sxyz_to_rotmat(ee_euler_sxyz_w)
    t_ee_w = make_se3(rot_ee_w, ee_pos_w)
    t_ee_c = t_cw_cv @ t_ee_w

    pos_c = t_ee_c[:3, 3]
    rotvec_c = rotmat_to_axis_angle(t_ee_c[:3, :3])

    u, v = calvin_project_camera_to_pixel(pos_c, intrinsic)
    u_norm = float(u) / float(camera_width - 1)
    v_norm = float(v) / float(camera_height - 1)
    depth_val = float(pos_c[2])

    return np.array(
        [u_norm, v_norm, depth_val, rotvec_c[0], rotvec_c[1], rotvec_c[2], float(gripper)],
        dtype=np.float32,
    )


# ---------------------------------------------------------------------------
# Generic OpenCV camera-frame SE(3) trajectory projection (custom / real-robot)
# ---------------------------------------------------------------------------


def custom_world_to_camera_pose(
    ee_pos_w: np.ndarray,
    ee_ori_w: np.ndarray,
    intrinsic: np.ndarray,
    t_cw_cv: np.ndarray,
    camera_height: int,
    camera_width: int,
    gripper: float,
    ee_ori_repr: str = "axis_angle",
) -> np.ndarray:
    """Compute generic OpenCV camera-frame 7D pose [u_norm, v_norm, depth, ax, ay, az, gripper].

    Suitable for real-robot data with standard upright OpenCV RGB images (x right, y down, +z forward),
    calibrated 3x3 OpenCV intrinsics `intrinsic`, and world/base-to-OpenCV-camera transform `t_cw_cv`.
    """
    rot_ee_w = orientation_to_rotmat(ee_ori_w, repr_type=ee_ori_repr)
    t_ee_w = make_se3(rot_ee_w, ee_pos_w)
    t_ee_c = np.asarray(t_cw_cv, dtype=np.float64).reshape(4, 4) @ t_ee_w

    pos_c = t_ee_c[:3, 3]
    rotvec_c = rotmat_to_axis_angle(t_ee_c[:3, :3])

    u, v = calvin_project_camera_to_pixel(pos_c, np.asarray(intrinsic, dtype=np.float64).reshape(3, 3))
    u_norm = float(u) / float(max(camera_width - 1, 1))
    v_norm = float(v) / float(max(camera_height - 1, 1))
    depth_val = float(pos_c[2])

    return np.array(
        [u_norm, v_norm, depth_val, rotvec_c[0], rotvec_c[1], rotvec_c[2], float(gripper)],
        dtype=np.float32,
    )
