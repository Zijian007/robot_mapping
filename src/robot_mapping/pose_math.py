"""SE(3) helpers shared by mapper, online map, pose graph, and loop closure."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def gravity_aligned_frame(
    up: Sequence[float] | np.ndarray,
    forward: Sequence[float] | np.ndarray,
    origin: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
) -> np.ndarray:
    """Return output_from_input from three vectors expressed in input axes.

    +Z follows up; +X follows the horizontal projection of forward.
    """
    up_v = np.array(up, dtype=np.float64, copy=True)
    fwd_v = np.array(forward, dtype=np.float64, copy=True)
    org_v = np.asarray(origin, dtype=np.float64)
    if any(v.shape != (3,) or not np.isfinite(v).all() for v in (up_v, fwd_v, org_v)):
        raise ValueError("frame vectors must be finite 3-vectors")
    up_norm = float(np.linalg.norm(up_v))
    if up_norm < 1e-6:
        raise ValueError("cannot determine up direction")
    up_v /= up_norm
    fwd_v -= up_v * float(np.dot(fwd_v, up_v))
    fwd_norm = float(np.linalg.norm(fwd_v))
    if fwd_norm < 1e-6:
        raise ValueError("cannot determine horizontal heading")
    fwd_v /= fwd_norm
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = np.stack([fwd_v, np.cross(up_v, fwd_v), up_v])
    mat[:3, 3] = -mat[:3, :3] @ org_v
    return mat


def is_se3(mat: np.ndarray, *, norm_tolerances: tuple[float, float] | None = None) -> bool:
    """Optionally bound rotation and homogeneous row errors by norm instead of elementwise."""
    m = np.asarray(mat)
    if m.shape != (4, 4) or not np.isfinite(m).all():
        return False
    rotation = m[:3, :3]
    gram = rotation.T @ rotation
    determinant = np.linalg.det(rotation)
    if norm_tolerances is not None:
        rotation_tol, row_tol = norm_tolerances
        return bool(
            np.linalg.norm(gram - np.eye(3)) <= rotation_tol
            and abs(determinant - 1.0) <= rotation_tol
            and np.linalg.norm(m[3] - [0, 0, 0, 1]) <= row_tol
        )
    return (
        bool(np.allclose(m[3], [0, 0, 0, 1], atol=1e-5))
        and bool(np.allclose(gram, np.eye(3), atol=1e-4))
        and bool(np.isclose(determinant, 1.0, atol=1e-4))
    )


def quat_xyzw_to_rot(q: Sequence[float]) -> np.ndarray:
    x, y, z, w = (float(v) for v in q)
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def pose_parts_to_matrix(
    position: Sequence[float],
    orientation_xyzw: Sequence[float],
) -> np.ndarray:
    t = np.eye(4, dtype=np.float64)
    t[:3, :3] = quat_xyzw_to_rot(orientation_xyzw)
    t[:3, 3] = np.asarray(position, dtype=np.float64)
    return t


def invert_se3(mat: np.ndarray) -> np.ndarray:
    m = np.asarray(mat, dtype=np.float64)
    r = m[:3, :3]
    t = m[:3, 3]
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = r.T
    out[:3, 3] = -r.T @ t
    return out


def relative_se3(parent: np.ndarray, child: np.ndarray) -> np.ndarray:
    """T_parent_child such that child = parent @ relative."""
    return invert_se3(parent) @ np.asarray(child, dtype=np.float64)


def transform_points(mat: np.ndarray, pts: np.ndarray) -> np.ndarray:
    arr = np.asarray(pts, dtype=np.float64)
    if arr.size == 0:
        return np.empty((0, 3), dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 3:
        raise ValueError("points must be (N, >=3)")
    return (arr[:, :3] @ mat[:3, :3].T) + mat[:3, 3]


def se3_translation_norm(mat: np.ndarray) -> float:
    return float(np.linalg.norm(mat[:3, 3]))


def se3_rotation_angle(mat: np.ndarray) -> float:
    cos_theta = float((np.trace(mat[:3, :3]) - 1.0) * 0.5)
    return float(math.acos(max(-1.0, min(1.0, cos_theta))))
