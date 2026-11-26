"""Body-filter transform helpers and error types."""

from __future__ import annotations

import numpy as np


class MissingBodyTransform(RuntimeError):
    """A complete body mask cannot be constructed for this scan timestamp."""


def transform_xyz(xyz: np.ndarray, rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    xyz = np.asarray(xyz, dtype=np.float64)
    return xyz @ rotation.T + translation


def lidar_b_to_lidar_a_rt(
    rotation_a: np.ndarray,
    translation_a: np.ndarray,
    rotation_b: np.ndarray,
    translation_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """p_a = R @ p_b + t, using each lidar's transform to the same parent (base_link)."""
    rotation = rotation_a.T @ rotation_b
    translation = rotation_a.T @ (translation_b - translation_a)
    return rotation, translation


def transform_points_array(
    points_array: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
) -> np.ndarray:
    out = np.array(points_array, dtype=np.float32, copy=True)
    if len(out) == 0:
        return out
    out[:, :3] = transform_xyz(out[:, :3], rotation, translation).astype(np.float32)
    return out
