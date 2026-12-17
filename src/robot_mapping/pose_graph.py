"""GTSAM Pose3 / iSAM2 pose-graph backend with distance-scaled odometry factors."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .capabilities import load_gtsam
from .pose_math import is_se3, se3_rotation_angle, se3_translation_norm
from .settings import LoopSettings


def scaled_odom_sigmas(
    relative_to_prev: np.ndarray,
    base_sigmas: np.ndarray,
    reference_step_m: float,
    reference_angle_rad: float,
) -> np.ndarray:
    """Pose3 orders rotation first, followed by translation."""
    translation = max(se3_translation_norm(relative_to_prev) / reference_step_m, 0.25)
    rotation = max(translation, se3_rotation_angle(relative_to_prev) / reference_angle_rad)
    sigmas = base_sigmas.copy()
    sigmas[:3] *= math.sqrt(rotation)
    sigmas[3:] *= math.sqrt(translation)
    return sigmas


class PoseGraphBackend:
    """Thin wrapper: nodes = Pose3, odom/loop = BetweenFactorPose3, solver = iSAM2."""

    def __init__(
        self,
        settings: LoopSettings | None = None,
        *,
        reference_step_m: float = 0.5,
        reference_angle_rad: float = 0.2,
    ) -> None:
        gtsam = load_gtsam()
        cfg = settings or LoopSettings()
        self._gtsam = gtsam
        self.cfg = cfg
        self._ref_step_m = max(1e-3, float(reference_step_m))
        self._ref_angle_rad = max(0.05, reference_angle_rad)
        self._base_odom_sigmas = np.asarray(
            (*cfg.odom_rot_sigmas_rad, *cfg.odom_trans_sigmas_m), dtype=np.float64
        )
        loop_sigmas = np.asarray(
            (*cfg.loop_rot_sigmas_rad, *cfg.loop_trans_sigmas_m), dtype=np.float64
        )
        self._params = gtsam.ISAM2Params()
        self._params.setRelinearizeThreshold(0.1)
        self._isam = gtsam.ISAM2(self._params)
        self._loop_noise = gtsam.noiseModel.Diagonal.Sigmas(loop_sigmas)
        self._prior_noise = gtsam.noiseModel.Diagonal.Sigmas(np.full(6, 1e-4, dtype=np.float64))
        self._n_nodes = 0

    def reset(self) -> None:
        self._isam = self._gtsam.ISAM2(self._params)
        self._n_nodes = 0

    @property
    def size(self) -> int:
        return self._n_nodes

    def _pose3_from_matrix(self, mat: np.ndarray) -> Any:
        if not is_se3(mat):
            raise ValueError("invalid SE3 factor measurement")
        return self._gtsam.Pose3(np.asarray(mat, dtype=np.float64))

    def _scaled_odom_noise(self, relative_to_prev: np.ndarray) -> Any:
        sigmas = scaled_odom_sigmas(
            relative_to_prev, self._base_odom_sigmas, self._ref_step_m, self._ref_angle_rad
        )
        return self._gtsam.noiseModel.Diagonal.Sigmas(sigmas)

    def add_keyframe(self, world_T_body: np.ndarray, *, relative_to_prev: np.ndarray | None) -> int:
        gtsam = self._gtsam
        idx = self._n_nodes
        graph = gtsam.NonlinearFactorGraph()
        values = gtsam.Values()
        pose = self._pose3_from_matrix(world_T_body)
        values.insert(idx, pose)
        if idx == 0:
            graph.add(gtsam.PriorFactorPose3(0, pose, self._prior_noise))
        else:
            if relative_to_prev is None:
                raise ValueError("relative_to_prev required for keyframe > 0")
            between = self._pose3_from_matrix(relative_to_prev)
            noise = self._scaled_odom_noise(relative_to_prev)
            graph.add(gtsam.BetweenFactorPose3(idx - 1, idx, between, noise))
        self._isam.update(graph, values)
        self._n_nodes = idx + 1
        return idx

    def add_loop(self, i: int, j: int, T_i_j: np.ndarray) -> None:
        if i < 0 or j < 0 or i >= self._n_nodes or j >= self._n_nodes:
            raise IndexError(f"loop indices out of range: {i}, {j}, n={self._n_nodes}")
        gtsam = self._gtsam
        graph = gtsam.NonlinearFactorGraph()
        graph.add(gtsam.BetweenFactorPose3(i, j, self._pose3_from_matrix(T_i_j), self._loop_noise))
        self._isam.update(graph, gtsam.Values())
        self._isam.update()

    def optimized_matrices(self) -> list[np.ndarray]:
        estimate = self._isam.calculateEstimate()
        return [
            np.asarray(estimate.atPose3(i).matrix(), dtype=np.float64) for i in range(self._n_nodes)
        ]
