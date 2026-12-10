"""FAST-LIO2 backend factory and lossless scan preparation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .capabilities import kernels, load_fastlio2
from .settings import LioSettings
from .types import LidarScan


@dataclass(frozen=True)
class BackendScan:
    points_array: np.ndarray
    frame_stamp: float  # Integration END timestamp in seconds.
    scan_duration_s: float
    raw_points: int
    dropped_points: int


def prepare_single_scan(
    scan: LidarScan,
    *,
    blind_m: float,
    time_shift_ns: int = 0,
    target_from_sensor: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    """Prepare one LidarScan into FAST-LIO2's 8-column float32 layout in target sensor coordinates."""
    transform = np.eye(4, dtype=np.float64) if target_from_sensor is None else target_from_sensor
    points, dropped = kernels.prepare_scan_points(
        scan.xyz,
        scan.intensity,
        scan.point_offsets_ns,
        float(blind_m),
        int(time_shift_ns),
        transform,
    )
    return points, int(dropped)


def create_fastlio_backend(lio_settings: LioSettings, imu_from_primary_lidar: np.ndarray):
    fastlio2 = load_fastlio2(require_rays=True)
    mapping = {
        "scan_match_stride": 1,
        "map_add_stride": 1,
        "match_distance": lio_settings.match_distance_m,
        "match_iterations": lio_settings.match_iterations,
        "cube_side_length": lio_settings.cube_side_length_m,
        "det_range": lio_settings.det_range_m,
        "filter_size_surf": lio_settings.filter_size_surf_m,
        "filter_size_map": lio_settings.filter_size_map_m,
        "plane_fit_mode": lio_settings.plane_fit_mode,
        "extrinsic_est_en": False,
        "export_scan_points": True,
        "export_grid_rays": True,
    }
    # A multi-LiDAR union window may span primary_duration + max_auxiliary_skew_s.
    effective_max_duration_s = (
        lio_settings.max_scan_duration_s + 2.0 * lio_settings.max_auxiliary_skew_s
    )
    config = fastlio2.FastLIO2Config(
        blind=lio_settings.blind_m,
        point_filter_num=1,
        build_point_list=False,
        max_scan_duration_s=effective_max_duration_s,
        extrinsic_T=tuple(imu_from_primary_lidar[:3, 3]),
        extrinsic_R=tuple(imu_from_primary_lidar[:3, :3].ravel()),
        mapping=mapping,
    )
    return fastlio2.FastLIO2(config, require_native=True)
