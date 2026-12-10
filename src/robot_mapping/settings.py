"""Typed configuration domains for mapping algorithms (Single Source of Truth defaults)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class UrdfLinkEnvelope:
    link: str
    center_m: tuple[float, float, float]
    half_extents_m: tuple[float, float, float]


@dataclass(frozen=True)
class LioSettings:
    primary_lidar: str = "front"
    auxiliary_lidars: tuple[str, ...] = ()
    cube_side_length_m: float = 1000.0
    det_range_m: float = 70.0
    filter_size_map_m: float = 0.15
    filter_size_surf_m: float = 0.15
    blind_m: float = 0.5
    print_interval_s: float = 1.0
    max_auxiliary_skew_s: float = 0.02
    min_imu_samples: int = 8
    max_scan_duration_s: float = 0.12
    max_lidar_frame_gap_s: float = 1.0
    warmup_frames: int = 3
    match_distance_m: float = 2.0
    match_iterations: int = 3
    plane_fit_mode: str = "pca"
    require_imu: bool = True
    max_imu_gap_s: float = 0.05
    max_imu_boundary_gap_s: float = 0.02
    imu_startup_timeout_s: float = 1.0
    max_match_failures: int = 5


@dataclass(frozen=True)
class BodyFilterSettings:
    enabled: bool = False
    urdf_file: Path = Path()
    package_path: Path = Path()
    link_padding_m: float = 0.04
    joint_timeout_s: float = 1.0
    envelopes: tuple[UrdfLinkEnvelope, ...] = ()


@dataclass(frozen=True)
class GridSettings:
    resolution_m: float = 0.05
    min_height_m: float = -0.25
    max_height_m: float = 1.8
    margin_cells: int = 5
    update_interval_s: float = 1.0
    height_resolution_m: float = 0.2
    max_ray_range_m: float = 30.0
    max_rays: int = 2048
    planar_min_observations: int = 2
    planar_max_range_m: float = 10.0
    polar_bins: int = 180
    polar_closest_margin_m: float = 0.2
    free_end_margin_m: float = 0.2
    score_hit: int = 2
    score_miss: int = 1
    score_max: int = 8
    score_min: int = -4
    score_occupied: int = 3


@dataclass(frozen=True)
class LoopSettings:
    enabled: bool = False
    search_radius_m: float = 8.0
    min_keyframe_gap: int = 30
    neighbor_keyframes: int = 2
    min_candidate_spacing_m: float = 1.0
    min_points: int = 50
    max_correction_m: float = 2.0
    max_correction_rad: float = 0.6
    min_inlier_ratio: float = 0.4
    max_rmse_m: float = 0.3
    vgicp_resolution_m: float = 0.5
    vgicp_max_correspondence_distance_m: float = 1.0
    vgicp_num_threads: int = 2
    odom_rot_sigmas_rad: tuple[float, float, float] = (0.05, 0.05, 0.05)
    odom_trans_sigmas_m: tuple[float, float, float] = (0.02, 0.02, 0.02)
    loop_rot_sigmas_rad: tuple[float, float, float] = (0.1, 0.1, 0.1)
    loop_trans_sigmas_m: tuple[float, float, float] = (0.05, 0.05, 0.05)


@dataclass(frozen=True)
class OnlineSettings:
    keyframe_dist_m: float = 0.5
    keyframe_angle_rad: float = 0.2
    voxel_resolution_m: float = 0.15
    voxel_clearing: bool = True
    voxel_clear_observations: int = 3
    voxel_max_rays: int = 2048
    free_radius_m: float = 0.35
    map_point_stride: int = 1
    loop: LoopSettings = field(default_factory=LoopSettings)


@dataclass(frozen=True)
class MappingSettings:
    lio: LioSettings = field(default_factory=LioSettings)
    body_filter: BodyFilterSettings = field(default_factory=BodyFilterSettings)
    grid: GridSettings = field(default_factory=GridSettings)
    online: OnlineSettings = field(default_factory=OnlineSettings)
