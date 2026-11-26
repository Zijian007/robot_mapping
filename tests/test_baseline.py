"""Deterministic map geometry and native/reference parity for synthetic scenes."""

import numpy as np
import pytest

from robot_mapping.core import ray_grid, ray_voxels, spatial
from robot_mapping.core.map_types import SE3Pose
from robot_mapping.core.online_map import OnlineMap
from robot_mapping.core.pose_math import gravity_aligned_frame


@pytest.mark.parametrize("tilted", [False, True])
def test_map_matches_deterministic_native_and_reference_geometry(tilted, monkeypatch):
    mapping = OnlineMap(voxel_resolution=0.15, grid_resolution=0.05, keyframe_dist_th=0.1)
    with monkeypatch.context() as context:
        context.setattr(spatial, "kernels", None)
        context.setattr(ray_grid, "kernels", None)
        context.setattr(ray_voxels, "kernels", None)
        reference = OnlineMap(voxel_resolution=0.15, grid_resolution=0.05, keyframe_dist_th=0.1)
        scene = np.random.default_rng(19).normal(size=(600, 3)) + [3.0, 1.0, 0.3]
        alignment = gravity_aligned_frame([-0.15, 0.01, 1.0], [1, 0, 0]) if tilted else np.eye(4)
        reference.set_map_alignment(alignment)
        for x in (0.0, 1.0, 2.0, 1.0, 0.0):
            pts = scene - [x, 0, 0]
            rays = np.column_stack((np.zeros_like(pts), pts))
            reference.ingest_local_points(
                SE3Pose((x, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)), pts, rays=rays
            )
        ref_grid, ref_spec = reference.snapshot_grid()
        ref_scores = reference.grid._scores.copy()
        ref_points = reference.voxels.points_array()
        ref_surface = reference.voxels.surface_points_array()

    mapping.set_map_alignment(alignment)
    for x in (0.0, 1.0, 2.0, 1.0, 0.0):
        pts = scene - [x, 0, 0]
        rays = np.column_stack((np.zeros_like(pts), pts))
        mapping.ingest_local_points(SE3Pose((x, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)), pts, rays=rays)

    grid, spec = mapping.snapshot_grid()
    points = mapping.voxels.points_array()
    surface = mapping.voxels.surface_points_array()
    assert mapping.keyframe_count() == 5
    assert spec == ref_spec
    np.testing.assert_array_equal(grid, ref_grid)
    np.testing.assert_array_equal(mapping.grid._scores, ref_scores)
    np.testing.assert_array_equal(
        points[np.lexsort(points.T)], ref_points[np.lexsort(ref_points.T)]
    )
    np.testing.assert_allclose(
        surface[np.lexsort(points.T)], ref_surface[np.lexsort(ref_points.T)], atol=1e-5
    )
    np.testing.assert_allclose(mapping.freeze_for_save().map_from_lio, alignment)
