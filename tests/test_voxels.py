"""C++17 VoxelStore: isotropic 3D Amanatides-Woo DDA clearing, 26-neighbor protection, and surface mean."""

from __future__ import annotations

import numpy as np

from robot_mapping.capabilities import kernels


def test_surface_points_preserve_subvoxel_mean_instead_of_snapping_to_grid() -> None:
    voxels = kernels.VoxelStore(resolution_m=0.2, clearing=False)
    voxels.add_points([[0.02, 0.04, 0.06], [0.06, 0.08, 0.10]])
    assert len(voxels) == 1
    surface = voxels.surface_points_array()
    centers = voxels.points_array()
    np.testing.assert_allclose(surface, [[0.04, 0.06, 0.08]], atol=1e-6)
    np.testing.assert_allclose(centers, [[0.10, 0.10, 0.10]], atol=1e-6)


def test_3d_dda_clears_diagonal_ray_through_voxel_and_rejects_corner_graze() -> None:
    voxels = kernels.VoxelStore(
        resolution_m=0.2, clearing=True, clear_observations=2, max_ray_range_m=10.0
    )
    # Voxel (5, 5, 2) spans [1.0..1.2, 1.0..1.2, 0.4..0.6].
    # Voxel (5, 6, 2) spans [1.0..1.2, 1.2..1.4, 0.4..0.6].
    voxels.add_points([[1.1, 1.1, 0.5], [1.01, 1.21, 0.5]])
    assert len(voxels) == 2

    # Diagonal 45-deg ray y = x at z = 0.5 crosses voxel (5, 5, 2) cleanly with chord 0.2*sqrt(2) = 0.283m >= 0.1m,
    # and misses/barely grazes (5, 6, 2) -> clears (5, 5, 2) in 2 observations while keeping (5, 6, 2).
    diag_ray = np.array([[0.0, 0.0, 0.5, 3.0, 3.0, 0.5]], dtype=np.float64)
    voxels.ingest_rays(diag_ray)
    assert len(voxels) == 2
    voxels.ingest_rays(diag_ray)
    assert len(voxels) == 1
    assert voxels.removed_voxels == 1
    np.testing.assert_allclose(voxels.surface_points_array(), [[1.01, 1.21, 0.5]], atol=1e-5)


def test_26_neighbor_hit_protects_adjacent_surface_from_clearing() -> None:
    voxels = kernels.VoxelStore(resolution_m=0.2, clearing=True, clear_observations=2)
    # Voxel (10, 0, 0) at x in [2.0, 2.2].
    voxels.add_points([[2.05, 0.05, 0.05]])
    # Ray 1 passes through (10, 0, 0) to x=4.0, while Ray 2 hits neighbor voxel (11, 0, 0) at x=2.25.
    rays = np.array(
        [
            [0.0, 0.05, 0.05, 4.0, 0.05, 0.05],
            [0.0, 0.15, 0.05, 2.25, 0.05, 0.05],
        ],
        dtype=np.float64,
    )
    for _ in range(4):
        voxels.ingest_rays(rays)
    assert len(voxels) == 1
    assert voxels.removed_voxels == 0
