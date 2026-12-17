"""Single-pass C++ PolarOccupancyGrid2D: layered hits/clearing, polar sector cut, and end margin."""

from __future__ import annotations

import numpy as np
import pytest

from robot_mapping.config import settings_from_mapping
from robot_mapping.grid import FREE, OCCUPIED, UNKNOWN, PolarOccupancyGrid2D
from robot_mapping.settings import GridSettings


def _cell(grid: PolarOccupancyGrid2D, x: float, y: float) -> int:
    assert grid.values is not None and grid.spec is not None
    row, col = grid.spec.world_to_grid(np.array([[x, y]], dtype=np.float64))
    return int(grid.values[row[0], col[0]])


def test_two_hits_confirm_obstacle_and_polar_sector_blocks_clearing_behind_low_obstacle() -> None:
    cfg = GridSettings(
        resolution_m=0.1,
        min_height_m=0.0,
        max_height_m=2.0,
        height_resolution_m=0.2,
        planar_min_observations=2,
        planar_max_range_m=6.0,
        polar_bins=180,
        polar_closest_margin_m=0.15,
        free_end_margin_m=0.1,
        score_hit=2,
        score_miss=2,
        score_max=4,
        score_min=-4,
        score_occupied=3,
    )
    grid = PolarOccupancyGrid2D(cfg, free_radius_m=0.2)

    # Low obstacle at x=2.0, z=0.3; tall back wall in same azimuth sector at x=4.5, z=1.5.
    rays = np.array(
        [
            [0.0, 0.0, 0.5, 2.05, 0.02, 0.3],
            [0.0, 0.0, 0.5, 4.55, 0.02, 1.5],
        ],
        dtype=np.float64,
    )
    # Single observation: obstacle score=2 (<3) -> still UNKNOWN, planar count=1 (<2).
    grid.ingest_rays(rays, robot_xy=(0.0, 0.0))
    assert _cell(grid, 2.05, 0.02) == UNKNOWN

    # Second observation: obstacle confirmed OCCUPIED; space in front [0.5..1.8] becomes FREE,
    # while space behind the low obstacle [2.5..4.0] stays UNKNOWN due to polar sector truncation!
    grid.ingest_rays(rays, robot_xy=(0.0, 0.0))
    assert _cell(grid, 2.05, 0.02) == OCCUPIED
    assert _cell(grid, 4.55, 0.02) == OCCUPIED
    assert _cell(grid, 1.05, 0.02) == FREE
    assert _cell(grid, 3.05, 0.02) == UNKNOWN


def test_dynamic_ghost_cleared_only_by_same_height_layer_penetration() -> None:
    cfg = GridSettings(
        resolution_m=0.1,
        min_height_m=0.0,
        max_height_m=2.0,
        height_resolution_m=0.5,
        planar_min_observations=2,
        free_end_margin_m=0.1,
        score_hit=2,
        score_miss=2,
        score_max=4,
        score_occupied=3,
    )
    grid = PolarOccupancyGrid2D(cfg, free_radius_m=0.15)
    person_ray = np.array([[0.0, 0.0, 0.3, 1.55, 0.05, 0.3]], dtype=np.float64)
    grid.ingest_rays(person_ray)
    grid.ingest_rays(person_ray)
    assert _cell(grid, 1.55, 0.05) == OCCUPIED

    # A high ray at z=1.6 passing OVER x=1.55 must NOT erase the z=0.3 obstacle.
    high_ray = np.array([[0.0, 0.0, 1.6, 3.55, 0.05, 1.6]], dtype=np.float64)
    grid.ingest_rays(high_ray)
    grid.ingest_rays(high_ray)
    assert _cell(grid, 1.55, 0.05) == OCCUPIED

    # Same-height z=0.3 rays passing through x=1.55 to back wall x=3.55 clear the ghost
    # and mark the column FREE.
    clear_ray = np.array([[0.0, 0.0, 0.3, 3.55, 0.05, 0.3]], dtype=np.float64)
    for _ in range(3):
        grid.ingest_rays(clear_ray)
    assert _cell(grid, 1.55, 0.05) == FREE


def test_oblique_ray_respects_subcell_offsets_in_both_traversals() -> None:
    grid = PolarOccupancyGrid2D(GridSettings(resolution_m=0.05))
    hit = np.array([[0, 0, 0.4, 1.075, 0.425, 0.4]])
    ray = np.array([[0.001, 0.049, 0.4, 2.001, 0.849, 0.4]])
    for _ in range(2):
        grid.ingest_rays(hit)
    for _ in range(8):
        grid.ingest_rays(ray)
    assert _cell(grid, 1.075, 0.425) == OCCUPIED
    assert _cell(grid, 1.075, 0.475) == FREE
    assert _cell(grid, 1.575, 0.675) == FREE


def test_planar_ray_stops_at_crossed_column_and_skips_corner_contacts() -> None:
    grid = PolarOccupancyGrid2D(GridSettings(resolution_m=0.05))
    for _ in range(2):
        grid.ingest_rays(np.array([[0, 0, 0.2, 1.075, 0.475, 0.2]]))
    for _ in range(3):
        grid.ingest_rays(np.array([[0.001, 0.049, 1.4, 2.001, 0.849, 1.4]]))
    assert _cell(grid, 1.075, 0.475) == OCCUPIED
    assert _cell(grid, 1.575, 0.675) == UNKNOWN
    for _ in range(3):
        grid.ingest_rays(np.array([[0, 0, 1.4, 0.8, 0.8, 1.4]]))
    assert _cell(grid, 0.525, 0.475) == UNKNOWN
    assert _cell(grid, 0.525, 0.525) == FREE


@pytest.mark.parametrize("descending", [False, True])
def test_steep_ray_clears_every_crossed_height_layer(descending: bool) -> None:
    cfg = GridSettings(resolution_m=0.05, min_height_m=0, height_resolution_m=0.1)
    grid = PolarOccupancyGrid2D(cfg)
    # A single horizontal cell contains six distinct intermediate returns.
    hits = np.array([[0, 0, z, 0.075, 0.025, z] for z in np.arange(0.55, 1.1, 0.1)])
    for _ in range(2):
        grid.ingest_rays(hits)
    assert _cell(grid, 0.075, 0.025) == OCCUPIED
    start, end = [0.015, 0.025, 0.05], [0.135, 0.025, 1.55]
    ray = np.array([end + start if descending else start + end])
    for _ in range(5):
        grid.ingest_rays(ray)
    assert _cell(grid, 0.075, 0.025) == FREE


def test_free_margin_and_partial_top_layer_limit_misses() -> None:
    cfg = GridSettings(min_height_m=0, max_height_m=1.05, height_resolution_m=0.1)
    grid = PolarOccupancyGrid2D(cfg)
    hit = np.array([[0, 0, 1.02, 1.025, 0.025, 1.02]])
    for _ in range(2):
        grid.ingest_rays(hit)
    for _ in range(6):
        grid.ingest_rays(np.array([[0, 0, 1.02, 1.18, 0.025, 1.02]]))
        grid.ingest_rays(np.array([[0, 0, 1.07, 2.05, 0.025, 1.07]]))
    assert _cell(grid, 1.025, 0.025) == OCCUPIED


def test_zero_width_height_band_rejected_by_config_and_native() -> None:
    with pytest.raises(ValueError, match="min_height_m"):
        settings_from_mapping({"grid": {"min_height_m": 1.0, "max_height_m": 1.0}})
    grid = PolarOccupancyGrid2D(GridSettings(min_height_m=1, max_height_m=1))
    with pytest.raises(ValueError, match="invalid polar_grid_update"):
        grid.ingest_rays(np.array([[0, 0, 1, 1, 0, 1]]))
