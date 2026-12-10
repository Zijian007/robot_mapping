"""Expanding 2D polar-ray occupancy grid backed by C++17 polar_grid_update."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .capabilities import kernels
from .settings import GridSettings

UNKNOWN = -1
FREE = 0
OCCUPIED = 100


@dataclass(frozen=True)
class OccupancyGridSpec:
    width: int
    height: int
    resolution_m: float
    origin_x: float
    origin_y: float

    def world_to_grid(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        col = np.floor((xy[:, 0] - self.origin_x) / self.resolution_m).astype(np.int32)
        row = np.floor((xy[:, 1] - self.origin_y) / self.resolution_m).astype(np.int32)
        return row, col


class PolarOccupancyGrid2D:
    """Single-mode height-binned + polar-sector 2D ray occupancy accumulator."""

    def __init__(
        self,
        settings: GridSettings | None = None,
        *,
        free_radius_m: float = 0.35,
        expand_chunk_cells: int = 40,
    ) -> None:
        cfg = settings or GridSettings()
        self.cfg = cfg
        self.free_radius_m = float(free_radius_m)
        self.expand_chunk_cells = max(8, int(expand_chunk_cells))
        self._values: np.ndarray | None = None
        self._scores: np.ndarray | None = None
        self._planar_counts: np.ndarray | None = None
        self._origin_x = 0.0
        self._origin_y = 0.0
        self._width = 0
        self._height = 0
        self._last_footprint_xy: tuple[float, float] | None = None

    @property
    def values(self) -> np.ndarray | None:
        return self._values

    @property
    def spec(self) -> OccupancyGridSpec | None:
        if self._values is None:
            return None
        return OccupancyGridSpec(
            width=self._width,
            height=self._height,
            resolution_m=self.cfg.resolution_m,
            origin_x=self._origin_x,
            origin_y=self._origin_y,
        )

    @property
    def height_layers(self) -> int:
        return max(
            1,
            int(
                math.ceil(
                    (self.cfg.max_height_m - self.cfg.min_height_m) / self.cfg.height_resolution_m
                )
            ),
        )

    def occupied_count(self) -> int:
        return 0 if self._values is None else int(np.count_nonzero(self._values == OCCUPIED))

    def free_count(self) -> int:
        return 0 if self._values is None else int(np.count_nonzero(self._values == FREE))

    def _ensure_seed(self, x: float, y: float) -> None:
        if self._values is not None:
            return
        m = self.cfg.margin_cells
        side = 2 * m + 1
        self._width = side
        self._height = side
        self._origin_x = x - m * self.cfg.resolution_m
        self._origin_y = y - m * self.cfg.resolution_m
        self._values = np.full((side, side), UNKNOWN, dtype=np.int16)
        self._scores = np.zeros((side, side, self.height_layers), dtype=np.int8)
        self._planar_counts = np.zeros((side, side), dtype=np.int8)

    def _expand_to_include(self, xs: np.ndarray, ys: np.ndarray) -> None:
        assert (
            self._values is not None
            and self._scores is not None
            and self._planar_counts is not None
        )
        if xs.size == 0:
            return
        res = self.cfg.resolution_m
        pad = self.cfg.margin_cells * res
        need_min_x, need_max_x = float(xs.min()) - pad, float(xs.max()) + pad
        need_min_y, need_max_y = float(ys.min()) - pad, float(ys.max()) + pad
        cur_max_x = self._origin_x + self._width * res
        cur_max_y = self._origin_y + self._height * res

        left = right = bottom = top = 0
        if need_min_x < self._origin_x - 1e-9:
            left = max(self.expand_chunk_cells, int(math.ceil((self._origin_x - need_min_x) / res)))
            self._origin_x -= left * res
        if need_max_x > cur_max_x + 1e-9:
            right = max(self.expand_chunk_cells, int(math.ceil((need_max_x - cur_max_x) / res)))
        if need_min_y < self._origin_y - 1e-9:
            bottom = max(
                self.expand_chunk_cells, int(math.ceil((self._origin_y - need_min_y) / res))
            )
            self._origin_y -= bottom * res
        if need_max_y > cur_max_y + 1e-9:
            top = max(self.expand_chunk_cells, int(math.ceil((need_max_y - cur_max_y) / res)))

        if not (left or right or bottom or top):
            return
        new_h = self._height + bottom + top
        new_w = self._width + left + right
        new_values = np.full((new_h, new_w), UNKNOWN, dtype=np.int16)
        new_values[bottom : bottom + self._height, left : left + self._width] = self._values
        self._values = new_values
        self._scores = np.pad(self._scores, ((bottom, top), (left, right), (0, 0)))
        self._planar_counts = np.pad(self._planar_counts, ((bottom, top), (left, right)))
        self._height = new_h
        self._width = new_w

    def ingest_rays(
        self,
        rays: np.ndarray,
        robot_xy: tuple[float, float] | None = None,
    ) -> None:
        arr = np.asarray(rays, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 6 or not np.isfinite(arr).all():
            raise ValueError("rays must be finite (N, 6): origin xyz, endpoint xyz")
        if len(arr) == 0:
            return
        distances = np.linalg.norm(arr[:, 3:] - arr[:, :3], axis=1)
        valid = distances > 1e-6
        arr = arr[valid]
        distances = distances[valid]
        if len(arr) == 0:
            return

        seed_x, seed_y = robot_xy if robot_xy is not None else (float(arr[0, 0]), float(arr[0, 1]))
        self._ensure_seed(seed_x, seed_y)
        clipped = (
            arr[:, :3]
            + (arr[:, 3:] - arr[:, :3])
            * np.minimum(1.0, self.cfg.max_ray_range_m / distances)[:, None]
        )
        xs = np.concatenate((arr[:, 0], clipped[:, 0]))
        ys = np.concatenate((arr[:, 1], clipped[:, 1]))
        if robot_xy is not None:
            xs = np.append(xs, robot_xy[0])
            ys = np.append(ys, robot_xy[1])
        self._expand_to_include(xs, ys)

        assert (
            self._scores is not None
            and self._values is not None
            and self._planar_counts is not None
        )
        current_fp = None if robot_xy is None else (float(robot_xy[0]), float(robot_xy[1]))
        kernels.polar_grid_update(
            arr,
            self._scores,
            self._values,
            self._planar_counts,
            self._origin_x,
            self._origin_y,
            self.cfg.resolution_m,
            self.cfg.min_height_m,
            self.cfg.max_height_m,
            self.cfg.height_resolution_m,
            self.cfg.max_ray_range_m,
            self.cfg.max_rays,
            self.free_radius_m,
            self._last_footprint_xy,
            current_fp,
            self.cfg.planar_min_observations,
            self.cfg.planar_max_range_m,
            self.cfg.polar_bins,
            self.cfg.polar_closest_margin_m,
            self.cfg.free_end_margin_m,
            self.cfg.score_hit,
            self.cfg.score_miss,
            self.cfg.score_min,
            self.cfg.score_max,
            self.cfg.score_occupied,
        )
        self._last_footprint_xy = current_fp
