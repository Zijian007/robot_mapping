"""Single-session persistent online map, 2D/3D observation projection, and async ingest worker.

Free of interactive reset/cancel/saved/discarded UI state machines: one OnlineMap instance
represents one forward mapping session from initialization to snapshot export.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .capabilities import kernels
from .grid import OccupancyGridSpec, PolarOccupancyGrid2D
from .loop_closure import AlignFunction, AsyncLoopWorker, LoopMatch, LoopSnapshot
from .pose_graph import PoseGraphBackend
from .pose_math import (
    is_se3,
    pose_parts_to_matrix,
    relative_se3,
    se3_rotation_angle,
    se3_translation_norm,
    transform_points,
)
from .settings import GridSettings, OnlineSettings
from .types import LioResult


@dataclass(frozen=True)
class SE3Pose:
    position: tuple[float, float, float]
    orientation_xyzw: tuple[float, float, float, float]

    def to_matrix(self) -> np.ndarray:
        return pose_parts_to_matrix(self.position, self.orientation_xyzw)


def pose_from_odom(odom: LioResult) -> SE3Pose:
    pos = odom["position"]
    quat = odom["orientation_xyzw"]
    return SE3Pose(
        position=(float(pos[0]), float(pos[1]), float(pos[2])),
        orientation_xyzw=(float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])),
    )


class KeyframeGate:
    """Full 3D translation + 3D SO(3) rotation keyframe gate."""

    def __init__(self, dist_m: float = 0.5, angle_rad: float = 0.2) -> None:
        self.dist_m = float(dist_m)
        self.angle_rad = float(angle_rad)
        self._last_matrix: np.ndarray | None = None

    def accept(self, lio_from_tracking: np.ndarray) -> bool:
        if self._last_matrix is None:
            self._last_matrix = lio_from_tracking.copy()
            return True
        delta = relative_se3(self._last_matrix, lio_from_tracking)
        if (
            se3_translation_norm(delta) >= self.dist_m
            or se3_rotation_angle(delta) >= self.angle_rad
        ):
            self._last_matrix = lio_from_tracking.copy()
            return True
        return False


@dataclass
class OnlineMapStats:
    keyframes: int = 0
    voxels: int = 0
    occupied_cells: int = 0
    free_cells: int = 0
    last_ingest_ms: float = 0.0
    loops: int = 0
    grid_observations: int = 0
    removed_voxels: int = 0


@dataclass(frozen=True)
class KeyframeRecord:
    lio_matrix: np.ndarray
    local_points: np.ndarray


@dataclass(frozen=True)
class GridObservation:
    anchor_id: int
    anchor_from_tracking: np.ndarray
    local_rays: np.ndarray
    keyframe: bool = False


@dataclass(frozen=True)
class MapSnapshot:
    version: int
    points: np.ndarray
    grid: tuple[np.ndarray, OccupancyGridSpec] | None
    map_from_lio: np.ndarray
    tracking_from_footprint: np.ndarray
    grid_min_height_m: float
    grid_max_height_m: float


class FrameTimings:
    """Bounded sliding-window stage latency percentiles."""

    def __init__(self, window: int = 256) -> None:
        self._samples: deque[dict[str, float]] = deque(maxlen=window)
        self._lock = threading.Lock()

    def add(self, sample: dict[str, float]) -> None:
        with self._lock:
            self._samples.append(dict(sample))

    def summary(self) -> dict[str, Any]:
        with self._lock:
            samples = list(self._samples)
        if not samples:
            return {"frames": 0, "last_ms": {}, "stages_ms": {}}
        stages: dict[str, dict[str, float]] = {}
        for name in samples[-1]:
            values = np.array([s[name] for s in samples], dtype=np.float64)
            p50, p95, p99 = np.percentile(values, [50, 95, 99])
            stages[name] = {
                "p50": float(p50),
                "p95": float(p95),
                "p99": float(p99),
                "max": float(values.max()),
            }
        return {"frames": len(samples), "last_ms": dict(samples[-1]), "stages_ms": stages}


def _project_observation(
    voxels: Any,
    grid: PolarOccupancyGrid2D,
    keyframe_points: np.ndarray | None,
    map_from_tracking: np.ndarray,
    tracking_from_footprint: np.ndarray,
    local_rays: np.ndarray,
) -> dict[str, float]:
    t0 = time.perf_counter()
    if keyframe_points is not None:
        voxels.add_points(transform_points(map_from_tracking, keyframe_points))
    voxel_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    map_rays = np.column_stack(
        (
            transform_points(map_from_tracking, local_rays[:, :3]),
            transform_points(map_from_tracking, local_rays[:, 3:]),
        )
    )
    robot_xy = tuple((map_from_tracking @ tracking_from_footprint)[:2, 3])
    grid.ingest_rays(map_rays, robot_xy=(float(robot_xy[0]), float(robot_xy[1])))
    grid_ms = (time.perf_counter() - t1) * 1000.0

    if voxels.clearing:
        t2 = time.perf_counter()
        voxels.ingest_rays(map_rays)
        voxel_ms += (time.perf_counter() - t2) * 1000.0
    return {"grid_ms": grid_ms, "voxel_ms": voxel_ms}


def _replay_observation(
    voxels: Any,
    grid: PolarOccupancyGrid2D,
    observation: GridObservation,
    keyframes: Sequence[KeyframeRecord],
    optimized_poses: Sequence[np.ndarray],
    tracking_from_footprint: np.ndarray,
) -> None:
    map_from_tracking = optimized_poses[observation.anchor_id] @ observation.anchor_from_tracking
    points = keyframes[observation.anchor_id].local_points if observation.keyframe else None
    _project_observation(
        voxels, grid, points, map_from_tracking, tracking_from_footprint, observation.local_rays
    )


class OnlineMap:
    """Own immutable observations and publish loop-corrected maps via atomic swap."""

    def __init__(
        self,
        grid_settings: GridSettings | None = None,
        online_settings: OnlineSettings | None = None,
        *,
        pose_graph: PoseGraphBackend | None = None,
        loop_align_fn: AlignFunction | None = None,
        deterministic_loop: bool = False,
    ) -> None:
        self.grid_settings = grid_settings or GridSettings()
        self.online_settings = online_settings or OnlineSettings()
        self.voxels = self._make_voxels()
        self.grid = self._make_grid()
        self.gate = KeyframeGate(
            self.online_settings.keyframe_dist_m, self.online_settings.keyframe_angle_rad
        )
        self.map_point_stride = max(1, int(self.online_settings.map_point_stride))
        self._lock = threading.RLock()
        self._backend_lock = threading.Lock()
        self._version = 0
        self._pose_revision = 0
        self._closed = False
        self._last_ingest_ms = 0.0
        self._projection_timings = {"grid_ms": 0.0, "voxel_ms": 0.0}
        self._deterministic_loop = deterministic_loop
        self._keyframe_count = 0
        self._grid_observation_count = 0
        self._keyframes: list[KeyframeRecord] = []
        self._grid_observations: list[GridObservation] = []
        self._last_grid_stamp: float | None = None
        self._last_input_stamp: float | None = None
        self._optimized_poses: list[np.ndarray] = []
        self._loop_edges: list[LoopMatch] = []
        self._map_from_lio = np.eye(4, dtype=np.float64)
        self._tracking_from_footprint = np.eye(4, dtype=np.float64)
        self._latest_map_from_footprint: np.ndarray | None = None
        self._pose_graph = pose_graph
        self._loop_worker: AsyncLoopWorker | None = None

        if self.online_settings.loop.enabled:
            if self._pose_graph is None:
                self._pose_graph = PoseGraphBackend(
                    self.online_settings.loop,
                    reference_step_m=max(0.25, self.online_settings.keyframe_dist_m),
                    reference_angle_rad=max(0.05, self.online_settings.keyframe_angle_rad),
                )
            self._loop_worker = AsyncLoopWorker(
                self,
                self.online_settings.loop,
                align_fn=loop_align_fn,
                deterministic=deterministic_loop,
            )

    def _make_voxels(self) -> Any:
        return kernels.VoxelStore(
            self.online_settings.voxel_resolution_m,
            clearing=self.online_settings.voxel_clearing,
            clear_observations=self.online_settings.voxel_clear_observations,
            max_ray_range_m=self.grid_settings.max_ray_range_m,
            max_rays=self.online_settings.voxel_max_rays,
        )

    def _make_grid(self) -> PolarOccupancyGrid2D:
        return PolarOccupancyGrid2D(
            self.grid_settings, free_radius_m=self.online_settings.free_radius_m
        )

    def start_loop_worker(self) -> None:
        if self._loop_worker is not None:
            self._loop_worker.start()

    def stop_loop_worker(self, *, drain: bool = False) -> None:
        if self._loop_worker is not None:
            self._loop_worker.stop(drain=drain)

    def cancel_pending_loops(self) -> None:
        with self._lock:
            self._pose_revision += 1

    @property
    def loop_error(self) -> str | None:
        return self._loop_worker.last_error if self._loop_worker is not None else None

    @property
    def projection_timings(self) -> dict[str, float]:
        with self._lock:
            return dict(self._projection_timings)

    def keyframe_count(self) -> int:
        with self._lock:
            return self._keyframe_count

    def stats(self) -> OnlineMapStats:
        with self._lock:
            return OnlineMapStats(
                keyframes=self._keyframe_count,
                voxels=len(self.voxels),
                occupied_cells=self.grid.occupied_count(),
                free_cells=self.grid.free_count(),
                last_ingest_ms=self._last_ingest_ms,
                loops=len(self._loop_edges),
                grid_observations=self._grid_observation_count,
                removed_voxels=self.voxels.removed_voxels,
            )

    def set_map_alignment(
        self,
        map_from_lio: np.ndarray,
        *,
        tracking_from_footprint: np.ndarray | None = None,
    ) -> bool:
        map_tf = np.asarray(map_from_lio, dtype=np.float64)
        if not is_se3(map_tf):
            raise ValueError("invalid map_from_lio alignment")
        base_tf = (
            np.eye(4, dtype=np.float64)
            if tracking_from_footprint is None
            else np.asarray(tracking_from_footprint, dtype=np.float64)
        )
        if not is_se3(base_tf):
            raise ValueError("invalid tracking_from_footprint extrinsic")
        with self._lock:
            if self._keyframe_count or self._closed:
                return False
            self._map_from_lio = map_tf.copy()
            self._tracking_from_footprint = base_tf.copy()
            return True

    def ingest_odom(self, odom: LioResult) -> bool:
        if odom.get("status") != "scan_to_map" or odom.get("lidar_update_valid") is not True:
            return False
        if "scan_body_points" not in odom or "scan_body_rays" not in odom:
            raise RuntimeError("FAST-LIO2 output missing scan_body_points or scan_body_rays")
        return self.ingest_local_points(
            pose_from_odom(odom),
            odom["scan_body_points"],
            rays=odom["scan_body_rays"],
            stamp=odom.get("stamp"),
        )

    def ingest_local_points(
        self,
        pose: SE3Pose,
        points: np.ndarray | Sequence[Sequence[float]],
        *,
        rays: np.ndarray | Sequence[Sequence[float]],
        stamp: float | None = None,
    ) -> bool:
        started_at = time.perf_counter()
        lio_from_tracking = pose.to_matrix()
        if not is_se3(lio_from_tracking):
            raise ValueError("non-finite or invalid keyframe pose")
        if stamp is not None and not math.isfinite(stamp):
            raise ValueError("observation stamp must be finite")
        retain = self.online_settings.loop.enabled
        pts = np.asarray(points, dtype=np.float32 if retain else np.float64)
        if pts.size == 0:
            return False
        if pts.ndim != 2 or pts.shape[1] < 3:
            raise ValueError("points must be (N, >=3)")
        pts = pts[np.isfinite(pts[:, :3]).all(axis=1), :3][:: self.map_point_stride].copy()
        if len(pts) == 0:
            return False
        pts.flags.writeable = False

        local_rays = np.asarray(rays, dtype=np.float32 if retain else np.float64)
        if local_rays.ndim != 2 or local_rays.shape[1] != 6 or not np.isfinite(local_rays).all():
            raise ValueError("scan_body_rays must be finite (N, 6)")

        with self._lock:
            if self._closed:
                return False
            if stamp is not None:
                if self._last_input_stamp is not None and stamp < self._last_input_stamp:
                    raise ValueError("observation timestamps moved backwards")
                if stamp == self._last_input_stamp:
                    return False
                self._last_input_stamp = stamp

            is_kf = self.gate.accept(lio_from_tracking)
            interval_s = self.grid_settings.update_interval_s
            timed_update = (
                interval_s > 0.0
                and stamp is not None
                and (self._last_grid_stamp is None or stamp - self._last_grid_stamp >= interval_s)
            )
            map_from_tracking = (
                self._map_from_lio @ lio_from_tracking
                if not self._optimized_poses
                else (
                    self._optimized_poses[-1]
                    @ relative_se3(self._keyframes[-1].lio_matrix, lio_from_tracking)
                )
            )
            self._latest_map_from_footprint = map_from_tracking @ self._tracking_from_footprint
            if not is_kf and not timed_update:
                return False

            node_id = self._keyframe_count
            if is_kf:
                self._keyframe_count += 1
            if retain:
                if is_kf:
                    self._keyframes.append(KeyframeRecord(lio_from_tracking, pts))
                    self._optimized_poses.append(map_from_tracking)
                anchor_from_tracking = (
                    np.eye(4)
                    if is_kf
                    else relative_se3(self._keyframes[-1].lio_matrix, lio_from_tracking)
                )
                anchor_from_tracking.flags.writeable = False
                local_rays = local_rays.copy()
                local_rays.flags.writeable = False
                self._grid_observations.append(
                    GridObservation(
                        len(self._keyframes) - 1, anchor_from_tracking, local_rays, is_kf
                    )
                )
            self._projection_timings = _project_observation(
                self.voxels,
                self.grid,
                pts if is_kf else None,
                map_from_tracking,
                self._tracking_from_footprint,
                local_rays,
            )
            self._grid_observation_count += 1
            self._last_grid_stamp = stamp
            self._version += 1
            self._last_ingest_ms = (time.perf_counter() - started_at) * 1000.0

        if is_kf and self._loop_worker is not None:
            self._loop_worker.submit(node_id)
        return is_kf

    def loop_snapshot(self) -> LoopSnapshot | None:
        with self._lock:
            if self._closed or not self._keyframes:
                return None
            return LoopSnapshot(
                pose_revision=self._pose_revision,
                clouds=tuple(kf.local_points for kf in self._keyframes),
                poses=tuple(pose.copy() for pose in self._optimized_poses),
            )

    def loop_snapshot_current(self, snapshot: LoopSnapshot) -> bool:
        with self._lock:
            return not self._closed and snapshot.pose_revision == self._pose_revision

    def accept_loop(self, match: LoopMatch) -> bool:
        if self._pose_graph is None or not is_se3(match.T_match_query):
            return False
        cfg = self.online_settings.loop
        if not all(
            math.isfinite(v)
            for v in (match.fitness, match.rmse_m, match.correction_m, match.correction_rad)
        ):
            return False
        if (
            not cfg.min_inlier_ratio <= match.fitness <= 1.0
            or not 0.0 <= match.rmse_m <= cfg.max_rmse_m
            or not 0.0 <= match.correction_m <= cfg.max_correction_m
            or not 0.0 <= match.correction_rad <= cfg.max_correction_rad
        ):
            return False

        with self._backend_lock:
            with self._lock:
                if self._closed or match.pose_revision != self._pose_revision:
                    return False
                kf_count = len(self._keyframes)
                if not 0 <= match.match_id < match.query_id < kf_count:
                    return False
                if any(
                    (e.match_id, e.query_id) == (match.match_id, match.query_id)
                    for e in self._loop_edges
                ):
                    return False
                keyframes = list(self._keyframes)
                grid_observations = list(self._grid_observations)
                initial_poses = [p.copy() for p in self._optimized_poses]
                tracking_from_footprint = self._tracking_from_footprint.copy()

            graph = self._pose_graph
            try:
                # Ingestion may already have passed this query. Keep
                # the iSAM2 update sequence independent of thread scheduling.
                graph_end = kf_count
                if self._deterministic_loop:
                    last_query = max((edge.query_id for edge in self._loop_edges), default=-1)
                    graph_end = max(last_query, match.query_id) + 1
                rebuilding = graph.size == 0
                for kf_idx in range(graph.size, graph_end):
                    if kf_idx % 16 == 0 and not self._match_current(match):
                        graph.reset()
                        return False
                    rel = (
                        None
                        if kf_idx == 0
                        else relative_se3(
                            keyframes[kf_idx - 1].lio_matrix, keyframes[kf_idx].lio_matrix
                        )
                    )
                    graph.add_keyframe(initial_poses[kf_idx], relative_to_prev=rel)
                if rebuilding:
                    for edge in self._loop_edges:
                        graph.add_loop(edge.match_id, edge.query_id, edge.T_match_query)
                graph.add_loop(match.match_id, match.query_id, match.T_match_query)
                optimized_poses = graph.optimized_matrices()
                for idx in range(graph_end, kf_count):
                    rel = relative_se3(keyframes[idx - 1].lio_matrix, keyframes[idx].lio_matrix)
                    optimized_poses.append(optimized_poses[-1] @ rel)

                voxels = self._make_voxels()
                grid = self._make_grid()
                for idx, obs in enumerate(grid_observations):
                    if idx % 16 == 0 and not self._match_current(match):
                        graph.reset()
                        return False
                    _replay_observation(
                        voxels, grid, obs, keyframes, optimized_poses, tracking_from_footprint
                    )

                while True:
                    with self._lock:
                        if self._closed or self._pose_revision != match.pose_revision:
                            graph.reset()
                            return False
                        pending_kfs = self._keyframes[len(keyframes) :]
                        pending_obs = self._grid_observations[len(grid_observations) :]
                        if not pending_kfs and not pending_obs:
                            self.voxels = voxels
                            self.grid = grid
                            self._optimized_poses = optimized_poses
                            latest = grid_observations[-1]
                            self._latest_map_from_footprint = (
                                optimized_poses[latest.anchor_id]
                                @ latest.anchor_from_tracking
                                @ tracking_from_footprint
                            )
                            self._loop_edges.append(match)
                            self._pose_revision += 1
                            self._version += 1
                            return True
                    for kf in pending_kfs:
                        pose = optimized_poses[-1] @ relative_se3(
                            keyframes[-1].lio_matrix, kf.lio_matrix
                        )
                        keyframes.append(kf)
                        optimized_poses.append(pose)
                    for obs in pending_obs:
                        _replay_observation(
                            voxels, grid, obs, keyframes, optimized_poses, tracking_from_footprint
                        )
                        grid_observations.append(obs)
            except BaseException:
                graph.reset()
                raise

    def _match_current(self, match: LoopMatch) -> bool:
        with self._lock:
            return not self._closed and self._pose_revision == match.pose_revision

    def snapshot_grid(self) -> tuple[np.ndarray, OccupancyGridSpec] | None:
        with self._lock:
            if self.grid.values is None or self.grid.spec is None:
                return None
            return self.grid.values.copy(), self.grid.spec

    def latest_footprint_pose(self) -> np.ndarray | None:
        with self._lock:
            return (
                None
                if self._latest_map_from_footprint is None
                else self._latest_map_from_footprint.copy()
            )

    def export_snapshot(self) -> MapSnapshot | None:
        """Close further ingress and return an immutable snapshot, or None if no keyframes exist."""
        with self._lock:
            self._closed = True
            if not self._keyframe_count:
                return None
            return MapSnapshot(
                version=self._version,
                points=self.voxels.surface_points_array(),
                grid=self.snapshot_grid(),
                map_from_lio=self._map_from_lio.copy(),
                tracking_from_footprint=self._tracking_from_footprint.copy(),
                grid_min_height_m=self.grid_settings.min_height_m,
                grid_max_height_m=self.grid_settings.max_height_m,
            )


class MapIngestWorker:
    """Single-slot background map projection worker off the LIO thread."""

    def __init__(
        self,
        online_map: OnlineMap,
        *,
        drop_stale: bool,
        on_keyframe: Callable[[], None] | None = None,
    ) -> None:
        self._map = online_map
        self._drop_stale = bool(drop_stale)
        self._on_keyframe = on_keyframe or (lambda: None)
        self._condition = threading.Condition()
        self._pending: LioResult | None = None
        self._busy = False
        self._closing = False
        self._thread: threading.Thread | None = None
        self.error: BaseException | None = None
        self.submitted = 0
        self.dropped = 0
        self.ingested = 0
        self.timings = FrameTimings()
        self.last_ms: dict[str, float] = {"map_ms": 0.0, "grid_ms": 0.0, "voxel_ms": 0.0}

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="mapping-ingest", daemon=True)
        self._thread.start()

    def check(self) -> None:
        if self.error is not None:
            raise RuntimeError(f"map update failed: {self.error}") from self.error

    def submit(self, odom: LioResult) -> None:
        with self._condition:
            self.check()
            if self._closing:
                raise RuntimeError("map ingest worker is closed")
            if self._drop_stale:
                if self._pending is not None:
                    self.dropped += 1
            else:
                while self._pending is not None and self.error is None:
                    self._condition.wait()
                self.check()
            self._pending = odom
            self.submitted += 1
            self._condition.notify_all()

    def wait_idle(self, timeout: float | None = None) -> bool:
        with self._condition:
            return self._condition.wait_for(
                lambda: (self._pending is None and not self._busy) or self.error is not None,
                timeout=timeout,
            )

    def stop(self, timeout: float = 15.0) -> None:
        with self._condition:
            self._closing = True
            self._condition.notify_all()
        if self._thread is not None:
            self._thread.join(timeout)
            if self._thread.is_alive():
                raise TimeoutError("map ingest worker did not finish")
            self._thread = None
        self.check()

    def _run(self) -> None:
        while True:
            with self._condition:
                while self._pending is None and not self._closing:
                    self._condition.wait()
                if self._pending is None:
                    return
                odom = self._pending
                self._pending = None
                self._busy = True
                self._condition.notify_all()
            try:
                t0 = time.monotonic()
                is_kf = self._map.ingest_odom(odom)
                sample = {"map_ms": (time.monotonic() - t0) * 1000.0}
                sample.update(self._map.projection_timings)
                self.last_ms = sample
                self.timings.add(sample)
                self.ingested += 1
                if is_kf:
                    self._on_keyframe()
            except BaseException as exc:
                with self._condition:
                    self.error = exc
                    self._busy = False
                    self._condition.notify_all()
                return
            with self._condition:
                self._busy = False
                self._condition.notify_all()
