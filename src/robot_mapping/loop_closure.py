"""Asynchronous FastVGICP loop detection with spatial candidate thinning and junction preservation."""

from __future__ import annotations

import math
import threading
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial import cKDTree

from .capabilities import load_pygicp
from .pose_math import (
    is_se3,
    relative_se3,
    se3_rotation_angle,
    se3_translation_norm,
    transform_points,
)
from .settings import LoopSettings

AlignmentResult = tuple[np.ndarray, bool, float]
AlignFunction = Callable[..., AlignmentResult]

if TYPE_CHECKING:
    from .online_map import OnlineMap


@dataclass(frozen=True)
class LoopMatch:
    query_id: int
    match_id: int
    T_match_query: np.ndarray
    correction_m: float
    correction_rad: float
    fitness: float
    rmse_m: float
    pose_revision: int


@dataclass(frozen=True)
class LoopSnapshot:
    pose_revision: int
    clouds: tuple[np.ndarray, ...]
    poses: tuple[np.ndarray, ...]


class FastVGICPBackend:
    """Own one validated native binding; each call uses a fresh registration."""

    def __init__(self) -> None:
        self._registration_type = load_pygicp().FastVGICP

    def __call__(
        self,
        source_pts: np.ndarray,
        target_pts: np.ndarray,
        init_T_target_source: np.ndarray,
        *,
        resolution: float,
        max_correspondence_distance: float,
        num_threads: int = 2,
    ) -> AlignmentResult:
        reg = self._registration_type()
        src = np.asarray(source_pts, dtype=np.float64)
        tgt = np.asarray(target_pts, dtype=np.float64)
        for points in (src, tgt):
            if points.ndim != 2 or points.shape[1] < 3 or len(points) < 3:
                raise ValueError("point clouds must contain at least 3 finite XYZ points")
            if not np.isfinite(points[:, :3]).all():
                raise ValueError("point cloud contains non-finite coordinates")
        init = np.asarray(init_T_target_source, dtype=np.float64)
        if not is_se3(init):
            raise ValueError("invalid registration initial pose")
        reg.set_resolution(float(resolution))
        reg.set_max_correspondence_distance(float(max_correspondence_distance))
        reg.set_num_threads(int(num_threads))
        reg.set_input_target(tgt[:, :3])
        reg.set_input_source(src[:, :3])
        result = np.asarray(reg.align(init), dtype=np.float64)
        converged = bool(reg.has_converged()) and is_se3(result)
        mse = float(reg.get_fitness_score(float(max_correspondence_distance) ** 2))
        return result, converged and math.isfinite(mse), mse


def overlap_metrics(
    source: np.ndarray,
    target_tree: cKDTree,
    transform: np.ndarray,
    max_dist: float,
) -> tuple[float, float, int]:
    if len(source) == 0 or not is_se3(transform):
        return 0.0, math.inf, 0
    points = transform_points(transform, source)
    if not np.isfinite(points).all():
        return 0.0, math.inf, 0
    distances, _ = target_tree.query(points, distance_upper_bound=float(max_dist), workers=1)
    valid = np.isfinite(distances)
    hits = int(valid.sum())
    rmse = float(np.sqrt(np.mean(distances[valid] ** 2))) if hits else math.inf
    return hits / len(points), rmse, hits


def select_spatially_thinned_candidates(
    poses: tuple[np.ndarray, ...],
    query_pose: np.ndarray,
    max_cand_exclusive: int,
    *,
    search_radius_m: float,
    min_spacing_m: float,
) -> list[int]:
    """Select local distance-minima candidates within search_radius_m, spaced >= min_spacing_m."""
    if max_cand_exclusive <= 0:
        return []
    q_pos = query_pose[:3, 3]
    in_radius: list[tuple[float, int]] = []
    for idx in range(max_cand_exclusive):
        dist = float(np.linalg.norm(poses[idx][:3, 3] - q_pos))
        if dist <= search_radius_m:
            in_radius.append((dist, idx))
    in_radius.sort(key=lambda item: item[0])
    if min_spacing_m <= 0.0:
        return [idx for _, idx in in_radius]
    chosen: list[int] = []
    spacing_sq = min_spacing_m * min_spacing_m
    for _, idx in in_radius:
        c_pos = poses[idx][:3, 3]
        if all(float(np.sum((poses[prev][:3, 3] - c_pos) ** 2)) >= spacing_sq for prev in chosen):
            chosen.append(idx)
    return chosen


class AsyncLoopWorker:
    """Process queries in order, with optional backlog thinning."""

    def __init__(
        self,
        api: OnlineMap,
        config: LoopSettings,
        *,
        align_fn: AlignFunction | None = None,
        deterministic: bool = False,
    ) -> None:
        self._api = api
        self._deterministic = deterministic
        self._cancelled = False
        self.config = config
        self._align_fn = align_fn if align_fn is not None else FastVGICPBackend()
        self._pending: deque[int] = deque()
        self._condition = threading.Condition()
        self._closing = False
        self._busy = False
        self._thread: threading.Thread | None = None
        self.last_match: LoopMatch | None = None
        self.last_error: str | None = None
        self.attempts = 0
        self.accepts = 0

    def start(self) -> None:
        if not self.config.enabled or self._thread is not None:
            return
        with self._condition:
            self._closing = False
            self._cancelled = False
        self._thread = threading.Thread(target=self._run, name="mapping-loop", daemon=True)
        self._thread.start()

    def stop(self, *, drain: bool = False, timeout: float = 30.0) -> None:
        with self._condition:
            if drain and self._pending and self._thread is None:
                self.start()
            self._closing = True
            if not drain:
                self._cancelled = True
                self._pending.clear()
            self._condition.notify_all()
        if not drain:
            self._api.cancel_pending_loops()
        if self._thread is None:
            return
        self._thread.join(timeout=timeout)
        if self._thread.is_alive():
            if drain:
                self.stop(timeout=timeout)
                raise TimeoutError("loop worker drain timed out, remaining loops cancelled")
            raise TimeoutError("loop worker did not stop after cancellation")
        self._thread = None

    def submit(self, keyframe_id: int) -> None:
        if not self.config.enabled:
            return
        with self._condition:
            if self._closing:
                return
            self._pending.append(int(keyframe_id))
            # Bound backlog to 64 representative keyframes via even stride decimation
            # so narrow revisited junctions are retained rather than wiped out.
            if not self._deterministic and len(self._pending) > 64:
                items = list(self._pending)
                self._pending = deque(items[::2] + ([items[-1]] if len(items) % 2 == 0 else []))
            self._condition.notify_all()

    def wait_idle(self, timeout: float | None = None) -> bool:
        with self._condition:
            return self._condition.wait_for(
                lambda: not self._pending and not self._busy,
                timeout=timeout,
            )

    def _pop_next_query(self) -> int | None:
        with self._condition:
            while not self._pending and not self._closing:
                self._condition.wait()
            if not self._pending:
                return None
            query_id = self._pending.popleft()
            self._busy = True
            return query_id

    def _run(self) -> None:
        last_checked_pos: np.ndarray | None = None
        min_query_step_sq = max(0.5, self.config.min_candidate_spacing_m) ** 2
        while True:
            query_id = self._pop_next_query()
            if query_id is None:
                return
            try:
                snapshot = self._api.loop_snapshot()
                if snapshot is not None and query_id < len(snapshot.poses):
                    if not self._deterministic:
                        with self._condition:
                            has_backlog = bool(self._pending)
                        q_pos = snapshot.poses[query_id][:3, 3]
                        if (
                            has_backlog
                            and last_checked_pos is not None
                            and float(np.sum((q_pos - last_checked_pos) ** 2)) < min_query_step_sq
                        ):
                            continue
                        last_checked_pos = q_pos.copy()
                    self._process(query_id, snapshot)
            except Exception as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
            finally:
                with self._condition:
                    self._busy = False
                    self._condition.notify_all()

    def _process(self, query_id: int, snapshot: LoopSnapshot) -> None:
        cfg = self.config
        if not cfg.min_keyframe_gap <= query_id < len(snapshot.clouds):
            return
        q_pose, source = snapshot.poses[query_id], snapshot.clouds[query_id]
        if len(source) < cfg.min_points:
            return
        max_cand = query_id - cfg.min_keyframe_gap + 1
        candidates = select_spatially_thinned_candidates(
            snapshot.poses,
            q_pose,
            max_cand,
            search_radius_m=cfg.search_radius_m,
            min_spacing_m=cfg.min_candidate_spacing_m,
        )
        best: LoopMatch | None = None
        for cand in candidates:
            if self._cancelled or not self._api.loop_snapshot_current(snapshot):
                return
            c_pose = snapshot.poses[cand]
            init = relative_se3(c_pose, q_pose)
            chunks = [
                transform_points(relative_se3(c_pose, snapshot.poses[k]), snapshot.clouds[k])
                for k in range(
                    max(0, cand - cfg.neighbor_keyframes),
                    min(max_cand, cand + cfg.neighbor_keyframes + 1),
                )
            ]
            target = np.concatenate(chunks, axis=0)
            if len(target) < cfg.min_points or not np.isfinite(target).all():
                continue
            self.attempts += 1
            measured, converged, mse = self._align_fn(
                source,
                target,
                init,
                resolution=cfg.vgicp_resolution_m,
                max_correspondence_distance=cfg.vgicp_max_correspondence_distance_m,
                num_threads=cfg.vgicp_num_threads,
            )
            if not converged or not is_se3(measured) or not math.isfinite(mse) or mse < 0.0:
                continue
            correction = relative_se3(init, measured)
            corr_m, corr_r = se3_translation_norm(correction), se3_rotation_angle(correction)
            if corr_m > cfg.max_correction_m or corr_r > cfg.max_correction_rad:
                continue
            target_tree = cKDTree(target[:, :3])
            ratio, rmse, hits = overlap_metrics(
                source, target_tree, measured, cfg.vgicp_max_correspondence_distance_m
            )
            if ratio < cfg.min_inlier_ratio or hits < cfg.min_points or rmse > cfg.max_rmse_m:
                continue
            match = LoopMatch(
                query_id=query_id,
                match_id=cand,
                T_match_query=measured.copy(),
                correction_m=corr_m,
                correction_rad=corr_r,
                fitness=ratio,
                rmse_m=rmse,
                pose_revision=snapshot.pose_revision,
            )
            if best is None or (match.fitness, -match.rmse_m) > (best.fitness, -best.rmse_m):
                best = match
            # Early stop when a high-confidence match is found on the closest candidate.
            if (
                match.fitness >= max(0.75, cfg.min_inlier_ratio)
                and match.rmse_m <= 0.5 * cfg.max_rmse_m
            ):
                break

        if (
            best is not None
            and not self._cancelled
            and self._api.loop_snapshot_current(snapshot)
            and self._api.accept_loop(best)
        ):
            self.accepts += 1
            self.last_match = best
