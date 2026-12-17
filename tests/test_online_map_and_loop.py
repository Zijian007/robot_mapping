"""OnlineMap, deterministic MapIngestWorker (zero sleep), and spatially thinned AsyncLoopWorker."""

from __future__ import annotations

import threading

import numpy as np
import pytest

from robot_mapping.capabilities import gtsam_available
from robot_mapping.loop_closure import LoopMatch, select_spatially_thinned_candidates
from robot_mapping.online_map import MapIngestWorker, OnlineMap, SE3Pose
from robot_mapping.pose_graph import PoseGraphBackend, scaled_odom_sigmas
from robot_mapping.pose_math import relative_se3
from robot_mapping.settings import GridSettings, LoopSettings, OnlineSettings


def test_map_ingest_worker_drop_stale_and_lossless_modes_without_sleep() -> None:
    online_map = OnlineMap()
    entered = threading.Event()
    release = threading.Event()
    real_ingest = online_map.ingest_odom

    def gated_ingest(odom):
        if odom["stamp"] == 1.0:
            entered.set()
            assert release.wait(timeout=2.0)
        return real_ingest(odom)

    online_map.ingest_odom = gated_ingest  # type: ignore[method-assign]
    worker = MapIngestWorker(online_map, drop_stale=True)
    worker.start()
    try:
        pts = np.array([[2.0, 0.0, 0.5]], dtype=np.float64)
        rays = np.array([[0.0, 0.0, 0.5, 2.0, 0.0, 0.5]], dtype=np.float64)

        def make_odom(x: float, ts: float):
            return {
                "status": "scan_to_map",
                "lidar_update_valid": True,
                "stamp": ts,
                "position": (x, 0.0, 0.0),
                "orientation_xyzw": (0.0, 0.0, 0.0, 1.0),
                "scan_body_points": pts,
                "scan_body_rays": rays,
            }

        worker.submit(make_odom(0.0, 1.0))
        assert entered.wait(timeout=2.0)
        # Submit two frames while worker is busy: first pending is replaced by newest (dropped=1).
        worker.submit(make_odom(1.0, 2.0))
        worker.submit(make_odom(2.0, 3.0))
        release.set()
        assert worker.wait_idle(timeout=2.0)
        assert worker.submitted == 3
        assert worker.dropped == 1
        assert worker.ingested == 2
        assert online_map.keyframe_count() == 2
    finally:
        worker.stop()


def test_candidate_spatial_thinning_keeps_distinct_clusters() -> None:
    poses = tuple(
        np.array([[1, 0, 0, i * 0.2], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float64)
        for i in range(20)
    )
    q_pose = poses[5].copy()
    chosen = select_spatially_thinned_candidates(
        poses, q_pose, 20, search_radius_m=3.0, min_spacing_m=1.0
    )
    assert chosen[0] == 5
    for a in chosen:
        for b in chosen:
            if a != b:
                assert abs(a - b) * 0.2 >= 1.0 - 1e-9


def test_loop_closure_rebuilds_map_and_catches_up_concurrent_observations() -> None:
    if not gtsam_available():
        pytest.skip("requires gtsam")
    loop_cfg = LoopSettings(
        enabled=True,
        min_keyframe_gap=4,
        neighbor_keyframes=1,
        min_points=5,
        search_radius_m=4.0,
        min_candidate_spacing_m=0.4,
    )
    online_cfg = OnlineSettings(keyframe_dist_m=0.4, loop=loop_cfg)
    grid_cfg = GridSettings(resolution_m=0.1, min_height_m=-0.5, max_height_m=2.0)

    rng = np.random.default_rng(7)
    cloud = rng.uniform([1.0, -0.5, 0.1], [2.5, 0.5, 1.2], size=(24, 3))
    rays = np.column_stack((np.zeros((24, 3)), cloud))

    def fake_align(src, tgt, init, **kwargs):
        # Snap loop closure cleanly to identity between match and query.
        return np.eye(4, dtype=np.float64), True, 0.001

    online_map = OnlineMap(
        grid_cfg,
        online_cfg,
        pose_graph=PoseGraphBackend(loop_cfg),
        loop_align_fn=fake_align,
    )
    online_map.start_loop_worker()
    try:
        # Walk out and return near origin with slight drift (0.25 m).
        waypoints = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0), (0.25, 0.0)]
        for idx, (x, y) in enumerate(waypoints):
            online_map.ingest_local_points(
                SE3Pose((x, y, 0.0), (0.0, 0.0, 0.0, 1.0)),
                cloud,
                rays=rays,
                stamp=float(idx + 1),
            )
        assert online_map._loop_worker is not None
        assert online_map._loop_worker.wait_idle(timeout=5.0)
        assert online_map.stats().loops == 1
        snap = online_map.export_snapshot()
        assert snap is not None and len(snap.points) > 0
        assert relative_se3(np.eye(4), snap.map_from_lio).shape == (4, 4)
    finally:
        online_map.stop_loop_worker()


def _translation(x):
    pose = np.eye(4)
    pose[0, 3] = x
    return pose


class TranslationGraph:
    """Integrate odometry from scratch, replacing positions at exact loop constraints."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.odometry = []
        self.edges = []

    @property
    def size(self):
        return len(self.odometry)

    def add_keyframe(self, pose, *, relative_to_prev):
        self.odometry.append(pose if relative_to_prev is None else relative_to_prev)

    def add_loop(self, i, j, transform):
        self.edges.append((i, j, transform))
        if j == 2:
            raise RuntimeError("interrupted graph update")

    def optimized_matrices(self):
        poses = []
        for step in self.odometry:
            poses.append(poses[-1] @ step if poses else step)
        for i, j, transform in self.edges:
            poses[j] = poses[i] @ transform
        return poses


def _ingest(online_map, x, stamp):
    points = np.array([[1, 0, 0.5], [1, 1, 0.5], [1, -1, 0.5]])
    return online_map.ingest_local_points(
        SE3Pose((x, 0, 0), (0, 0, 0, 1)),
        points,
        rays=np.column_stack((np.zeros_like(points), points)),
        stamp=stamp,
    )


def test_graph_reset_restores_accepted_edges_and_latest_anchored_footprint() -> None:
    graph = TranslationGraph()
    online = OnlineMap(
        online_settings=OnlineSettings(loop=LoopSettings(enabled=True)),
        pose_graph=graph,
        loop_align_fn=lambda *_: pytest.fail("unexpected registration"),
    )
    online.set_map_alignment(np.eye(4), tracking_from_footprint=_translation(0.25))
    for i in range(4):
        assert _ingest(online, float(i), i)
    assert not _ingest(online, 3.1, 4)

    def edge(i, j, x):
        return LoopMatch(j, i, _translation(x), 0.5, 0, 1, 0, online.loop_snapshot().pose_revision)

    assert online.accept_loop(edge(0, 1, 0.5))
    with pytest.raises(RuntimeError, match="interrupted graph update"):
        online.accept_loop(edge(0, 2, 1.5))
    assert graph.size == 0 and online.stats().loops == 1
    assert online.accept_loop(edge(1, 3, 1.5))
    assert online.stats().loops == 2
    poses = online.loop_snapshot().poses
    np.testing.assert_allclose(poses[1], _translation(0.5))
    np.testing.assert_allclose(poses[3], _translation(2.0))
    np.testing.assert_allclose(online.latest_footprint_pose(), _translation(2.35))


def test_deterministic_drain_processes_dense_backlog_in_order() -> None:
    checked = []

    def align(source, target, init, **kwargs):
        checked.append(float(source[0, 0]))
        return init, False, 0.0

    loop = LoopSettings(enabled=True, min_keyframe_gap=1, min_points=3, min_candidate_spacing_m=2)
    online = OnlineMap(
        online_settings=OnlineSettings(keyframe_dist_m=0.01, loop=loop),
        pose_graph=TranslationGraph(),
        loop_align_fn=align,
        deterministic_loop=True,
    )
    for i in range(70):
        points = np.full((3, 3), i + 1.0)
        assert online.ingest_local_points(
            SE3Pose((i * 0.02, 0, 0), (0, 0, 0, 1)), points, rays=np.empty((0, 6))
        )
    online.start_loop_worker()
    online.stop_loop_worker(drain=True)
    assert online.loop_error is None
    assert checked == list(range(2, 71))


@pytest.mark.parametrize("enabled", [False, True])
def test_only_loop_maps_retain_compact_measurements(enabled) -> None:
    online = OnlineMap(
        online_settings=OnlineSettings(loop=LoopSettings(enabled=enabled)),
        pose_graph=TranslationGraph(),
        loop_align_fn=lambda *_: pytest.fail("unexpected registration"),
    )
    for i in range(5):
        assert _ingest(online, float(i), i)
    assert online.stats().grid_observations == online.keyframe_count() == 5
    np.testing.assert_allclose(online.latest_footprint_pose(), _translation(4))
    if enabled:
        assert len(online._grid_observations) == 5
        assert all(obs.local_rays.dtype == np.float32 for obs in online._grid_observations)
        assert all(cloud.dtype == np.float32 for cloud in online.loop_snapshot().clouds)
    else:
        assert not online._grid_observations and not online._keyframes
        assert len(online.export_snapshot().points) > 0


def test_pure_rotation_scales_rotation_noise_independently() -> None:
    angle = 0.2
    pose = np.eye(4)
    c, s = np.cos(angle), np.sin(angle)
    pose[:2, :2] = [[c, -s], [s, c]]
    sigmas = scaled_odom_sigmas(pose, np.ones(6), 0.5, angle)
    np.testing.assert_allclose(sigmas, [1, 1, 1, 0.5, 0.5, 0.5])


def test_drain_timeout_cancels_inflight_and_pending_queries() -> None:
    entered, release = threading.Event(), threading.Event()

    def align(*args, **kwargs):
        entered.set()
        assert release.wait(2)
        return np.eye(4), True, 0.0

    loop = LoopSettings(enabled=True, min_keyframe_gap=1, min_points=3)
    online = OnlineMap(
        online_settings=OnlineSettings(loop=loop),
        pose_graph=TranslationGraph(),
        loop_align_fn=align,
        deterministic_loop=True,
    )
    for i in range(3):
        _ingest(online, float(i), i)
    online.start_loop_worker()
    worker = online._loop_worker
    try:
        assert entered.wait(2)
        with pytest.raises(TimeoutError):
            worker.stop(drain=True, timeout=0)
    finally:
        release.set()
        online.stop_loop_worker(drain=True)
    assert worker.attempts == 1 and online.stats().loops == 0
    assert online.loop_error is None
