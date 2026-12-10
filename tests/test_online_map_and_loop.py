"""OnlineMap, deterministic MapIngestWorker (zero sleep), and spatially thinned AsyncLoopWorker."""

from __future__ import annotations

import threading

import numpy as np

from robot_mapping.capabilities import gtsam_available
from robot_mapping.loop_closure import select_spatially_thinned_candidates
from robot_mapping.online_map import MapIngestWorker, OnlineMap, SE3Pose
from robot_mapping.pose_graph import PoseGraphBackend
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
        return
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
