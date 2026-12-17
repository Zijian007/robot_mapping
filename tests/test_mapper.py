"""Mapper linear pipeline: lossless multi-LiDAR union window, IMU/joint guards, and gravity alignment."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from robot_mapping.fastlio import BackendScan
from robot_mapping.mapper import Mapper
from robot_mapping.online_map import OnlineMap
from robot_mapping.settings import BodyFilterSettings, LioSettings, MappingSettings
from robot_mapping.types import ImuBatch, LidarScan, LioResult, SensorFrame


def _make_scan(sensor_id: str, begin_ns: int, duration_ns: int = 100_000_000) -> LidarScan:
    xyz = np.array([[1.5, 0.0, 0.4], [2.0, 0.5, 0.4], [2.5, -0.5, 0.4]], dtype=np.float32)
    offsets = np.array([0, duration_ns // 2, duration_ns], dtype=np.int64)
    return LidarScan(
        sensor_id, f"lidar_{sensor_id}", "clk", begin_ns, duration_ns, begin_ns, xyz, offsets
    )


def _make_imu(begin_ns: int, end_ns: int, step_ns: int = 5_000_000) -> ImuBatch:
    times = np.arange(begin_ns, end_ns + 1, step_ns, dtype=np.int64)
    ang = np.zeros((len(times), 3), dtype=np.float64)
    acc = np.tile([0.0, 0.0, 9.81], (len(times), 1))
    return ImuBatch("imu_front", "clk", times, ang, acc)


class FakeLio:
    def __init__(self, *, init_frames: int = 1, valid: bool = True) -> None:
        self.init_frames = init_frames
        self.valid = valid
        self.calls: list[tuple[BackendScan, np.ndarray]] = []

    def process(self, scan: BackendScan, imu: np.ndarray) -> LioResult:
        idx = len(self.calls)
        self.calls.append((scan, imu))
        if idx < self.init_frames:
            return {"status": "initializing", "stamp": scan.frame_stamp}
        if not self.valid:
            return {
                "status": "prediction_only",
                "lidar_update_valid": False,
                "stamp": scan.frame_stamp,
            }
        pts = scan.points_array[:, :3].astype(np.float64)
        rays = np.column_stack((scan.points_array[:, 5:8].astype(np.float64), pts))
        return {
            "status": "scan_to_map",
            "lidar_update_valid": True,
            "stamp": scan.frame_stamp,
            "position": (float(idx) * 0.6, 0.0, 0.0),
            "orientation_xyzw": (0.0, 0.0, 0.0, 1.0),
            "scan_body_points": pts,
            "scan_body_rays": rays,
            "matched_points": len(pts),
        }

    def reset(self) -> None:
        self.calls.clear()


def test_lossless_multi_lidar_union_window_preserves_late_auxiliary_points() -> None:
    # Back scan starts 10 ms AFTER front scan: its tail point at +100 ms reaches front_begin + 110 ms,
    # which previously got clipped and dropped. Now union window keeps all 3 front + 3 back = 6 points!
    settings = MappingSettings(
        lio=LioSettings(
            primary_lidar="front",
            auxiliary_lidars=("back",),
            max_auxiliary_skew_s=0.02,
            print_interval_s=0.0,
        )
    )
    t_front = np.eye(4)
    t_back = np.array(
        [[-1, 0, 0, -0.4], [0, -1, 0, 0.0], [0, 0, 1, 0.0], [0, 0, 0, 1]], dtype=np.float64
    )
    lio = FakeLio(init_frames=1)
    online_map = OnlineMap()
    mapper = Mapper(
        settings,
        lidar_extrinsics={"front": t_front, "back": t_back},
        imu_frame_id="imu_front",
        clock_id="clk",
        online_map=online_map,
        lio=lio,
        verbose=False,
    )
    try:
        t0 = 1_000_000_000
        for k in range(2):
            fb = t0 + k * 100_000_000
            bb = fb + 10_000_000
            imu = _make_imu(fb - 200_000_000, bb + 100_000_000)
            res = mapper.step(
                SensorFrame(
                    primary_scan=_make_scan("front", fb),
                    imu_batch=imu,
                    auxiliary_scans={"back": _make_scan("back", bb)},
                )
            )
        assert res.valid_lidar_update
        assert res.auxiliary_points == 3
        merged_scan, _ = lio.calls[-1]
        assert len(merged_scan.points_array) == 6
        assert pytest.approx(merged_scan.scan_duration_s, rel=1e-6) == 0.110
        assert mapper.map_worker is not None
        mapper.map_worker.wait_idle(timeout=2.0)
        assert online_map.keyframe_count() == 1
    finally:
        mapper.close()


def test_consecutive_match_failures_and_imu_gap_abort_session() -> None:
    settings = MappingSettings(lio=LioSettings(max_match_failures=2, print_interval_s=0.0))
    lio = FakeLio(init_frames=1, valid=False)
    mapper = Mapper(
        settings,
        lidar_extrinsics={"front": np.eye(4)},
        imu_frame_id="imu_front",
        clock_id="clk",
        lio=lio,
        verbose=False,
    )
    try:
        t0 = 2_000_000_000
        mapper.step(
            SensorFrame(_make_scan("front", t0), _make_imu(t0 - 150_000_000, t0 + 100_000_000))
        )
        mapper.step(
            SensorFrame(
                _make_scan("front", t0 + 100_000_000),
                _make_imu(t0 + 100_000_000, t0 + 200_000_000),
            )
        )
        with pytest.raises(RuntimeError, match="激光匹配连续失败 2 帧"):
            mapper.step(
                SensorFrame(
                    _make_scan("front", t0 + 200_000_000),
                    _make_imu(t0 + 200_000_000, t0 + 300_000_000),
                )
            )
    finally:
        mapper.close()


def test_missing_joints_skip_then_abort_on_timeout(tmp_path: Path) -> None:
    urdf = tmp_path / "bot.urdf"
    urdf.write_text(
        '<robot name="b"><link name="base_link"/><link name="arm">'
        '<collision><geometry><box size="0.2 0.2 0.2"/></geometry></collision></link>'
        '<joint name="j1" type="revolute"><parent link="base_link"/><child link="arm"/></joint></robot>'
    )
    settings = MappingSettings(
        lio=LioSettings(print_interval_s=0.0),
        body_filter=BodyFilterSettings(
            enabled=True, urdf_file=urdf, package_path=tmp_path, joint_timeout_s=1e-6
        ),
    )
    mapper = Mapper(
        settings,
        lidar_extrinsics={"front": np.eye(4)},
        imu_frame_id="imu_front",
        clock_id="clk",
        lio=FakeLio(),
        verbose=False,
    )
    try:
        t0 = 3_000_000_000
        first = mapper.step(
            SensorFrame(_make_scan("front", t0), _make_imu(t0 - 150_000_000, t0 + 100_000_000))
        )
        assert not first.processed and first.status == "waiting_for_joints"
        with pytest.raises(RuntimeError, match="本体关节状态持续缺失"):
            mapper.step(
                SensorFrame(
                    _make_scan("front", t0 + 100_000_000),
                    _make_imu(t0, t0 + 200_000_000),
                )
            )
    finally:
        mapper.close()


def test_filtered_scans_cannot_hide_lidar_outage() -> None:
    lio = FakeLio()
    mapper = Mapper(
        MappingSettings(lio=LioSettings(max_lidar_frame_gap_s=0.15)),
        lidar_extrinsics={"front": np.eye(4)},
        imu_frame_id="imu_front",
        clock_id="clk",
        lio=lio,
        verbose=False,
    )
    try:
        scan = _make_scan("front", 1_000_000_000)
        mapper.step(SensorFrame(scan, _make_imu(850_000_000, scan.end_ns)))
        blind = replace(scan, begin_ns=scan.end_ns, xyz=np.zeros_like(scan.xyz))
        assert not mapper.step(SensorFrame(blind)).processed
        with pytest.raises(RuntimeError, match="时间跨度 0.200s 超过上限 0.150s"):
            mapper.step(SensorFrame(replace(blind, begin_ns=blind.end_ns)))
        assert len(lio.calls) == 1
    finally:
        mapper.close()


def test_gravity_mean_ignores_zero_acceleration(monkeypatch) -> None:
    from robot_mapping.pose_math import gravity_aligned_frame

    means = []

    def observe_mean(mean, heading, origin):
        means.append(mean)
        return gravity_aligned_frame(mean, heading, origin)

    monkeypatch.setattr("robot_mapping.mapper.gravity_aligned_frame", observe_mean)
    mapper = Mapper(
        MappingSettings(),
        lidar_extrinsics={"front": np.eye(4)},
        imu_frame_id="imu_front",
        clock_id="clk",
        online_map=OnlineMap(),
        lio=FakeLio(),
        verbose=False,
    )
    try:
        imu = _make_imu(850_000_000, 1_100_000_000)
        acc = imu.linear_acceleration.copy()
        acc[::2] = 0
        mapper.step(
            SensorFrame(_make_scan("front", 1_000_000_000), replace(imu, linear_acceleration=acc))
        )
        mapper.step(
            SensorFrame(_make_scan("front", 1_100_000_000), _make_imu(1_100_000_000, 1_200_000_000))
        )
        np.testing.assert_allclose(means, [[0, 0, 9.81]])
    finally:
        mapper.close()
