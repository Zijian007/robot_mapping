"""Single-step linear LiDAR-inertial mapper: OBB self-filter -> multi-LiDAR merge -> LIO -> OnlineMap."""

from __future__ import annotations

import math
import sys
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from .capabilities import kernels
from .fastlio import BackendScan, create_fastlio_backend, prepare_single_scan
from .online_map import FrameTimings, MapIngestWorker, OnlineMap
from .pose_math import gravity_aligned_frame, invert_se3, is_se3, relative_se3
from .settings import MappingSettings
from .types import ImuBatch, LidarScan, LioBackend, LioResult, SensorFrame


@dataclass(frozen=True)
class StepResult:
    status: str
    processed: bool
    valid_lidar_update: bool
    body_removed: int
    auxiliary_points: int
    odom: LioResult | None = None


class Mapper:
    """Pure step-driven mapping engine with zero hardware, thread-loop, or file I/O dependencies."""

    def __init__(
        self,
        settings: MappingSettings,
        *,
        lidar_extrinsics: Mapping[str, np.ndarray],
        imu_from_lidar: np.ndarray | None = None,
        imu_frame_id: str = "imu",
        clock_id: str = "sensor",
        align_initial_base_frame: bool = True,
        online_map: OnlineMap | None = None,
        lio: LioBackend | None = None,
        drop_stale_map_updates: bool = False,
        verbose: bool = True,
    ) -> None:
        self.settings = settings
        self.clock_id = clock_id
        self.imu_frame_id = imu_frame_id
        self.verbose = bool(verbose)
        self.align_initial_base_frame = bool(align_initial_base_frame)
        if not clock_id.strip() or not imu_frame_id.strip():
            raise ValueError("clock_id and imu_frame_id must be non-empty")

        required_lidars = (settings.lio.primary_lidar, *settings.lio.auxiliary_lidars)
        self.base_from_lidar: dict[str, np.ndarray] = {}
        for name in required_lidars:
            if name not in lidar_extrinsics:
                raise ValueError(f"missing calibrated lidar extrinsic for {name!r}")
            mat = np.array(lidar_extrinsics[name], dtype=np.float64, copy=True)
            if not is_se3(mat):
                raise ValueError(f"invalid SE(3) extrinsic for lidar {name!r}")
            self.base_from_lidar[name] = mat

        self.imu_from_lidar = (
            np.eye(4, dtype=np.float64)
            if imu_from_lidar is None
            else np.array(imu_from_lidar, dtype=np.float64, copy=True)
        )
        if not is_se3(self.imu_from_lidar):
            raise ValueError("invalid SE(3) imu_from_lidar extrinsic")

        primary_base = self.base_from_lidar[settings.lio.primary_lidar]
        self.primary_from_aux: dict[str, np.ndarray] = {
            aux: relative_se3(primary_base, self.base_from_lidar[aux])
            for aux in settings.lio.auxiliary_lidars
        }
        self.imu_from_base = self.imu_from_lidar @ invert_se3(primary_base)

        self.self_filter: Any = None
        if settings.body_filter.enabled:
            envelopes = [
                (env.link, list(env.center_m), list(env.half_extents_m))
                for env in settings.body_filter.envelopes
            ]
            self.self_filter = kernels.UrdfSelfFilterKinematics(
                str(settings.body_filter.urdf_file),
                str(settings.body_filter.package_path),
                float(settings.body_filter.link_padding_m),
                envelopes,
            )

        self.lio: LioBackend = (
            lio if lio is not None else create_fastlio_backend(settings.lio, self.imu_from_lidar)
        )
        self.online_map = online_map
        self.map_worker: MapIngestWorker | None = None
        if online_map is not None:
            self.map_worker = MapIngestWorker(
                online_map,
                drop_stale=bool(drop_stale_map_updates),
                on_keyframe=self._on_keyframe,
            )

        self.frame_count = 0
        self.skip_frame_count = 0
        self.body_removed_total = 0
        self.auxiliary_merged_frames = 0
        self.keyframe_count = 0
        self.match_failure_count = 0
        self.consecutive_match_failures = 0
        self.last_status = "initializing"
        self.timings = FrameTimings()

        self._started = False
        self._startup_monotonic = time.monotonic()
        self._joints_missing_since: float | None = None
        self._last_target_ns: int | None = None
        self._last_aux_begin_ns: dict[str, int] = {}
        self._init_acc_sum = np.zeros(3, dtype=np.float64)
        self._init_acc_count = 0
        self._map_aligned = False
        self._last_report_monotonic = -math.inf

    def _on_keyframe(self) -> None:
        self.keyframe_count += 1

    def start(self) -> None:
        if self._started:
            return
        self._startup_monotonic = time.monotonic()
        if self.online_map is not None:
            self.online_map.start_loop_worker()
        if self.map_worker is not None:
            self.map_worker.start()
        self._started = True

    def close(self, *, drain_loops: bool = False) -> None:
        first_error: BaseException | None = None
        if self.map_worker is not None:
            try:
                self.map_worker.stop()
            except BaseException as exc:
                first_error = exc
        if self.online_map is not None:
            try:
                self.online_map.stop_loop_worker(drain=drain_loops)
            except BaseException as exc:
                if first_error is None:
                    first_error = exc
        self._started = False
        if first_error is not None:
            raise first_error

    def _handle_missing_joints(self, reason: str, scan_begin_ns: int) -> StepResult:
        now = time.monotonic()
        self.skip_frame_count += 1
        self.last_status = "waiting_for_joints"
        if self._joints_missing_since is None:
            self._joints_missing_since = now
            if self.verbose:
                print(f"[mapping] 本体自过滤跳过点云 @ {scan_begin_ns}: {reason}", file=sys.stderr)
        elif now - self._joints_missing_since >= self.settings.body_filter.joint_timeout_s:
            raise RuntimeError(f"本体关节状态持续缺失或过期，停止建图并保存已有地图：{reason}")
        return StepResult("waiting_for_joints", False, False, 0, 0)

    def _imu_window_error(
        self,
        batch: ImuBatch | None,
        begin_ns: int,
        end_ns: int,
    ) -> tuple[np.ndarray, str | None]:
        lio = self.settings.lio
        if not lio.require_imu:
            if batch is None or len(batch) == 0:
                return np.empty((0, 7), dtype=np.float64), None
        if batch is None:
            return np.empty((0, 7), dtype=np.float64), "缺少 IMU 批次"
        if batch.clock_id != self.clock_id:
            raise ValueError("IMU and LiDAR clocks do not match")
        if batch.frame_id != self.imu_frame_id:
            raise ValueError(
                f"IMU frame {batch.frame_id!r} does not match calibrated {self.imu_frame_id!r}"
            )
        # Batches may overlap after skipped frames. Consume (last LIO end, end]
        # exactly once, before converting epoch nanoseconds to floating seconds.
        mask = (batch.timestamps_ns > begin_ns) & (batch.timestamps_ns <= end_ns)
        stamps_s = batch.timestamps_ns[mask] * 1e-9
        samples = np.column_stack(
            (stamps_s, batch.angular_velocity[mask], batch.linear_acceleration[mask])
        )
        if not lio.require_imu:
            return samples, None
        if len(samples) < lio.min_imu_samples:
            return samples, f"样本不足 ({len(samples)} < {lio.min_imu_samples})"
        tol = 1e-6
        if not np.isfinite(samples).all() or np.any(np.diff(stamps_s) <= 0.0):
            return samples, "IMU 样本非有限或时间戳非严格递增"
        head = float(stamps_s[0] - begin_ns * 1e-9)
        tail = float(end_ns * 1e-9 - stamps_s[-1])
        if max(head, tail) > lio.max_imu_boundary_gap_s + tol:
            return (
                samples,
                f"首尾缺失过长 (head={head:.4f}s, tail={tail:.4f}s, limit={lio.max_imu_boundary_gap_s:.4f}s)",
            )
        gap = float(np.max(np.diff(stamps_s))) if len(stamps_s) > 1 else 0.0
        if gap > lio.max_imu_gap_s + tol:
            return samples, f"内部断点过长 ({gap:.4f}s > {lio.max_imu_gap_s:.4f}s)"
        return samples, None

    def step(self, frame: SensorFrame, *, read_ms: float = 0.0) -> StepResult:
        if not self._started:
            self.start()
        if self.map_worker is not None:
            self.map_worker.check()

        step_started = time.monotonic()
        lio_cfg = self.settings.lio
        primary = frame.primary_scan
        if primary.clock_id != self.clock_id or primary.sensor_id != lio_cfg.primary_lidar:
            raise ValueError(
                f"primary scan mismatch: got ({primary.sensor_id}, {primary.clock_id}), "
                f"expected ({lio_cfg.primary_lidar}, {self.clock_id})"
            )

        # 1. Require fresh joint snapshot when URDF self-filter is enabled.
        joints: dict[str, float] = {}
        if self.self_filter is not None:
            if not frame.joint_positions:
                return self._handle_missing_joints("未收到有效关节角快照", primary.begin_ns)
            joints = dict(frame.joint_positions)

        # 2. Select valid auxiliary scans within +-max_auxiliary_skew_s and determine lossless union window.
        max_skew_ns = round(lio_cfg.max_auxiliary_skew_s * 1e9)
        accepted_aux: list[tuple[str, LidarScan]] = []
        for aux_name in lio_cfg.auxiliary_lidars:
            aux_scan = frame.auxiliary_scans.get(aux_name)
            if aux_scan is None:
                continue
            if aux_scan.clock_id != self.clock_id or aux_scan.sensor_id != aux_name:
                raise ValueError(
                    f"auxiliary scan {aux_name!r} has mismatched sensor_id or clock_id"
                )
            if (
                abs(aux_scan.begin_ns - primary.begin_ns) <= max_skew_ns
                and self._last_aux_begin_ns.get(aux_name) != aux_scan.begin_ns
            ):
                accepted_aux.append((aux_name, aux_scan))

        union_begin_ns = (
            min(primary.begin_ns, *(aux.begin_ns for _, aux in accepted_aux))
            if accepted_aux
            else primary.begin_ns
        )
        union_end_ns = (
            max(primary.end_ns, *(aux.end_ns for _, aux in accepted_aux))
            if accepted_aux
            else primary.end_ns
        )

        # 3. Prepare primary + auxiliary scans directly in primary_lidar coordinates (1 C++ pass each)
        # and apply exact URDF OBB self-filter in primary_lidar coordinates.
        base_from_primary = self.base_from_lidar[lio_cfg.primary_lidar]
        if self.self_filter is not None:
            missing = self.self_filter.missing_joints(joints)
            if missing:
                return self._handle_missing_joints(f"缺少可动关节 {missing[:4]}", primary.begin_ns)
            self._joints_missing_since = None

        primary_pts, dropped_total = prepare_single_scan(
            primary,
            blind_m=lio_cfg.blind_m,
            time_shift_ns=primary.begin_ns - union_begin_ns,
        )
        body_removed = 0
        if self.self_filter is not None and len(primary_pts) > 0:
            primary_pts, rm, _ = self.self_filter.filter_points(
                primary_pts, base_from_primary, joints
            )
            body_removed += int(rm)

        merged_chunks = [primary_pts] if len(primary_pts) > 0 else []
        raw_total = len(primary.xyz)
        aux_kept_total = 0

        for aux_name, aux_scan in accepted_aux:
            raw_total += len(aux_scan.xyz)
            aux_pts, aux_dropped = prepare_single_scan(
                aux_scan,
                blind_m=lio_cfg.blind_m,
                time_shift_ns=aux_scan.begin_ns - union_begin_ns,
                target_from_sensor=self.primary_from_aux[aux_name],
            )
            dropped_total += aux_dropped
            if self.self_filter is not None and len(aux_pts) > 0:
                aux_pts, rm, _ = self.self_filter.filter_points(aux_pts, base_from_primary, joints)
                body_removed += int(rm)
            if len(aux_pts) > 0:
                merged_chunks.append(aux_pts)
                aux_kept_total += len(aux_pts)
            self._last_aux_begin_ns[aux_name] = aux_scan.begin_ns

        dropped_total += body_removed
        if accepted_aux:
            self.auxiliary_merged_frames += 1
        self.body_removed_total += body_removed

        scan_duration_s = (union_end_ns - union_begin_ns) * 1e-9
        # 4. Enforce monotonic LiDAR progression and bounded inter-frame gap.
        if self._last_target_ns is not None:
            gap_s = (union_end_ns - self._last_target_ns) * 1e-9
            if gap_s <= 0:
                raise RuntimeError("LiDAR 时间戳倒退；停止建图并保留当前地图")
            if lio_cfg.max_lidar_frame_gap_s > 0.0 and gap_s > lio_cfg.max_lidar_frame_gap_s:
                raise RuntimeError(
                    f"相邻处理帧时间跨度 {gap_s:.3f}s 超过上限 "
                    f"{lio_cfg.max_lidar_frame_gap_s:.3f}s，停止建图并保存当前地图"
                )
            window_start_ns = self._last_target_ns
        else:
            startup_s = max(scan_duration_s, lio_cfg.max_scan_duration_s, 0.1) + 0.02
            window_start_ns = union_end_ns - round(startup_s * 1e9)

        if not merged_chunks:
            self.skip_frame_count += 1
            return StepResult(self.last_status, False, False, body_removed, 0)

        merged_points = (
            merged_chunks[0] if len(merged_chunks) == 1 else np.concatenate(merged_chunks, axis=0)
        )
        target_stamp_s = union_end_ns * 1e-9
        backend_scan = BackendScan(
            points_array=merged_points,
            frame_stamp=target_stamp_s,
            scan_duration_s=scan_duration_s,
            raw_points=raw_total,
            dropped_points=dropped_total,
        )

        prepare_ms = (time.monotonic() - step_started) * 1000.0
        imu_t0 = time.monotonic()
        imu_array, imu_error = self._imu_window_error(
            frame.imu_batch, window_start_ns, union_end_ns
        )
        imu_ms = (time.monotonic() - imu_t0) * 1000.0
        if imu_error is not None:
            self.skip_frame_count += 1
            self.last_status = "waiting_for_imu"
            if (
                self._last_target_ns is not None
                or time.monotonic() - self._startup_monotonic >= lio_cfg.imu_startup_timeout_s
            ):
                raise RuntimeError(f"IMU 时间覆盖不完整，停止建图并保存已有地图：{imu_error}")
            return StepResult("waiting_for_imu", False, False, body_removed, aux_kept_total)

        # 5. Run FAST-LIO2 odometry & deskewing.
        lio_t0 = time.monotonic()
        odom: LioResult = self.lio.process(backend_scan, imu_array)
        lio_ms = (time.monotonic() - lio_t0) * 1000.0
        self.last_status = odom["status"]

        if odom["status"] == "initializing" and len(imu_array) > 0:
            valid = imu_array[np.isfinite(imu_array[:, 1:7]).all(axis=1)]
            valid = valid[np.linalg.norm(valid[:, 4:7], axis=1) >= 1e-6]
            self._init_acc_sum += valid[:, 4:7].sum(axis=0)
            self._init_acc_count += len(valid)

        self._last_target_ns = union_end_ns
        self.frame_count += 1
        handle_ms = (time.monotonic() - step_started) * 1000.0

        valid_update = False
        if odom["status"] != "initializing":
            valid_update = (
                odom["status"] == "scan_to_map" and odom.get("lidar_update_valid") is True
            )
            if not valid_update:
                self.match_failure_count += 1
                self.consecutive_match_failures += 1
                self._record_and_report(
                    odom,
                    backend_scan,
                    read_ms=read_ms,
                    prepare_ms=prepare_ms,
                    imu_ms=imu_ms,
                    lio_ms=lio_ms,
                    handle_ms=handle_ms,
                    imu_count=len(imu_array),
                    body_removed=body_removed,
                    aux_points=aux_kept_total,
                )
                if self.consecutive_match_failures >= lio_cfg.max_match_failures:
                    raise RuntimeError(
                        f"激光匹配连续失败 {self.consecutive_match_failures} 帧，停止建图并保存已有地图"
                    )
                return StepResult(odom["status"], True, False, body_removed, aux_kept_total, odom)
            self.consecutive_match_failures = 0

        # 6. Freeze gravity-aligned initial base_link map frame once LIO finishes initialization,
        # then submit valid scan_to_map updates to OnlineMap.
        if self.online_map is not None and valid_update:
            if not self._map_aligned:
                if self.align_initial_base_frame:
                    if self._init_acc_count == 0:
                        raise RuntimeError(
                            "missing initialization accelerometer samples for gravity alignment"
                        )
                    mean_acc = self._init_acc_sum / self._init_acc_count
                    alignment = gravity_aligned_frame(
                        mean_acc, self.imu_from_base[:3, 0], self.imu_from_base[:3, 3]
                    )
                    self._map_aligned = self.online_map.set_map_alignment(
                        alignment, tracking_from_footprint=self.imu_from_base
                    )
                    if self._map_aligned and self.verbose:
                        print(
                            "[mapping] 地图重力对齐完成：原点=初始 base_link，+X=初始水平前向，+Z=重力向上"
                        )
                else:
                    self._map_aligned = self.online_map.set_map_alignment(
                        np.eye(4, dtype=np.float64),
                        tracking_from_footprint=self.imu_from_base,
                    )
            if self._map_aligned and self.map_worker is not None:
                self.map_worker.submit(odom)

        self._record_and_report(
            odom,
            backend_scan,
            read_ms=read_ms,
            prepare_ms=prepare_ms,
            imu_ms=imu_ms,
            lio_ms=lio_ms,
            handle_ms=handle_ms,
            imu_count=len(imu_array),
            body_removed=body_removed,
            aux_points=aux_kept_total,
        )
        return StepResult(odom["status"], True, valid_update, body_removed, aux_kept_total, odom)

    def _record_and_report(
        self,
        odom: LioResult,
        scan: BackendScan,
        *,
        read_ms: float,
        prepare_ms: float,
        imu_ms: float,
        lio_ms: float,
        handle_ms: float,
        imu_count: int,
        body_removed: int,
        aux_points: int,
    ) -> None:
        worker_ms = (
            self.map_worker.last_ms
            if self.map_worker is not None
            else {"map_ms": 0.0, "grid_ms": 0.0, "voxel_ms": 0.0}
        )
        total_ms = read_ms + handle_ms
        sample = {
            "read_ms": float(read_ms),
            "prepare_ms": float(prepare_ms),
            "imu_ms": float(imu_ms),
            "lio_ms": float(lio_ms),
            "map_ms": float(worker_ms["map_ms"]),
            "grid_ms": float(worker_ms["grid_ms"]),
            "voxel_ms": float(worker_ms["voxel_ms"]),
            "total_ms": float(total_ms),
        }
        self.timings.add(sample)
        if not self.verbose:
            return
        now = time.monotonic()
        interval = self.settings.lio.print_interval_s
        if interval > 0.0 and now - self._last_report_monotonic < interval:
            return
        prefix = "[warmup] " if self.frame_count <= self.settings.lio.warmup_frames else ""
        online_bits = ""
        if self.online_map is not None:
            st = self.online_map.stats()
            online_bits = (
                f", kf={st.keyframes}, voxels={st.voxels}, occ={st.occupied_cells}, "
                f"ingest_ms={worker_ms['map_ms']:.1f}, loops={st.loops}"
            )
            if self.map_worker is not None:
                online_bits += f", map_dropped={self.map_worker.dropped}"
            if self.online_map.loop_error:
                online_bits += f", loop_error={self.online_map.loop_error}"
        print(
            f"{prefix}frame={self.frame_count - 1}, ts={odom['stamp']:.9f}, "
            f"handle_ms={handle_ms:.1f}, imu={imu_count}, "
            f"lio_ms={lio_ms:.1f}, grid_ms={worker_ms['grid_ms']:.1f}, "
            f"voxel_ms={worker_ms['voxel_ms']:.1f}, total_ms={total_ms:.1f}, "
            f"scan_dt={scan.scan_duration_s:.3f}, dropped={scan.dropped_points}, "
            f"body_rm={body_removed}, aux_n={aux_points}, matched={odom.get('matched_points', 0)}, "
            f"map={odom.get('map_points', 0)}, "
            f"res={float(odom.get('mean_abs_residual', 0.0)):.6f}, "
            f"status={odom['status']}{online_bits}"
        )
        self._last_report_monotonic = now
