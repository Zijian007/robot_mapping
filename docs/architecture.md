# 建图架构与两仓边界

建图系统拆为纯通用算法库 `robot_mapping` 与 G2 源码应用 `robot_mapping_gdk`，整体呈**单向四步线性管道**：

1. **配置与共享资产解析**（`robot_mapping_gdk/config.py`）：单遍加载 G2 YAML、`extrinsics.yaml`、`model.yaml`（含夹爪 `self_filter_envelopes`）与 `chassis.yaml`（起点 `footprint_m`），算法子树交由 `robot_mapping/config.py` 强校验。
2. **原子帧采集 / 回放**（`GdkSource.next_frame()` / `ReplaySource.next_frame()`）：一次性产出 `SensorFrame`（主扫描、后台环形缓冲配对的辅助扫描、并集窗口 IMU 批次、HAL 直接读取的全机关节角）；旁路录包仅调用 `FrameRecorder.record(frame)`。
3. **步进式算法引擎**（`Mapper.step(frame)`）：IMU 覆盖校验 → C++ `UrdfSelfFilterKinematics` 关节角 FK 紧凑 OBB 自过滤 → 主/辅扫描并集时间窗无损合并 → FAST-LIO2 里程计与静止重力对齐 → `OnlineMap` 增量投影与后台回环。
4. **5 文件地图包原子落盘与发布**（`map_package.py`）：起点 `initial_footprint` 掩膜 → 写出 `map.json`、`map.pcd`、`map_frame.json`、`config.json`、`manifest.json`。

## 线程模型

主线程直接同步执行 `source.next_frame()` 与 `mapper.step(frame)`（无外层套娃守护线程与轮询循环）：
- `MapIngestWorker`：将 2D/3D 射线投影移出 LIO 线程；实时采集（`drop_stale=True`）只保留最新待处理帧保证 LIO 永不阻塞，离线回放（`drop_stale=False`）逐帧无损投递以保证结果完全确定性复现。
- `AsyncLoopWorker`：有界队列按空间步长保留路口关键帧，在锁外完成空间抽稀 `FastVGICP` 配准、GTSAM iSAM2 优化与全观测重放，追平新到达观测后在极短临界区内原子切换地图。
