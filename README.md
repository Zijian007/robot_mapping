# robot_mapping

纯通用雷达惯性建图算法包（零机型硬编码、运行期零设备 SDK/HAL 依赖）：C++17 `_ray_native` 在编译期复用 `robot_hal` 的零 GDK 纯头文件 URDF 几何核心（运行期无 HAL/GDK 导入或动态库链接），提供 URDF 关节角正运动学紧凑有向盒（OBB）自过滤、单遍局部脏列更新 Polar 2D 射线占用栅格与精确 3D Amanatides-Woo DDA 弦长体素残影清理；C++ FAST-LIO2 负责激光惯性里程计与运动去畸变；可选 FastVGICP / GTSAM 负责后台空间抽稀回环与间距自适应位姿图优化。

开发规范见 [代码规范](docs/code-style.md)，架构分工见 [架构说明](docs/architecture.md)，栅格与体素证据规则见 [栅格与点云清理](docs/mapping.md)。

## 依赖与职责边界

| 层级 | 职责 | 是否需要设备 SDK |
|---|---|---|
| `robot_mapping` | `SensorFrame` 输入契约、带单位后缀的算法配置 SSOT（`settings.py`）、`Mapper` 单步流水线、`OnlineMap`、2D Polar 栅格与 3D 体素存储 | 否 |
| `_ray_native`（内置 C++17） | `UrdfSelfFilterKinematics`、`prepare_scan_points`、`polar_grid_update`、`VoxelStore`（必装编译，计算期释放 GIL） | 否 |
| FAST-LIO2 / FastVGICP / GTSAM | 可选 C++ 算法后端（启用对应能力时按需加载） | 否 |
| [`robot_mapping_gdk`](../robot_mapping_gdk/README.md) | G2 应用层：共享资产解析、HAL 采集、v2 录包/回放、HTTP 预览与 5 文件地图包发布 | 仅真机采集时需要 |

依赖方向严格单向：**调用方应用 → `robot_mapping` → 所选算法后端**。

## 安装与构建

### G2 工作区

通过[统一安装入口](../g2_wzj_docs/ops/setup/environment.md#3-安装与更新)将本包与 `fastlio2` 可编辑安装进 `AGI_PYTHON`（自动安装 `dist/` 下的回环后端 wheel）：

```bash
"$AGI_PYTHON" setup.py build_ext --inplace
"$AGI_PYTHON" -B "$PWD/scripts/smoke_native.py"
bash ../robot_mapping_gdk/scripts/run.sh doctor
AGI_PYTHON="$AGI_PYTHON" bash scripts/run_tests.sh
```

原生 C++17 扩展 `_ray_native`（`API_VERSION == 11`）为必装组件，编译失败立即报错，不静默回退慢速实现。

## Python 接口（单向步进流水线）

```python
import numpy as np
from robot_mapping import Mapper, MappingSettings, OnlineMap, SensorFrame

settings = MappingSettings()
online_map = OnlineMap(settings.grid, settings.online)
mapper = Mapper(
    settings,
    lidar_extrinsics={"front": np.eye(4)},
    imu_from_lidar=np.eye(4),
    imu_frame_id="imu_front",
    clock_id="sensor",
    online_map=online_map,
)
# mapper.step(frame) -> StepResult
# snapshot = online_map.export_snapshot()
```

- **多雷达拓扑泛化**：`lio.primary_lidar` + `lio.auxiliary_lidars: tuple[str, ...]`，在 `±max_auxiliary_skew_s` 内按所有扫描的并集时间窗 `[union_begin_ns, union_end_ns]` 无损合并点云并校验完整 IMU 覆盖。
- **配置 SSOT 与全量单位后缀**：所有算法默认值唯一声明在 [`settings.py`](src/robot_mapping/settings.py)，时间/距离/角度字段一律带 `_s` / `_m` / `_rad` 后缀，加载期自动强校验（拒绝未知键、重复键与隐式类型截断）。

## 建图质量保护

| 参数（`lio.*`） | 默认值 | 行为 |
|---|---|---|
| `max_match_failures` | `5` | 连续激光匹配无效达到阈值时中止会话并保存已有地图 |
| `max_imu_boundary_gap_s` | `0.02` | 并集积分窗口首尾允许的最大 IMU 缺口（秒） |
| `max_imu_gap_s` | `0.05` | 窗口内相邻 IMU 样本允许的最大间隔（秒） |
| `max_lidar_frame_gap_s` | `1.0` | 相邻处理帧允许的最大时间跨度（秒） |
| `imu_startup_timeout_s` | `1.0` | 启动后等待首组完整 IMU 的超时上限（秒） |

## 扁平源码树

| 路径 | 职责 |
|---|---|
| `csrc/ray_native.cpp`、`polar_grid.hpp`、`urdf_self_filter.hpp` | GIL-free C++17 体素、Polar 栅格与 URDF OBB 自过滤内核 |
| `src/robot_mapping/types.py` | `LidarScan`、`ImuBatch`、`SensorFrame`、`SensorSource`、`LioBackend` |
| `src/robot_mapping/settings.py`、`config.py` | 带单位后缀的冻结配置模型与 YAML 强校验 |
| `src/robot_mapping/mapper.py` | `Mapper.step(frame)` 单步建图流水线 |
| `src/robot_mapping/online_map.py` | `OnlineMap` 与 `MapIngestWorker` 异步投影 |
| `src/robot_mapping/grid.py`、`pose_math.py` | 2D Polar 栅格与 SE(3) 几何工具 |
| `src/robot_mapping/loop_closure.py`、`pose_graph.py`、`fastlio.py`、`capabilities.py` | 回环检测、GTSAM 位姿图、FAST-LIO2 工厂与环境体检 |
| `tests/` | 秒级离线合成测试（零硬件依赖、零 `sleep`） |
