# robot_mapping 工作进度

[待办](todo.md) · [记录](records/)

## 当前状态

2026-12-17 · James Wang / Codex · `mac-zijian` / `agi-dc` · `csrc/urdf_self_filter.hpp` 瘦身为薄 pybind11 适配层，编译期直接复用 `robot_hal/geometry/urdf_self_filter.hpp`（运行期零 HAL 导入，`test_package_boundary.py` 维持通过），53/53 与真实 G2 6,144 点联合校验全过。[建图与导航联合复验](../../../robot_mapping_gdk/docs/worklog/records/2026-12-17-phase1-contracts.md)

2026-12-17 · Codex · `mac-zijian` 开发，`agi-dc` 离线验收 · `main@cc41394` 工作树。连续 3D/2D DDA、回环重建与排空、观测内存和 IMU 时间窗。47 通过，1 跳过。[配对记录](records/2026-12-17-mapping-audit.md)

2026-12-17 · Codex · `mac-zijian` 开发，`agi-dc` 离线验收 · `main@cc41394` 工作树。按实际消费的帧末截取 IMU，校准平面拟合枚举。34 项通过。[跨仓记录](../../../fastlio2/docs/worklog/records/2026-12-17-fastlio2-audit.md)

2026-12-10 · Antigravity · `g2-dc` · `main`（配对 `robot_mapping_gdk` `main`、`robot_navigation` `master`、`robot_navigation_service` `master`）。算法包彻底去机型耦合（`primary_lidar` + `auxiliary_lidars` 并集时间窗无损合并、全量 `_m`/`_s`/`_rad` 配置 SSOT）、拍平为 `Mapper.step(SensorFrame)` 线性管道；C++17 `_ray_native`（API v11）必装收口：对齐导航关节角 FK 紧凑 OBB 自过滤（含夹爪包络）、单遍局部脏列更新 Polar 2D 栅格（$O(\text{rays})$）与精确 3D Amanatides-Woo DDA 弦长体素清理；全仓测试压至 `< 1 s`（31 项全过）。 [记录](records/2026-12-10-linear-pipeline-and-native-cleanup.md)

## 记录说明

已完成的早期目录拆分与共享资产迁移过渡记录已于 2026-12-10 清理，可从 Git 历史查阅。
