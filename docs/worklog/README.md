# robot_mapping 工作进度

## 当前状态

2026-12-10 · Antigravity · `g2-dc` · `refactor/mapping-cleanup`。算法包彻底去机型耦合（`primary_lidar` + `auxiliary_lidars` 并集时间窗无损合并、全量 `_m`/`_s`/`_rad` 配置 SSOT）、拍平为 `Mapper.step(SensorFrame)` 线性管道；C++17 `_ray_native`（API v11）必装收口：对齐导航关节角 FK 紧凑 OBB 自过滤（含夹爪包络）、单遍局部脏列更新 Polar 2D 栅格（$O(\text{rays})$）与精确 3D Amanatides-Woo DDA 弦长体素清理；全仓测试压至 `0.79 s`（31 项全过）。 [记录](records/2026-12-10-linear-pipeline-and-native-cleanup.md)

2026-11-26 · Codex · `g2-dc` · `feat/shared-navigation-assets`。建图配置对接共享模型资产目录。 [切换记录](records/2026-11-26-shared-assets-cutover.md)
