# robot_mapping 工作进度

## 当前状态

2026-11-26 · Antigravity · `g2-dc` · `feat/shared-navigation-assets`。算法包瘦身（剥离 `maps_root`/`live_*`、移除 `box` 过滤与非射线旧投影、删僵尸配置）及编译加速（`setup.py` 接 `ccache` + 补 `polar_update.hpp`、`build_loop_backends.sh` 接 `Ninja`/`ccache`/内存限流）。 [记录](records/2026-11-26-slimming-and-build-accel.md)

2026-11-26 · Codex · `g2-dc` · `feat/shared-navigation-assets`。配置支持一层 YAML 基础配置并拒绝未知字段和非布尔值。GTSAM wheel 修正 NumPy 运行依赖声明。 [记录](records/2026-11-26-runtime-profile-and-replay.md)

2026-11-26 · Codex · `g2-dc` · `feat/shared-navigation-assets`。算法默认配置关闭预览 PNG 落盘，建图两仓 476 项通过。 [记录](records/2026-11-26-map-package-output.md)

2026-11-26 · Codex · `g2-dc` · `feat/shared-navigation-assets`。建图配置支持共享模型文件，按该文件解析 URDF 和 mesh 包根目录。建图两仓 475 项离线通过。 [切换记录](records/2026-11-26-shared-assets-cutover.md)
