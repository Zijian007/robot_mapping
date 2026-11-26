# 2026-11-26 算法包瘦身与编译加速

- **作者**：Antigravity
- **机器**：`g2-dc`
- **分支@提交**：`feat/shared-navigation-assets`（工作树未提交，配对 `robot_mapping_gdk` 同分支）
- **环境**：`/home/agi/.venv/bin/python`（只读测试，未修改共享环境）
- **类型**：重构 / 构建优化

## 改动摘要

1. **剥离应用层与废弃配置**：
   - 从 `generic.json`、`settings.py`、`config.py` 移除 `lio.time_source`、`effective_settings`、`body_filter.mode`/`front`/`back`、`grid.ray_clearing`、`online.live_png`/`live_http_port`/`live_refresh_hz` 和 `MappingSettings.maps_root`。
   - 清理 `validate_settings` 中残留的旧 `--xxx` CLI 报错文案；`cli.py` `doctor` 移除 `matplotlib` 检查。
2. **淘汰旧过滤与非射线投影分支**：
   - `body_filter.py` 移除 `BodyBox`、`keep_outside_body_mask`、`filter_points_array`；`scan_preprocessing.py` 和 `frontend.py` 移除 `box` 过滤路径及 `merge_back_into_front` 的 `body_box` 死参数。
   - `OnlineMap` 与 `map_projection.py` 统一使用 `RayOccupancy2D` 射线清空（移除 `ray_clearing=False` 旧投影分支与 `ingest_points_direct`），默认参数对齐 `generic.json`；`fastlio.py` 始终要求并开启 `export_grid_rays`。
   - `benchmark_grid.py` / `benchmark_voxels.py` 移除 `--backend legacy` 对比路径。
3. **编译构建优化**：
   - `setup.py` 补齐缺失的 `csrc/polar_update.hpp` 依赖声明，并默认接入 `ccache`（含 `compiler_so_cxx` 与 `CCACHE_NOHASHDIR=1`，`ROBOT_MAPPING_NO_CCACHE=1` 可关）。
   - `scripts/build_loop_backends.sh` 自动启用 `Ninja`、`ccache`、按可用内存（6 GiB/进程）封顶 GTSAM 并行度、关闭 GTSAM 文档与弃用 API，验证阶段优先使用 `uv`。

## 验证结果（`g2-dc`）

- 离线单测：367 passed, 0 failed, 0 skipped。
- `ruff check src tests scripts setup.py` & `ruff format --check`：通过。
- `setup.py build_ext --inplace --force` 二次命中 `ccache` 验证通过。
- 真机：未运行。
