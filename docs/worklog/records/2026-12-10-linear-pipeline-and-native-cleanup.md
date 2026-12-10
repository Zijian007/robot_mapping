# 2026-12-10 建图算法包极简线性化与 C++17 第一性原理收口

- **作者**：Antigravity
- **机器**：`g2-dc`
- **分支@提交**：`refactor/mapping-cleanup`（配对 `robot_mapping_gdk`、`robot_navigation`、`robot_navigation_service` 同名分支）
- **环境**：`/home/agi/.venv/bin/python`（Python 3.10.12、NumPy 2.2.6）
- **类型**：架构重构 / 算法收口 / 测试加速

## 改动摘要

1. **彻底解耦通用算法与 G2 机型/应用层**：
   - 多雷达拓扑泛化为 `lio.primary_lidar` + `lio.auxiliary_lidars: tuple[str, ...]`，在 `±max_auxiliary_skew_s` 内按扫描并集时间窗 `[union_begin_ns, union_end_ns]` 无损合并点云并校验完整 IMU 覆盖。
   - 删除 `resources/generic.json`、`resources/user.json` 及 `config.py` 中反向耦合的 `session`、`robot`、`source`、`model.yaml`、`extrinsics.yaml`、`"${AGI_WS}/"` 解析；所有算法默认值唯一收敛至 `settings.py` frozen dataclass，全量数值键补齐 `_m` / `_s` / `_rad` 单位后缀并启用加载即强校验。
   - 拍平四层套娃子目录（`backends/`、`filters/`、`runtime/`、`core/`），消除跨线程 `reset`/`_saved`/`_discarded`/`_generation` 冗余状态机，收敛为单向步进引擎 `Mapper.step(frame: SensorFrame)`。
2. **C++17 `_ray_native`（API v11）强制必装与第一性原理内核升级**：
   - 移除 `ROBOT_MAPPING_OPTIONAL_NATIVE` 静默回退、`-ffp-contract=off` 及 ~1500 行 Python/NumPy 双轨镜像代码，补齐 `MANIFEST.in`。
   - **本体自过滤对齐导航**：`csrc/urdf_self_filter.hpp` 实现零外部依赖 `UrdfSelfFilterKinematics`（关节角 FK + 紧凑有向包围盒 OBB + `self_filter_envelopes` 夹爪包络 + `base_link` 零外扩，`link_padding_m = 0.04`）。
   - **单遍融合 Polar 2D 栅格**：移除 `height_complete` / `projected` 冗余模式，在 GIL-free C++ `polar_grid_update` 中单遍完成角度分组、分层高度命中/穿透与 Polar 扇区最近障碍截断，并收敛至本帧 `dirty` 列局部更新（$O(\text{rays})$，消除全图扫描）。
   - **精确 3D DDA 体素残影清理**：`VoxelStore::ingest_rays` 改用旋转各向同性的 3D Amanatides-Woo DDA 体素遍历 + 穿过弦长阈值（$\ge 0.5 \cdot \text{resolution\_m}$），保留 26 邻域回波保护与表面点均值导出。
3. **回环与测试瘦身**：
   - `AsyncLoopWorker` 改为按空间步长抽稀待检队列与候选关键帧（不再忙时清空队列漏掉狭窄回环路口），`PoseGraphBackend` 按相邻关键帧间距自适应缩放里程计噪声。
   - 23 个碎片测试文件合并精简为 7 个零 `sleep` 行为契约测试文件，耗时从 `9.9 s` 降至 **`0.79 s`**。

## 验证结果（`g2-dc`）

- `robot_mapping` 单测：通过 `31` / 失败 `0` / 跳过 `0`（`0.79 s`）。
- `check_quality.py`（Ruff `0.17.3` + `clang-format-14`）：通过。
- 真机：未运行（待用户停掉在线导航进程后按需实测）。
