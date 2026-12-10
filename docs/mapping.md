# 栅格与点云清理

## 2D 射线清空（分层高度障碍 + Polar 扇区最近障碍判空）

在线地图使用 C++17 单遍融合内核 `polar_grid_update`（[`csrc/polar_grid.hpp`](../csrc/polar_grid.hpp)）从去畸变真实三维射线更新 2D 占用栅格：

1. **高度分层障碍证据**：
   - 切片高度范围 `[grid.min_height_m, grid.max_height_m]`（相对重力对齐的初始 `base_link` 地图 Z 轴），按 `grid.height_resolution_m` 分层保存 `int8` 分值 `[score_min, score_max]`。
   - 射程 `grid.max_ray_range_m` 内的实测回波为所在高度层加 `score_hit`（同帧命中优先于穿过）；按每颗传感器紧凑起点簇 × `1°` 方位角 × `2°` 俯仰角抽取最近回波（上限 `grid.max_rays`），在回波前留出 `grid.free_end_margin_m` 余量后对途经高度层扣减 `score_miss`。
   - 任一高度层达到 `score_occupied` 即输出占用（`100`）；高处穿透不会抹除低处矮障碍。
2. **Polar 扇区最近障碍二维判空**：
   - 将每颗传感器带内回波按水平方位划分为 `grid.polar_bins` 个扇区（默认 `180`，每扇区 `2°`），求出每扇区的最近平面距离 $d_{\min}$。
   - 平面距离超过 $d_{\min} + \text{polar\_closest\_margin\_m}$ 的射线在 $d_{\min}$ 处截断，再沿二维平面光栅化至 `grid.planar_max_range_m`（遇到当帧命中或历史任一高度层 `score > 0` 立即阻断，终点格永不清空）。
   - 无任何高度层为正分值，且平面累计有效观测达到 `grid.planar_min_observations`（或全部高度层均为负分值）的列输出空闲（`0`），其余保持未知（`-1`）。
   - 内核仅重算本帧实际触达的 `dirty` 列与机器人脚下 `online.free_radius_m` 临时圆盘，单帧复杂度恒为 $O(\text{rays})$。
3. **静止定时观测**：`grid.update_interval_s > 0` 时，静止或慢速期间每隔指定传感器秒数补充一次栅格与体素清理观测（绑定最近几何关键帧相对位姿，不新增回环节点）。

## 3D 点云残影清理（精确 3D Amanatides-Woo DDA）

`online.voxel_clearing: true` 时，`VoxelStore::ingest_rays`（[`csrc/ray_native.cpp`](../csrc/ray_native.cpp)）对持久体素图执行几何穿透清理：

- 当帧全部实测回波保护自身所在体素及 **26 邻域**（重置累计穿透计数）。
- 按传感器起点簇 × `1°` 方位角 × `1°` 俯仰角选出最多 `online.voxel_max_rays` 条最近射线，在 `[resolution_m, min(length - 2 * resolution_m, max_ray_range_m)]` 区间内用精确 **3D Amanatides-Woo DDA** 遍历体素网格。
- 射线穿过某已占用体素的真实三维弦长 $\ge 0.5 \cdot \text{voxel\_resolution\_m}$ 时计一次穿透证据（旋转各向同性，排除擦角射线）；累计达到 `online.voxel_clear_observations` 次且不在当帧保护邻域内时删除该体素及其累计表面点。

## 实测表面点均值导出

`map.pcd` 导出每个保留体素内实测点的算术均值（`surface_points_array()`），而非体素网格中心（`points_array()`），消除体素中心量化给后续 3D 定位配准带来的亚体素系统偏差。
