# 算法开发与构建

`robot_mapping` 是独立算法库，依赖和构建由 `pyproject.toml` 与 `setup.py` 声明，不依赖 `robot_mapping_gdk`、`robot_hal` 或设备 SDK。

## 构建回环后端 wheel

目标机缺少兼容 wheel 或后端升级时构建（已有匹配当前架构/Python 的 `dist/*.whl` 直接复用即可）：

```bash
"$AGI_PYTHON" setup.py build_ext --inplace
bash ../robot_mapping_gdk/scripts/run.sh doctor
```

- GTSAM 4.2.2 由 `patch_gtsam.py` 适配 pybind11 2.12+ 与 NumPy 2（`4.2.2+numpy2.1`），按可用内存封顶并发数防止换页抖动。
- FastVGICP 由 `patch_fast_gicp.py` 增加收敛状态与 GIL 释放补丁（`0.0.1+mapping.2`）。
- 预编译 wheel 托管在 `Zijian007/robot_mapping` 的 GitHub Release（tag `loop-backends`），供 `setup-workspace.py` 按 Python/架构自动下载，不提交进 Git；升级后端版本或新增架构后重新编出 `dist/*.whl` 上传至该 Release 即可。
- `setup.py` 自动探测可写的持久 `ccache` 目录加速 C++17 `_ray_native` 编译。

## 目录结构

| 路径 | 内容 |
|---|---|
| `src/robot_mapping/`、`csrc/` | 扁平 Python 算法模块与 C++17 `_ray_native` 内核 |
| `tests/` | 秒级合成契约测试（`bash scripts/run_tests.sh`） |
| `scripts/` | 代码质量检查（`check_quality.py`）、wheel 自检（`verify_wheel.py`）与回环后端补丁打包 |
| `docs/` | 架构、栅格/体素规则与代码规范 |
