# 算法开发工具

从 `robot_mapping/` 执行，使用工作区或独立 Python 开发环境，无需 GDK 应用。

| 用途 | 入口 |
|---|---|
| Python/C++ 规范检查 | `check_quality.py` |
| 执行源码测试 | `run_tests.sh`（使用 `AGI_PYTHON` 指定解释器，默认 `python3`） |
| 验证可编辑安装的源码来源、原生 API 与体素去重（退出码 0 为通过） | `python -B "$PWD/scripts/smoke_native.py"` |
| 验证算法 wheel | `verify_wheel.py` |
| 构建回环后端 wheel（GTSAM、FastVGICP） | `package_loop_backends.py`、`patch_gtsam.py`、`patch_fast_gicp.py` |
