# 算法开发与构建

`robot_mapping` 是独立的算法包，依赖和构建入口由 `pyproject.toml` 声明。
安装、开发、构建和算法测试均不要求 `robot_mapping_gdk`、`robot_hal` 或设备 SDK。

## 独立安装

安装步骤见 [README](../README.md#安装)。虚拟环境由开发者或调用方选择，不绑定任何应用目录。

默认 LIO 使用 [FAST-LIO2](../../fastlio2/README.md)，也可通过 `LioBackend` 注入其他实现。
回环需要带收敛状态、GIL 补丁的 FastVGICP 和支持 NumPy 2 的 `gtsam==4.2.2+numpy2.1`，无需降级 NumPy。
这些都是算法后端，不需要通过 GDK 应用安装。

### 构建回环后端 wheel

只有升级 GTSAM、FastVGICP 或 pybind11 时才需要重新编译，已有 wheel 可直接安装：

```bash
PYTHON=/path/to/venv/bin/python bash scripts/build_loop_backends.sh [all|gtsam|fast-gicp]
```

- 源码和中间文件放在 `${XDG_CACHE_HOME:-~/.cache}/robot_mapping/loop-backends`（`WORK_DIR` 可覆盖），
  可随时删除；wheel 输出到 `dist/`（`OUTPUT` 可覆盖）。
- GTSAM 4.2.2 由 `patch_gtsam.py` 改用解释器中的 pybind11 2.12+，版本标为 `4.2.2+numpy2.1`；
  FastVGICP 固定修订，由 `patch_fast_gicp.py` 增加收敛状态和 GIL 释放。
- `package_loop_backends.py` 把依赖的动态库打进 wheel，RPATH 改为 `$ORIGIN`，安装后不依赖构建目录。
- 构建结束时从临时目录安装新 wheel，执行 `robot_mapping doctor --loop`；不改动所选解释器的环境。
- 检测到 `ninja` 和 `ccache` 时自动启用（设置 `ROBOT_MAPPING_NO_CCACHE=1` 可关闭缓存）。
  GTSAM 绑定单个编译进程峰值约 6GB 内存，脚本默认按可用内存自动封顶并行数（可用 `GTSAM_JOBS=N` / `JOBS=N` 覆盖），避免高核数机器发生换页抖动；构建验证阶段优先使用 `uv` 加速安装。

```bash
# 仅检查已选用的后端，不连接硬件
python -m robot_mapping doctor --native
python -m robot_mapping doctor --loop
```

## 源码开发

在独立开发环境中安装可编辑源码和开发工具：

```bash
python -m pip install -e '.[dev]'
PYTHON=python bash scripts/run_tests.sh
```

`run_tests.sh` 从本仓库读取源码，使用 `PYTHON` 指定的解释器，不安装依赖。
需要 YAML 时改用 `python -m pip install -e '.[dev,runtime]'`。
没有可选后端时，相应原生测试会跳过；验证相关改动时应安装对应后端。
格式及类型约定见 [代码规范](code-style.md)，按改动影响范围选择必要检查。
修改公共接口时，再检查实际调用方；GDK 应用的集成验证属于应用侧工作。

## 构建 wheel

构建、离线安装和改 C++ 后的重编命令见 [README](../README.md#安装)。没有射线扩展时仍可使用
Python/NumPy 参考实现，原生专用测试会跳过。本包 wheel 不包含 FAST-LIO2、FastVGICP 或 GTSAM，使用方按需安装。

## 应用集成

任意 Python 应用都可以安装本包并实现采集端口。依赖方向为
`应用 → robot_mapping → 所选算法后端`，算法包不反向依赖应用。

`robot_mapping_gdk` 是面向 G2 的源码应用，负责采集、会话和设备部署，
优先使用仓内 `.venv/bin/python`（其次工作区 `.venv/bin/python`，支持 `MAPPING_PYTHON`），离线 wheelhouse 和安装脚本用于补齐运行环境依赖，详见
[应用运行环境](../../robot_mapping_gdk/docs/runtime.md)。算法包仍可安装到任意调用方环境。
应用使用安装的 wheel 时，算法源码修改后需重新构建并更新应用内的依赖。

## 目录维护

| 路径 | 内容 |
|---|---|
| `src/`、`csrc/` | Python 算法和 C++ 扩展 |
| `tests/` | 功能测试及合成场景回归 |
| `scripts/` | 算法构建、检查及按需性能诊断工具 |
| `docs/` | 当前算法、参数和接口说明 |
| `build/`、`dist/`、`*.egg-info` | 构建时生成，使用后可清理 |

Python 参考实现、共享空间索引及投影模块都有实际用途，不能仅凭内部引用次数删除。
实验报告、备份和历史流水账不作为项目交付物保存。
