# 算法开发与构建

`robot_mapping` 是独立的算法包，依赖和构建入口由 `pyproject.toml` 声明。
安装、开发、构建和算法测试均不要求 `robot_mapping_gdk`、`robot_hal` 或设备 SDK。

## 独立安装

安装步骤见 [README](../README.md#安装)。虚拟环境由开发者或调用方选择，不绑定任何应用目录。

默认 LIO 使用 [FAST-LIO2](../../fastlio2/README.md)，也可通过 `LioBackend` 注入其他实现。
回环需要带收敛状态、GIL 补丁的 FastVGICP 和支持 NumPy 2 的 `gtsam==4.2.2+numpy2.1`，无需降级 NumPy。
这些都是算法后端，不需要通过 GDK 应用安装。

### 构建回环后端 wheel

目标机缺少兼容 wheel，或后端依赖变化时，从仓库根目录构建。已有匹配目标 Python、系统和架构的 wheel 可直接安装。

```bash
AGI_PYTHON=/path/to/venv/bin/python bash scripts/build_loop_backends.sh all
```

- 也可以用 `gtsam` 或 `fast-gicp` 单独构建一个后端。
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

在 G2 工作区，统一安装器读取本仓的 `dist/`。独立项目在已激活的目标环境中运行：

```bash
python -m pip install --find-links dist -e '.[loop]' pygicp==0.0.1+mapping.2
python -I -m robot_mapping doctor --loop
```

## 源码开发

可编辑安装、重编和测试见 [README](../README.md#安装)。
修改公共接口时，核对调用方并按[代码规范](code-style.md)验证。

## 应用集成

任意 Python 应用都可以安装本包并实现采集端口。依赖方向为
`应用 → robot_mapping → 所选算法后端`，算法包不反向依赖应用。

`robot_mapping_gdk` 是面向 G2 的源码应用，负责采集、会话和设备部署，
使用工作区开发环境（`AGI_PYTHON`），本包在其中可编辑安装，源码修改即生效，详见
[应用运行环境](../../robot_mapping_gdk/docs/runtime.md)。算法包仍可安装到任意调用方环境。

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
