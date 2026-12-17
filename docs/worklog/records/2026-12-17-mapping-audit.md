# 建图清除、回环和录包发布离线复验

2026-12-17 · Codex · 修复与离线回归 · `mac-zijian` 开发，`agi-dc` 验收。配对工作树为 `robot_mapping main@cc41394` 和 `robot_mapping_gdk main@7fd288a`。保留此前平面拟合模式与跳帧 IMU 历史修复。

- 算法包仅对连续射线在格内穿越长度超过 1e-9 m 的格子做清除更新，保留平面安全范围内格对去重。固定世界 Z 高度带要求严格递增。重建位姿图时恢复历史回环，原地旋转按角步长缩放噪声。确定性模式按查询进度推进图，后续帧沿里程计接续。关闭回环仅留计数及门控锚点，启用时历史点和射线用 float32。
- 适配包在预热清理后启动 Mapper，按接收单调时钟拒绝旧扫描，保留 IMU 历史。正常收尾排空回环，异常取消。录包停机信号独立于队列，未打开目录不写清单。发布在暂存副本上校验标定、原点和高度带，复用算法包 SE(3) 判断。
- `agi-dc` 的 Python 3.10、NumPy 2.2.6。隔离目录 `$HOME/linux-build/mapping-audit` 内 C++17 `-O3 -DNDEBUG` 构建，API 11。仅在该目录的 `pyext/sitecustomize.py` 指定原生扩展查找根，避免旧安装抢先加载。核对 `_ray_native` 来自本次 pyext，`_fastlio2` 实路径来自 `fastlio2-audit/pyext`。
- 全量 pytest 分仓执行，算法包 47 通过、0 失败、1 跳过，适配包 43 通过、0 失败、0 跳过。包边界、改动文件 Ruff 和两仓 diff 检查通过。3,000 条三维及其中 1,369 条平面射线与独立逐格求交对照一致。已有导航 C++ 库的 `load_map_package` 和 `load_mapping_grid` 均读通三份测试发布包。
- 环境未安装 GTSAM 与 pygicp。原 GTSAM 用例显式跳过。历史因子恢复、排空、超时取消、回放产物哈希与失败上报通过注入测试后端验证。真实 iSAM2、FastVGICP、GDK 和真机未运行。

在 agi-dc 的上述隔离目录复验已构建产物

```bash
export AGI_WS=/home/agi AGI_PYTHON=/home/agi/.venv/bin/python PYTHONDONTWRITEBYTECODE=1
B="$HOME/linux-build/mapping-audit"
cd "$B"
export PYTHONPATH="$B/pyext" TMPDIR="$B/tmp" RUFF_CACHE_DIR="$B/ruff-cache"
"$AGI_PYTHON" -c 'from pathlib import Path as P
from robot_mapping import _ray_native as r
from fastlio2 import _fastlio2 as f
assert r.API_VERSION == 11 and P(r.__file__).resolve().parent == P.cwd()/"pyext/robot_mapping"
assert P(f.__file__).resolve().is_relative_to(P.cwd().parent/"fastlio2-audit/pyext")'
for repo in robot_mapping robot_mapping_gdk; do
  "$AGI_PYTHON" -m pytest -p no:cacheprovider -o pythonpath= -q -rs "$AGI_WS/$repo/tests" || break
done
```
