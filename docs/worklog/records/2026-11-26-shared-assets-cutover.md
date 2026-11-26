# 2026-11-26 共享模型路径解析

| 项 | 值 |
|---|---|
| 作者 | Codex |
| 机器 | `g2-dc` |
| 分支 @ 提交 | `feat/shared-navigation-assets` @ `727cf38`，含工作区改动 |
| 环境 | Linux aarch64，工作区 Python 3.10 |
| 结果 | 建图两仓合计 475 项通过，0 失败、0 跳过。未运行真机。 |
| 类型 | 配置解析与离线回归 |

建图配置的 `body_filter.robot_model` 指向共享模型文件。URDF 与 package 根目录以模型文件所在目录为基准。建图输出先展开工作区变量再解析绝对或相对路径。 [应用配对记录](../../../../robot_mapping_gdk/docs/worklog/records/2026-11-26-shared-assets-cutover.md)
