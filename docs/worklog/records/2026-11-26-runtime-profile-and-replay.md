# 配置校验和 GTSAM 安装依赖

- 作者 Codex · 机器 `g2-dc` · `feat/shared-navigation-assets@727cf38` 的工作树
- 类型 实施与离线验证
- 环境 Ubuntu 22.04 aarch64，Python 3.10、NumPy 2.2.6

配置加载支持一层 `extends`，并检查重复 YAML 键、未知配置字段和布尔值类型。保留旧录包 `effective_settings` 块的读取。定制 GTSAM 原生库使用 NumPy 2 兼容绑定，wheel 打包补正 NumPy 依赖范围。

通过。建图两仓 482 项测试，G2 有效配置完全一致，清洁环境离线安装和 `doctor --native --loop`。未运行真机。 [应用配对记录](../../../../robot_mapping_gdk/docs/worklog/records/2026-11-26-runtime-profile-and-replay.md)
