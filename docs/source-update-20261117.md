# 2026-11-17 源码同步

本次从正在维护的 Self-Distillation-AgentRL 工作目录同步完整可发布源码，保留 GitHub 的 `framework/`、`method/`、`experiments/` 布局和已有历史。源码、配置和测试保持本地文件内容；发布操作不修改原工作目录，也不启动训练。

## 包含范围

- ReSkill-GRPO 的 Skill 生成、环境反馈、改写、筛选、辅助 SFT 与 GRPO 联合优化。
- ALFWorld、WebShop、ScienceWorld、Search-QA 的适配和训练入口。
- 原参考项目的纯 GRPO，以及 SDAR、GRPO+OPSD 等已有 baseline 实现、训练、checkpoint 合并与评测入口。
- 4B/9B 本机实验脚本、初始 Skill 消融、固定 140 实例验证、checkpoint 完整性检查与实验衔接工具。
- 共享 veRL/agent_system 代码、Python 模型实现、环境定义、依赖规范、环境安装/数据下载脚本和现有回归测试。

基线使用方式与方法边界见 [纯 GRPO baseline](../baselines/grpo/README.md)。模型源代码目录 `framework/verl/models/` 和 WebShop 的 Python `models/` 已包含；它们与被排除的模型权重目录不同。

## 环境与数据入口

以下路径相对于 `framework/`：

| 内容 | 入口 |
|---|---|
| 通用训练环境 | `launchers/setup_env.sh`、`requirements.txt`、`constraints.txt`、`requirements-kernels.txt` |
| 本地 ReSkill 环境 | `launchers/setup_reskill_local.sh`、`launchers/reskill_local_env.sh` |
| benchmark 独立环境 | `launchers/benchmark_envs/`，包含依赖列表、安装和自检脚本 |
| 环境版本记录 | `launchers/benchmark_envs/locks/`、`docs/benchmark_environments.md` |
| 模型下载 | `launchers/prepare_model.sh` |
| ALFWorld | `launchers/prepare_alfworld.sh` |
| WebShop | `launchers/prepare_webshop.sh` |
| Search-QA | `launchers/prepare_search.sh`、`launchers/benchmark_envs/prepare_search_data.py` |
| ScienceWorld | `launchers/install_scienceworld.sh`、`launchers/prepare_scienceworld.sh` |

这些脚本保留本地和上游的真实运行要求。环境目录、CUDA/编译工具、兼容 wheel、模型/数据路径及日志账号需要在目标机器单独配置；Git clone 不会自动得到已经安装的软件环境。`local_train/` 含本机绝对路径和历史 SwanLab 设置。应在启动前检查最终配置和机器规则；本次未执行任何会启动 Ray、检索服务或 Java 网关的入口。

## 文件核对与发布边界

[source-sync-20261117.json](source-sync-20261117.json) 记录来源提交、逐文件路径对应、SHA256 和排除路径。该清单覆盖本次同步的本地源码；历史 `layout-map.json` 与 `docs/reference/source-snapshot.json` 保留为旧版记录，不代表当前文件摘要。

本地 README 保存为 [current-project-readme.md](reference/current-project-readme.md)，其中原项目的研究陈述不等于本项目独立验证的结果。原始参考说明仍保留，最新本地方法/环境文档在 `framework/docs/`。

凭据及含凭据规则文件、虚拟/Conda 环境、下载包、模型权重、训练/评测数据集、检索索引、checkpoint、W&B/SwanLab 日志和运行输出不上传。数据和索引软链接不跟随复制。小型软件定义（例如 ALFWorld 的 PDDL/TextWorld 规则）作为运行源码保留。

测试使用已有训练 Python 环境，在发布副本上执行 CPU 单元检查；没有使用 GPU、训练模型或调用付费评测。最终检查范围和结果记录在 [publication-validation.json](publication-validation.json)。

## 本次检查结果

119 项 CPU 单元测试通过；199 个 Shell 脚本语法检查通过；1,210 个同步文件的 SHA256 与本地来源一致。四个环境的 8 个纯 GRPO 训练/评测 wrapper 与上游基线提交逐字节一致。

全量 Python 语法检查中 523 个文件通过，另有一处上游已有问题：`framework/verl/workers/critic/dp_critic.py:81` 的赋值在 `=` 后直接换行，缺少括号或续行。该文件与上游基线一致，本次保留原文。GRPO 优势估计路径不启用 critic，119 项 CPU 测试也未执行该 critic；这不能解释为整个框架所有路径均已验证。使用 critic 的其他训练算法前需要单独修复并测试。
