# 纯 GRPO baseline

本目录索引原参考项目 Self-Distillation-AgentRL 的纯 GRPO 路径，以及本地与 ReSkill-GRPO 对齐的 ALFWorld 实验脚本。实际实现统一保留在 `framework/`，不复制第二份 trainer。

上游：[aim-uofa/Self-Distillation-AgentRL](https://github.com/aim-uofa/Self-Distillation-AgentRL)，本地基线提交 `35a44f5c5647b1785ad23ddf0ffbd196b695bf86`。当前共享框架包含本地兼容性、数值稳定性和环境修复，不应标为未经修改的上游发布版。上游研究说明见 [历史 README](../../docs/reference/original-project-readme.md)。

## 原项目四个环境的入口

以下路径均相对于 `framework/`；从该目录运行。它们使用共享 `run_grpo_1gpu.sh` → `run_skill_method_1gpu.sh grpo` → `verl.trainer.main_ppo`。

| 环境 | 训练 | 评测 |
|---|---|---|
| ALFWorld | `launchers/train_grpo_alfworld.sh` | `launchers/test_grpo_alfworld.sh` |
| WebShop | `launchers/train_grpo_webshop.sh` | `launchers/test_grpo_webshop.sh` |
| ScienceWorld | `launchers/train_grpo_scienceworld.sh` | `launchers/test_grpo_scienceworld.sh` |
| Search-QA | `launchers/train_grpo_search.sh` | `launchers/test_grpo_search.sh` |

checkpoint 合并入口：[merge_grpo_checkpoint.sh](../../framework/launchers/merge_grpo_checkpoint.sh)。通用评测入口：[test_grpo_model.sh](../../framework/launchers/test_grpo_model.sh)。原项目 SDAR、GRPO+OPSD 等其余基线入口和依赖也保留在 `framework/launchers/`。

GRPO 优势函数见 [core_algos.py](../../framework/verl/trainer/ppo/core_algos.py)，训练接入见 [ray_trainer.py](../../framework/verl/trainer/ppo/ray_trainer.py)，策略损失和 KL 见 [dp_actor.py](../../framework/verl/workers/actor/dp_actor.py)。

## 本地匹配对照与消融

| 设置 | 初始 Skill | 反馈改写 | Skill SFT | 入口（`framework/launchers/local_train/`） |
|---|---|---|---|---|
| 纯 GRPO，历史 128 次验证 | 无 | 无 | 无 | `run_qwen35_4b_alfworld_grpo_4gpu.sh` |
| 纯 GRPO，固定 140 个 valid_seen 实例 | 无 | 无 | 无 | `run_qwen35_4b_alfworld_grpo_full140_4gpu.sh` |
| Initial-Skill-only，固定 140 实例 | 有 | 无 | 无 | `run_qwen35_4b_alfworld_initial_skill_full140_4gpu.sh` |
| 完整 ReSkill-GRPO，历史 128 次验证 | 有 | 有 | 有 | `run_qwen35_4b_fresh_kl_eos_fixed.sh` |

纯 GRPO 显式设置 `algorithm.reskill_grpo.enable=False`，关闭重写质量监督，使用原生 GRPO trainer。固定 140 验证脚本额外设置 `sft_coef=0` 和 `enable_rewrite=False`。仅关闭 SFT 系数、仍生成并注入初始 Skill 的实验属于 Initial-Skill-only，不能称为纯 GRPO。

本地 4B 匹配脚本使用 Qwen3.5-4B、4 GPU、16 个任务组、group size 8、180 步、每 5 步验证、每 50 步保存、KL 系数 0.01。GRPO 入口通过 `grpo_alfworld_recipe.py` 复用基础 recipe。检查真实 Hydra 覆盖项时需同时读取外层脚本、recipe 和公共 launcher；表格只作索引，不代替最终配置。

固定验证集由 [prepare_alfworld_full_validation.py](../../framework/launchers/local_train/prepare_alfworld_full_validation.py) 构建。固定 140 实例与历史 128 次可重复抽样的结果不能直接作为同口径对比。严谨对照还需一致的模型、数据划分、实例 ID、训练预算、采样设置及随机种子。本次源码发布未运行或重新测量 baseline，不新增性能结论。

## 运行条件

环境、模型、数据准备脚本一并发布，见 [运行与同步说明](../../docs/source-update-20261117.md)。本机专用 `local_train/` 脚本保留原绝对路径和日志后端，迁移机器须调整路径、GPU 和凭据文件位置；它们不是通用安装器。模型、数据、checkpoint、日志和密钥不在 Git 中。
