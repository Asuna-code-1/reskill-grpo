# ReSkill-GRPO 图表

| 图表 | 内容 | 文件 |
|---|---|---|
| 方法总览 v16 | 同一策略生成 Skill、执行任务、依据反馈改写并联合更新 | [PDF](method/ReSkill-GRPO_Overall_Method.pdf) · [PNG](method/ReSkill-GRPO_Overall_Method.png) · [可编辑 PPTX](method/ReSkill-GRPO_Overall_Method.pptx) |
| Motivation v4 | 用交互反馈构造 Skill 改写目标的动机与示意 | [PDF](motivation/ReSkill-GRPO_Motivation.pdf) · [PNG](motivation/ReSkill-GRPO_Motivation.png) · [可编辑 PPTX](motivation/ReSkill-GRPO_Motivation.pptx) · [图注](motivation/caption.txt) |
| Skill refinement（Fig. 3） | 随训练步数变化的改写编辑比例、接受率、改写变化率，以及初始和改写后 Skill 的平均 token 数。浅线为逐步均值，实线为 EMA（α = 0.15） | [论文版 PDF](results/skill-refinement/skill_refinement_combined_fig3.pdf) · [大图 PDF](results/skill-refinement/skill_refinement_combined_large.pdf) |
| ALFWorld 训练耗时 | 4B 模型、固定 140 局验证设置下，对齐第 1–47 个训练步，比较 Initial-Skill-only 与纯 GRPO 的分阶段耗时和回复长度 | [PDF](results/alfworld-timing/timing-overview.pdf) · [PNG](results/alfworld-timing/timing-overview.png) · [SVG](results/alfworld-timing/timing-overview.svg) · [逐步数据](results/alfworld-timing/per-step-comparison.csv) · [阶段汇总](results/alfworld-timing/phase-summary.csv) |

早期基于 SEED 原型绘制的 [方法图](earlier-designs/method) 和 [motivation 图](earlier-designs/motivation) 保留了 Excalidraw 源文件和素材来源记录。[ACL 草稿中使用的 motivation 图](motivation/acl-draft/motivation-2.pdf) 单独保存，便于对应论文排版。
