#!/usr/bin/env bash
# Reuse the previous ALFWorld ReSkill recipe; remove feedback rewriting and Skill SFT.
set -euo pipefail
ROOT=/workspace/fudan/donghaosen/Self-Distillation-AgentRL
export RESKILL_TASK=alfworld
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-reskill_grpo_qwen35_4b_alfworld_4gpu_180step_initial_skill_only_no_sft_no_rewrite_swanlab_$(date -u +%Y%m%dT%H%M%SZ)}"
exec bash "${ROOT}/launchers/local_train/run_qwen35_4b_fresh_kl_eos_fixed.sh" \
    algorithm.reskill_grpo.sft_coef=0 \
    algorithm.reskill_grpo.enable_rewrite=False \
    "$@"
