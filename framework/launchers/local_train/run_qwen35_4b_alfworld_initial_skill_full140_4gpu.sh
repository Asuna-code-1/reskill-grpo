#!/usr/bin/env bash
# Change only validation coverage relative to the initial-skill-only recipe.
set -euo pipefail
[[ -n "${TMUX:-}" ]] || { echo 'Run training inside tmux.' >&2; exit 2; }
ROOT=/workspace/fudan/donghaosen/Self-Distillation-AgentRL
VALIDATION_ROOT=/data/fd/donghaosen/Self-Distillation-AgentRL/data/verl-agent/alfworld_fixed_valid_seen_140
"${ROOT}/local_assets/conda/envs/agentrl-reskill/bin/python" \
    "${ROOT}/launchers/local_train/prepare_alfworld_full_validation.py" --output-dir "${VALIDATION_ROOT}"
export VAL_DATA_SIZE=140 ALFWORLD_STRICT_EVAL=1
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-reskill_grpo_qwen35_4b_alfworld_4gpu_180step_initial_skill_only_no_sft_no_rewrite_full140_swanlab_$(date -u +%Y%m%dT%H%M%SZ)}"
exec bash "${ROOT}/launchers/local_train/run_qwen35_4b_alfworld_initial_skill_only_4gpu.sh" \
    "data.val_files=${VALIDATION_ROOT}/test.parquet" \
    data.val_batch_size=140 \
    "$@"
