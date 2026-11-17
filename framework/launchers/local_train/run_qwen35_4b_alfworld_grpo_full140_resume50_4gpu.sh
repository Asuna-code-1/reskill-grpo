#!/usr/bin/env bash
# Resume the unchanged full-validation pure GRPO recipe after global step 50.
set -euo pipefail
[[ -n "${TMUX:-}" ]] || { echo 'Run training inside tmux.' >&2; exit 2; }
ROOT=/workspace/fudan/donghaosen/Self-Distillation-AgentRL
: "${RESUME_CHECKPOINT:?Set the pure GRPO global_step_50 checkpoint}"
[[ "${RESUME_CHECKPOINT}" == /data/fd/donghaosen/Self-Distillation-AgentRL/training/checkpoints/grpo/alfworld/*/global_step_50 ]] || {
    echo 'Expected an owned ALFWorld pure GRPO global_step_50 checkpoint.' >&2; exit 2;
}
[[ -s "${RESUME_CHECKPOINT}/data.pt" ]] || { echo 'Missing dataloader state.' >&2; exit 2; }
export RESUME_MODE=resume_path
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-grpo_qwen35_4b_alfworld_4gpu_180step_full140_resume50_swanlab_$(date -u +%Y%m%dT%H%M%SZ)}"
exec bash "${ROOT}/launchers/local_train/run_qwen35_4b_alfworld_grpo_full140_4gpu.sh" \
    "trainer.resume_from_path=${RESUME_CHECKPOINT}" \
    "$@"
