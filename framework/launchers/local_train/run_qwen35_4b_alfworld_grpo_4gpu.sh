#!/usr/bin/env bash
# Pure GRPO matched to the 20261103T032858Z_14bcd ALFWorld experiment.
set -euo pipefail
[[ -n "${TMUX:-}" ]] || { echo 'Run training inside tmux.' >&2; exit 2; }
ROOT=/workspace/fudan/donghaosen/Self-Distillation-AgentRL
export MODEL_SIZE=4B
export MODEL_PATH=/data/fd/donghaosen/Self-Distillation-AgentRL/models/Qwen3.5-4B
source "${ROOT}/launchers/reskill_local_env.sh"
unset PIP_CONSTRAINT PIP_BUILD_CONSTRAINT PIP_REQUIREMENT
export GPU_ID=0,1,2,3 PAPER_CONFIG=1 RESKILL_TASK=alfworld
export TRAIN_DATA_SIZE=16 VAL_DATA_SIZE="${VAL_DATA_SIZE:-128}" GROUP_SIZE=8 PPO_MINI_BATCH_SIZE=256
export MAX_ENV_STEPS=30 MAX_PROMPT_LENGTH=2048 MAX_RESPONSE_LENGTH=512
export ALFWORLD_STRICT_EVAL="${ALFWORLD_STRICT_EVAL:-0}" VAL_BEFORE_TRAIN=true
export VAL_TEMPERATURE=0.4 VAL_DO_SAMPLE=true
export RESKILL_FAIL_ON_NONFINITE_GRAD=0 RESKILL_MAX_CONSECUTIVE_NONFINITE=3
export RESKILL_COORDINATED_FINITE_CHECK=1 MAX_ACTOR_CKPTS=4 SKIP_AGENT_DATA_PREP=1
export GPU_MEMORY_UTILIZATION=0.71 PPO_MICRO_BATCH_SIZE=64 LOG_PROB_MICRO_BATCH_SIZE=256
export RAY_NUM_CPUS=64 TOTAL_TRAINING_STEPS=180 TOTAL_EPOCHS=180 SAVE_FREQ=50 TEST_FREQ=5
export RESKILL_LOGGER=swanlab SWANLAB_MODE=online
export SWANLAB_ROOT="${ROOT}/local_assets/swanlab-config"
export SWANLAB_CONFIG_DIR="${ROOT}/local_assets/swanlab-config"
export SWANLAB_LOG_DIR=/data/fd/donghaosen/Self-Distillation-AgentRL/swanlab
export SWANLAB_API_KEY_FILE=/workspace/fudan/donghaosen/.credentials/swanlab-20261031-4b.key
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-grpo_qwen35_4b_alfworld_4gpu_180step_matched_swanlab_$(date -u +%Y%m%dT%H%M%SZ)}"
export RESKILL_GPU_INDICES=0,1,2,3
export RESKILL_RESOURCE_TRACE="/data/fd/donghaosen/Self-Distillation-AgentRL/training/resource-traces/${EXPERIMENT_NAME}"
export RESKILL_NUMERICS_DIR="/data/fd/donghaosen/Self-Distillation-AgentRL/training/numerics/${EXPERIMENT_NAME}"
export RESUME_MODE="${RESUME_MODE:-disable}"
case "${RESUME_MODE}" in
    disable) unset RESUME_CHECKPOINT ;;
    resume_path) : "${RESUME_CHECKPOINT:?Set the exact checkpoint path for resuming}" ;;
    *) echo "Unsupported RESUME_MODE: ${RESUME_MODE}" >&2; exit 2 ;;
esac
cd "${ROOT}"
exec "${ROOT}/local_assets/conda/envs/agentrl-reskill/bin/python" launchers/local_train/grpo_alfworld_recipe.py \
    algorithm.reskill_grpo.enable=False \
    algorithm.reskill_grpo.rewrite_quality.enable=False \
    env.disable_thinking=True \
    trainer.del_local_ckpt_after_load=False \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.01 \
    algorithm.use_kl_in_reward=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.rollout.free_cache_engine=True \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=20480 \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=131072 \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=131072 \
    actor_rollout_ref.ref.fsdp_config.param_offload=False \
    actor_rollout_ref.rollout.max_model_len=9216 \
    actor_rollout_ref.rollout.max_num_batched_tokens=9216 \
    actor_rollout_ref.rollout.max_num_seqs=128 \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.rollout.enforce_eager=True \
    "+actor_rollout_ref.rollout.engine_kwargs.vllm.limit_mm_per_prompt={image:0,video:0}" \
    +ray_init._temp_dir="${RAY_TMPDIR}" \
    +ray_init.include_dashboard=False \
    +ray_init.object_store_memory=8589934592 \
    "$@"
