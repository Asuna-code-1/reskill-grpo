#!/usr/bin/env bash
set -euo pipefail
[[ -n "${TMUX:-}" ]] || { echo 'Run training inside tmux.' >&2; exit 2; }
ROOT=/workspace/fudan/donghaosen/Self-Distillation-AgentRL
export MODEL_SIZE=9B
export MODEL_PATH=/data/fd/donghaosen/Self-Distillation-AgentRL/models/Qwen3.5-9B
source "${ROOT}/launchers/reskill_local_env.sh"
export RAY_TMPDIR=/data/fd/donghaosen/ray-sci9b
unset PIP_CONSTRAINT PIP_BUILD_CONSTRAINT PIP_REQUIREMENT
export MODEL_SIZE=9B GPU_ID=0,1,2,3
export RESKILL_FAIL_ON_NONFINITE_GRAD=0
export RESKILL_MAX_CONSECUTIVE_NONFINITE=3
export RESKILL_COORDINATED_FINITE_CHECK=1
export MAX_ACTOR_CKPTS=1000
export SKIP_AGENT_DATA_PREP=1
export GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.55}"
export PPO_MINI_BATCH_SIZE=256
export PPO_MICRO_BATCH_SIZE=64
export LOG_PROB_MICRO_BATCH_SIZE=256
export RAY_NUM_CPUS=64
export RESKILL_LOGGER=swanlab
export TOTAL_TRAINING_STEPS=180 TOTAL_EPOCHS=180 SAVE_FREQ=50
export VAL_DATA_SIZE=32
export TEST_FREQ=5
export RESKILL_TASK=scienceworld
export SCIENCEWORLD_REWARD_MODE=score
export SCIENCEWORLD_JAVA_OPTIONS='-Xmx512m -XX:-UsePerfData'
export MAX_PROMPT_LENGTH=4096 MAX_RESPONSE_LENGTH=512 MAX_ENV_STEPS=20
export SCIENCEWORLD_WORKER_PYTHON="${ROOT}/local_assets/conda/envs/agentrl-sciworld/bin/python"
export SWANLAB_MODE=online
export SWANLAB_ROOT="${ROOT}/local_assets/swanlab-config"
export SWANLAB_CONFIG_DIR="${ROOT}/local_assets/swanlab-config"
export SWANLAB_LOG_DIR="/data/fd/donghaosen/Self-Distillation-AgentRL/swanlab"
export SWANLAB_API_KEY_FILE="/workspace/fudan/donghaosen/.credentials/swanlab-20261031-4b.key"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-reskill_grpo_qwen35_9b_scienceworld_4gpu_180step_kl_no_quality_fresh_kl_eos_fixed_swanlab_$(date -u +%Y%m%dT%H%M%SZ)}"
export RESKILL_GPU_INDICES=0,1,2,3
export RESKILL_RESOURCE_TRACE="/data/fd/donghaosen/Self-Distillation-AgentRL/training/resource-traces/${EXPERIMENT_NAME}"
export RESKILL_NUMERICS_DIR="/data/fd/donghaosen/Self-Distillation-AgentRL/training/numerics/${EXPERIMENT_NAME}"
export RESUME_MODE=disable
unset RESUME_CHECKPOINT
cd "${ROOT}"
exec bash launchers/train_reskill_scienceworld.sh \
    trainer.logger=[console,wandb,swanlab] \
    algorithm.reskill_grpo.enable=True \
    algorithm.reskill_grpo.enable_rewrite=True \
    algorithm.reskill_grpo.sft_coef=0.1 \
    env.disable_thinking=True \
    trainer.del_local_ckpt_after_load=False \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.01 \
    algorithm.use_kl_in_reward=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.rollout.free_cache_engine=True \
    algorithm.reskill_grpo.rewrite_quality.enable=False \
    algorithm.reskill_grpo.require_changed_rewrite=False \
    algorithm.reskill_grpo.rewrite_quality.loss_coef=0.1 \
    algorithm.reskill_grpo.rewrite_quality.beta=1.0 \
    algorithm.reskill_grpo.rewrite_quality.interval=5 \
    algorithm.reskill_grpo.rewrite_quality.old_success_threshold=0.75 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.loss_agg_mode=token-mean \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=4608 \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=16384 \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=16384 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.rollout.max_num_seqs=128 \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.rollout.enforce_eager=True \
    "+actor_rollout_ref.rollout.engine_kwargs.vllm.limit_mm_per_prompt={image:0,video:0}" \
    +ray_init._temp_dir="${RAY_TMPDIR}" \
    +ray_init.include_dashboard=False \
    +ray_init.object_store_memory=8589934592 \
    "$@"
