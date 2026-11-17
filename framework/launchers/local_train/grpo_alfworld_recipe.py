"""Credential-safe native GRPO entrypoint using the matched ALFWorld defaults."""
import json
import os
import sys
from pathlib import Path

from launchers.reskill_recipe import recipe


def main():
    root, env, overrides = recipe()
    assert env.get('RESKILL_TASK', 'alfworld') == 'alfworld'
    assert env['RESKILL_LOGGER'] == 'swanlab'
    args = sys.argv[1:]
    config_only = '--cfg' in args
    command = ['bash', str(root / 'launchers/run_skill_method_1gpu.sh'),
               'grpo', 'alfworld', *overrides, *args]
    if not config_only:
        destination = root / 'checkpoints/grpo/alfworld' / env['EXPERIMENT_NAME']
        if destination.exists():
            raise SystemExit(f'Refusing to reuse an existing experiment: {destination}')
        if any(a.lstrip('+').startswith(('trainer.experiment_name=', 'trainer.default_local_dir=',
                                       'trainer.resume_mode=')) for a in args):
            raise SystemExit('Use the dedicated identity and resume environment settings.')
        env['SWANLAB_API_KEY'] = Path(env['SWANLAB_API_KEY_FILE']).read_text().strip()
        env.pop('SWANLAB_RUN_ID', None)
        env.pop('SWANLAB_RESUME', None)
        keys = ['MODEL_PATH', 'CONDA_ENV', 'PROJECT_ROOT', 'DATA_ROOT', 'GPU_ID',
                'PAPER_CONFIG', 'TRAIN_DATA_SIZE', 'VAL_DATA_SIZE', 'GROUP_SIZE',
                'PPO_MINI_BATCH_SIZE', 'TOTAL_TRAINING_STEPS', 'TOTAL_EPOCHS',
                'MAX_ENV_STEPS', 'MAX_PROMPT_LENGTH', 'MAX_RESPONSE_LENGTH',
                'TEST_FREQ', 'SAVE_FREQ', 'ALFWORLD_STRICT_EVAL', 'RESUME_MODE',
                'VAL_BEFORE_TRAIN', 'EXPERIMENT_NAME', 'RESKILL_LOGGER',
                'GPU_MEMORY_UTILIZATION', 'PPO_MICRO_BATCH_SIZE', 'LOG_PROB_MICRO_BATCH_SIZE',
                'RESKILL_FAIL_ON_NONFINITE_GRAD', 'RESKILL_MAX_CONSECUTIVE_NONFINITE',
                'RESKILL_COORDINATED_FINITE_CHECK']
        manifest = {'method': 'grpo', 'environment': {k: env[k] for k in keys},
                    'command': command,
                    'reference_run': 'reskill_grpo_qwen35_4b_alfworld_4gpu_180step_kl_no_quality_fresh_kl_eos_fixed_swanlab_20261103T032858Z_14bcd'}
        path = root / 'local_assets/recipes' / (env['EXPERIMENT_NAME'] + '.json')
        with path.open('x') as handle:
            json.dump(manifest, handle, indent=2)
    os.execvpe(command[0], command, env)


if __name__ == '__main__':
    main()
