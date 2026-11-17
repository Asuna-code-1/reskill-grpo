"""Start a fresh isolated ScienceWorld attempt with lower transient GPU memory."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import yaml
from queue_scienceworld_9b_after100 import start_next, verify_sources
from handoff_alfworld_full140 import ROOT, ASSETS, POINTER, write_json


def main(plan_path):
    stage = plan_path.parent
    setup = json.loads((ROOT/'local_assets/setup/latest-scienceworld-9b-repair.json').read_text())
    assert Path(setup['plan']) == plan_path
    old = json.loads(POINTER.read_text())
    assert old['task'] == 'scienceworld' and old['model_size'] == '9B'
    assert old['completed_steps'] in (0, 7)
    failure_log = Path(old['console_log']).read_text(errors='replace')
    assert ((Path(old['attempt_directory'])/'gpu-alert.json').exists() or
            'max_token_len=4096 and max_seq_len=4608' in failure_log), 'Unexpected failure; inspect before restarting'
    assert (Path(old['attempt_directory'])/'launcher.exit').exists()
    text = (stage/'resolved-config.yaml').read_text()
    config = yaml.safe_load(text[text.index('data:\n'):])
    actor = config['actor_rollout_ref']
    assert actor['actor']['ppo_max_token_len_per_gpu'] == 4608
    maximum_sequence = config['data']['max_prompt_length'] + config['data']['max_response_length']
    assert actor['actor']['ppo_max_token_len_per_gpu'] >= maximum_sequence, 'Actor token budget cannot fit one padded sequence'
    assert actor['rollout']['log_prob_max_token_len_per_gpu'] == 16384
    assert actor['ref']['log_prob_max_token_len_per_gpu'] == 16384
    assert actor['ref']['fsdp_config']['param_offload'] is True
    assert config['trainer']['total_training_steps'] == 180
    assert config['trainer']['resume_mode'] == 'disable'
    assert actor['actor']['optim']['lr'] == 1e-6
    assert config['algorithm']['reskill_grpo']['sft_coef'] == .1
    assert config['algorithm']['reskill_grpo']['enable_rewrite']
    assert not config['algorithm']['reskill_grpo']['rewrite_quality']['enable']
    old_plan_path = Path(json.loads((ROOT/'local_assets/setup/latest-scienceworld-9b-handoff.json').read_text())['plan'])
    original = json.loads(old_plan_path.read_text())
    before_text = (old_plan_path.parent/'resolved-config.yaml').read_text()
    before = yaml.safe_load(before_text[before_text.index('data:\n'):])
    differences = {}
    def compare(a, b, prefix=''):
        if isinstance(a, dict) and isinstance(b, dict):
            for key in a.keys() | b.keys():
                compare(a.get(key), b.get(key), prefix+'.'+key if prefix else key)
        elif a != b:
            differences[prefix] = {'before': a, 'after': b}
    compare(before, config)
    allowed = {'actor_rollout_ref.actor.ppo_max_token_len_per_gpu',
               'actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu',
               'actor_rollout_ref.ref.log_prob_max_token_len_per_gpu',
               'actor_rollout_ref.ref.fsdp_config.param_offload',
               'trainer.experiment_name', 'trainer.default_local_dir'}
    assert set(differences) <= allowed, 'Unexpected config changes: '+str(set(differences)-allowed)
    write_json(stage/'config-differences.json', differences)
    # No completed checkpoint exists before step 50; preserve all old artifacts.
    checkpoint = ASSETS/'training/checkpoints/reskill_grpo/scienceworld'/old['name']
    assert not list(checkpoint.glob('global_step_*')), 'Inspect available checkpoints before fresh restart'
    suffix = setup['suffix']
    name = 'reskill_grpo_qwen35_9b_scienceworld_4gpu_180step_kl_no_quality_lowmem_fresh_'+suffix
    out = ASSETS/'training/attempts'/name
    new = {k:v for k,v in old.items() if k not in (
        'launcher_exit','last_status_update','project_run_directory','swanlab_url','wandb_url',
        'first_five_verified','first_five_peaks_gib')}
    new.update(name=name,session='reskill-9b-scienceworld-'+suffix.rsplit('_',1)[1],
               attempt_directory=str(out),console_log=str(out/'console.log'),stage='starting',
               completed_steps=0,configuration_parent=old['name'],
               restart_reason=('actor_token_budget_smaller_than_4608_padded_sequence' if old['completed_steps']==0 else 'step8_actor_update_exceeded_130GiB_guard'),
               ppo_max_token_len_per_gpu=4608,forward_max_token_len_per_gpu=16384,
               reference_param_offload=True,wandb_run_id=suffix.rsplit('_',1)[1]+'9b')
    files=list(original['source_hashes'])+['launchers/local_train/restart_scienceworld_9b_memorysafe.py']
    hashes={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files}
    snapshot=ROOT/'local_assets/run_sources'/name
    for f in files:
        target=snapshot/f;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/f,target)
    write_json(snapshot/'sha256.json',hashes)
    new['source_snapshot']=str(snapshot)
    plan={'status':'preflight_passed','run':old,'next_run':new,'preflight_passed':True,
          'source_hashes':hashes,'config_differences':differences,'updated_at':time.time()}
    write_json(plan_path,plan)
    original.update(status='training_stopped_by_memory_guard',failure_after_completed_steps=7,
                    repair_plan=str(plan_path),failure_reason='step8_actor_update_exceeded_130GiB_guard')
    write_json(old_plan_path,original)
    verify_sources(plan)
    start_next(plan,plan_path)
    def status(value,**fields):
        plan.update(status=value,updated_at=time.time(),**fields);write_json(plan_path,plan)
        print(json.dumps({'status':value,**fields}),flush=True)
    status('training_started_verification_pending',run_name=name)
    last=-1
    for _ in range(5400):
        current=json.loads(POINTER.read_text())
        assert current['name']==name, 'Current experiment changed'
        assert not (out/'launcher.exit').exists(), 'Training stopped; inspect console and memory logs'
        console=(out/'console.log').read_text(errors='replace')
        urls=re.findall(r'https://wandb.ai/[\w.-]+/[\w.-]+/runs/[\w-]+',console)
        steps=[int(x) for x in re.findall(r'\bstep:(\d+) -',console)]
        completed=max(steps,default=0)
        if completed!=last:
            status('verifying_training',completed_steps=completed,wandb_url=urls[-1] if urls else None)
            last=completed
        if completed>=10 and current.get('first_five_verified'):
            report=json.loads((out/'five-step-supervision-report.json').read_text())
            assert report['actor_metrics_finite']
            assert not (out/'gpu-alert.json').exists()
            result={'verified_steps':completed,'actor_metrics_finite':True,'memory_guard_triggered':False,
                    'wandb_url':urls[-1] if urls else None,'time':time.time()}
            write_json(out/'startup-verification.json',result)
            status('verified_through_10_training_steps',**result)
            return
        time.sleep(2)
    raise RuntimeError('Training verification timed out')


if __name__=='__main__':
    plan_path=Path(sys.argv[1])
    try:
        main(plan_path)
    except Exception as error:
        value=json.loads(plan_path.read_text()) if plan_path.exists() else {}
        value.update(status='failed',error_type=type(error).__name__,error=str(error),updated_at=time.time())
        write_json(plan_path,value)
        raise
