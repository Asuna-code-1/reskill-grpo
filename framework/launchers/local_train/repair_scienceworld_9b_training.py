"""Verify corrected update weights, preserve the old checkpoint, and restart fresh."""
import fcntl
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import yaml
from handoff_alfworld_full140 import ROOT, ASSETS, POINTER, write_json, process_info, stop_owned_run
from queue_scienceworld_9b_after100 import start_next, verify_sources


def main(plan_path):
    stage=plan_path.parent
    lock=(stage/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not (stage/'restart-claimed.json').exists(), 'Restart already attempted; inspect before retry'
    setup=json.loads((ROOT/'local_assets/setup/latest-scienceworld-9b-update-repair.json').read_text())
    assert Path(setup['plan'])==plan_path
    old=json.loads(POINTER.read_text())
    assert old['task']=='scienceworld' and old['model_size']=='9B'
    assert old['stage']=='running' and not (Path(old['attempt_directory'])/'launcher.exit').exists()
    text=(stage/'resolved-config.yaml').read_text();cfg=yaml.safe_load(text[text.index('data:\n'):])
    a=cfg['actor_rollout_ref']['actor'];s=cfg['algorithm']['reskill_grpo']
    assert a['ppo_mini_batch_size']==64 and a['ppo_micro_batch_size_per_gpu']==1
    assert a['normalize_partial_minibatches'] is True
    assert a['loss_agg_mode']=='seq-mean-token-mean' and a['use_dynamic_bsz'] is True
    assert a['ppo_max_token_len_per_gpu']>=cfg['data']['max_prompt_length']+cfg['data']['max_response_length']==4608
    assert a['optim']['lr']==1e-6 and a['kl_loss_coef']==.01 and a['entropy_coeff']==.001
    assert s['sft_coef']==.1 and s['require_success'] is True and not s['rewrite_quality']['enable']
    assert cfg['trainer']['total_training_steps']==100 and cfg['trainer']['resume_mode']=='disable'
    assert cfg['data']['train_batch_size']==16 and cfg['env']['rollout']['n']==8 and cfg['env']['max_steps']==20
    with (stage/'gradient-regression.log').open('w') as log:
        subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-p','test_reskill_scienceworld_update_weights.py','-v'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    checkpoint=ASSETS/'training/checkpoints/reskill_grpo/scienceworld'/old['name']/'global_step_50'
    files=[checkpoint/'data.pt']+[checkpoint/'actor'/f'{kind}_world_size_4_rank_{rank}.pt' for kind in ('model','optim','extra_state') for rank in range(4)]
    assert all(p.is_file() and p.stat().st_size>0 for p in files), 'Preserve complete step-50 checkpoint before restart'
    write_json(stage/'preserved-checkpoint.json',{'path':str(checkpoint),'files':{str(p.relative_to(checkpoint)):p.stat().st_size for p in files}})
    suffix=setup['suffix'];name='reskill_grpo_qwen35_9b_scienceworld_4gpu_100step_updatefix_fresh_'+suffix
    out=ASSETS/'training/attempts'/name
    new={k:v for k,v in old.items() if k not in ('launcher_exit','last_status_update','project_run_directory','swanlab_url','wandb_url','first_five_verified','first_five_peaks_gib')}
    new.update(name=name,session='reskill-9b-scienceworld-'+suffix.rsplit('_',1)[1],attempt_directory=str(out),console_log=str(out/'console.log'),stage='starting',completed_steps=0,
        configuration_parent=old['name'],restart_reason='scienceworld_minibatch_and_execution_loss_weighting_fix',total_training_steps=100,ppo_mini_batch_size=64,ppo_micro_batch_size_per_gpu=1,
        loss_agg_mode='seq-mean-token-mean',normalize_partial_minibatches=True,wandb_run_id=suffix.rsplit('_',1)[1]+'9b',resume_mode='disable',resume_step=0,fresh_base_model=True,optimizer_state='new')
    original_path=Path(json.loads((ROOT/'local_assets/setup/latest-scienceworld-9b-handoff.json').read_text())['plan'])
    source_files=list(json.loads(original_path.read_text())['source_hashes'])+['launchers/local_train/repair_scienceworld_9b_training.py','tests/test_reskill_scienceworld_update_weights.py']
    hashes={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in source_files}
    snapshot=ROOT/'local_assets/run_sources'/name
    for relative in source_files:
        target=snapshot/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/relative,target)
    write_json(snapshot/'sha256.json',hashes);new['source_snapshot']=str(snapshot)
    pane_pid=int(subprocess.check_output(['tmux','display-message','-p','-t',old['session'],'#{pane_pid}'],text=True).strip())
    plan={'status':'preflight_passed','run':old,'next_run':new,'source_hashes':hashes,'pane_identity':process_info(pane_pid),'preflight_passed':True,'preserved_checkpoint':str(checkpoint),'unchanged':['reward definition','success>=100 skill gate','skill SFT coefficient 0.1','learning rate 1e-6','KL 0.01','20 environment actions','2059 train and 200 validation tasks']}
    write_json(plan_path,plan)
    def status(value,**fields):
        plan.update(status=value,updated_at=time.time(),**fields);write_json(plan_path,plan);print(json.dumps({'status':value,**fields}),flush=True)
    verify_sources(plan)
    with (stage/'restart-claimed.json').open('x') as handle:json.dump({'time':time.time()},handle)
    write_json(Path(old['attempt_directory'])/'planned-stop-reason.json',{'reason':new['restart_reason'],'repair_plan':str(plan_path),'preserved_checkpoint':str(checkpoint)})
    status('stopping_previous_training_for_repair')
    stop_owned_run(old,plan['pane_identity'],stage)
    status('previous_training_stopped');time.sleep(17)
    start_next(plan,plan_path)
    status('corrected_training_started',new_run=name)
    last=-1;cloud=None
    for _ in range(7200):
        current=json.loads(POINTER.read_text());assert current['name']==name
        assert not (out/'launcher.exit').exists(), 'Corrected training exited; inspect console'
        text=(out/'console.log').read_text(errors='replace')
        urls=re.findall(r'https://wandb.ai/[\w.-]+/[\w.-]+/runs/[\w-]+',text)
        steps=[int(x) for x in re.findall(r'\bstep:(\d+) -',text)];completed=max(steps,default=0)
        url=urls[-1] if urls else None
        if completed!=last or url!=cloud:
            status('verifying_corrected_training',completed_steps=completed,wandb_url=url);last=completed;cloud=url
        if completed>=10 and current.get('first_five_verified'):
            assert not (out/'gpu-alert.json').exists()
            status('verified_through_10_steps',completed_steps=completed,wandb_url=url)
            write_json(out/'startup-verification.json',{'verified_steps':completed,'wandb_url':url,'updates_fixed':True,'time':time.time()})
            return
        time.sleep(2)
    status('training_verification_timed_out')

if __name__=='__main__':
    path=Path(sys.argv[1])
    try:main(path)
    except Exception as error:
        record=json.loads(path.read_text()) if path.exists() else {}
        record.update(status='failed',error_type=type(error).__name__,error=str(error),updated_at=time.time());write_json(path,record)
        raise
