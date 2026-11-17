"""Restart with the previous objective and optimization settings, as requested."""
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
    assert not (stage/'restart-claimed.json').exists(), 'Restart already claimed'
    setup=json.loads((ROOT/'local_assets/setup/latest-scienceworld-9b-original-loss-restart.json').read_text())
    assert Path(setup['plan'])==plan_path
    old=json.loads(POINTER.read_text());assert old['task']=='scienceworld' and old['model_size']=='9B'
    assert not (Path(old['attempt_directory'])/'launcher.exit').exists()
    update_path=Path(json.loads((ROOT/'local_assets/setup/latest-scienceworld-9b-update-repair.json').read_text())['plan'])
    update_plan=json.loads(update_path.read_text());baseline=update_plan['run']
    assert baseline['name'].endswith('_920ed') and old['name']==update_plan['next_run']['name']
    baseline_path=Path(json.loads((ROOT/'local_assets/setup/latest-scienceworld-9b-repair.json').read_text())['plan']).parent/'resolved-config.yaml'
    def load_cfg(path):
        text=path.read_text();return yaml.safe_load(text[text.index('data:\n'):])
    previous=load_cfg(baseline_path);current=load_cfg(stage/'resolved-config.yaml')
    differences={}
    def compare(a,b,key=''):
        if isinstance(a,dict) and isinstance(b,dict):
            for child in a.keys()|b.keys():compare(a.get(child),b.get(child),key+'.'+child if key else child)
        elif a!=b:differences[key]={'before':a,'after':b}
    compare(previous,current)
    assert set(differences)<= {'trainer.experiment_name','trainer.default_local_dir'}, 'Training settings differ from the previous experiment: '+str(differences)
    actor=current['actor_rollout_ref']['actor']
    assert actor['loss_agg_mode']=='token-mean' and not actor.get('normalize_partial_minibatches',False)
    assert actor['ppo_mini_batch_size']==256 and actor['ppo_micro_batch_size_per_gpu']==64
    assert current['trainer']['total_training_steps']==180
    assert actor['ppo_max_token_len_per_gpu']>=current['data']['max_prompt_length']+current['data']['max_response_length']==4608
    write_json(stage/'configuration-equivalence.json',{'training_settings_identical':True,'baseline':baseline['name'],'baseline_config':str(baseline_path),'differences':differences})
    with (stage/'legacy-gradient-regression.log').open('w') as log:
        subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-p','test_reskill_scienceworld_update_weights.py','-v'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    suffix=setup['suffix'];name='reskill_grpo_qwen35_9b_scienceworld_4gpu_180step_original_loss_fresh_'+suffix
    out=ASSETS/'training/attempts'/name
    new={k:v for k,v in baseline.items() if k not in ('launcher_exit','last_status_update','project_run_directory','swanlab_url','wandb_url','first_five_verified','first_five_peaks_gib')}
    new.update(name=name,session='reskill-9b-scienceworld-'+suffix.rsplit('_',1)[1],attempt_directory=str(out),console_log=str(out/'console.log'),stage='starting',completed_steps=0,
        configuration_parent=baseline['name'],interrupted_run=old['name'],restart_reason='user_requested_original_loss_and_training_parameters',total_training_steps=180,ppo_mini_batch_size=256,ppo_micro_batch_size_per_gpu=64,
        loss_agg_mode='token-mean',normalize_partial_minibatches=False,wandb_run_id=suffix.rsplit('_',1)[1]+'9b',resume_mode='disable',resume_step=0,fresh_base_model=True,optimizer_state='new')
    source_files=list(update_plan['source_hashes'])+['launchers/local_train/restart_scienceworld_9b_original_loss.py']
    hashes={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in source_files}
    snapshot=ROOT/'local_assets/run_sources'/name
    for relative in source_files:
        target=snapshot/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/relative,target)
    write_json(snapshot/'sha256.json',hashes);new['source_snapshot']=str(snapshot)
    pane_pid=int(subprocess.check_output(['tmux','display-message','-p','-t',old['session'],'#{pane_pid}'],text=True).strip())
    plan={'status':'preflight_passed','run':old,'baseline':baseline['name'],'next_run':new,'source_hashes':hashes,'pane_identity':process_info(pane_pid),'preflight_passed':True,'configuration_equivalence':str(stage/'configuration-equivalence.json')}
    write_json(plan_path,plan)
    def status(value,**fields):
        plan.update(status=value,updated_at=time.time(),**fields);write_json(plan_path,plan);print(json.dumps({'status':value,**fields}),flush=True)
    verify_sources(plan)
    with (stage/'restart-claimed.json').open('x') as handle:json.dump({'time':time.time()},handle)
    write_json(Path(old['attempt_directory'])/'planned-stop-reason.json',{'reason':new['restart_reason'],'restart_plan':str(plan_path)})
    status('stopping_changed_loss_run')
    stop_owned_run(old,plan['pane_identity'],stage);time.sleep(17)
    stopped_plan=json.loads(update_path.read_text());stopped_plan.update(status='superseded_by_user_original_loss_request',replacement_plan=str(plan_path));write_json(update_path,stopped_plan)
    start_next(plan,plan_path);status('original_loss_training_started',new_run=name)
    last=-1;cloud=None
    for _ in range(7200):
        active=json.loads(POINTER.read_text());assert active['name']==name
        assert not (out/'launcher.exit').exists(), 'Training exited; inspect console'
        text=(out/'console.log').read_text(errors='replace');urls=re.findall(r'https://wandb.ai/[\w.-]+/[\w.-]+/runs/[\w-]+',text)
        steps=[int(x) for x in re.findall(r'\bstep:(\d+) -',text)];completed=max(steps,default=0);url=urls[-1] if urls else None
        if completed!=last or url!=cloud:
            status('verifying_original_loss_training',completed_steps=completed,wandb_url=url);last=completed;cloud=url
        if completed>=10 and active.get('first_five_verified'):
            assert not (out/'gpu-alert.json').exists()
            write_json(out/'startup-verification.json',{'verified_steps':completed,'wandb_url':url,'original_loss_preserved':True,'time':time.time()})
            status('verified_through_10_steps',completed_steps=completed,wandb_url=url);return
        time.sleep(2)
    status('training_verification_timed_out')

if __name__=='__main__':
    path=Path(sys.argv[1])
    try:main(path)
    except Exception as error:
        record=json.loads(path.read_text()) if path.exists() else {};record.update(status='failed',error_type=type(error).__name__,error=str(error),updated_at=time.time());write_json(path,record);raise
