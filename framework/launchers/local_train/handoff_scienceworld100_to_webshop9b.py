"""Wait for a fully saved ScienceWorld step 100, then launch fresh WebShop 9B."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time
from handoff_alfworld_full140 import ROOT, ASSETS, POINTER, write_json, stop_owned_run

LAUNCHER='launchers/local_train/run_qwen35_9b_webshop_4gpu.sh'


def verify_sources(plan):
    for relative,digest in plan['source_hashes'].items():
        assert hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()==digest,'Source changed: '+relative


def checkpoint_ready(plan):
    old=plan['run'];target=100
    text=Path(old['console_log']).read_text(errors='replace')
    if not re.search(r'\bstep:100 -',text):return None
    base=ASSETS/'training/checkpoints/reskill_grpo/scienceworld'/old['name']
    ckpt=base/'global_step_100'
    files=[ckpt/'data.pt']+[ckpt/'actor'/f'{kind}_world_size_4_rank_{rank}.pt' for kind in ('model','optim','extra_state') for rank in range(4)]
    if not all(p.is_file() and p.stat().st_size>0 for p in files):return None
    marker=base/'latest_checkpointed_iteration.txt'
    if not marker.exists():return None
    try:
        if int(marker.read_text().strip())<target:return None
        validation=base/'validation_skills/step-100.jsonl'
        with validation.open() as handle:rows=[json.loads(x) for x in handle if x.strip()]
    except (ValueError,OSError):return None
    if len(rows)!=200 or [x.get('task_id') for x in rows]!=plan['expected_validation_ids']:return None
    if not all(x.get('step')==target and math.isfinite(float(x['native_score'])) for x in rows):return None
    return {'checkpoint':str(ckpt),'step':target,'rank_files':{str(p.relative_to(ckpt)):p.stat().st_size for p in files},'validation_file':str(validation),'validation_tasks':len(rows),'unique_validation_tasks':len({x['task_id'] for x in rows})}


def train(plan_path):
    plan=json.loads(plan_path.read_text());verify_sources(plan)
    env=dict(os.environ,EXPERIMENT_NAME=plan['next_run']['name'],WANDB_MODE='online',WANDB_RUN_ID=plan['next_run']['wandb_run_id'],WANDB_RESUME='never')
    if not env.get('WANDB_API_KEY'):
        match=re.search(r'wandb_v1_[A-Za-z0-9_-]+',(ROOT.parent/'AGENTS.md').read_text());assert match,'W&B credential missing';env['WANDB_API_KEY']=match[0]
    os.execve('/bin/bash',['bash',str(ROOT/LAUNCHER)],env)


def start_next(plan,plan_path):
    new=plan['next_run'];old=plan['run'];assert json.loads(POINTER.read_text())['name']==old['name']
    assert (Path(old['attempt_directory'])/'launcher.exit').exists()
    for _ in range(60):
        raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used','--format=csv,noheader,nounits'],text=True)
        used={int(x.split(',')[0]):float(x.split(',')[1]) for x in raw.splitlines()}
        if all(used[i]<5120 for i in new['gpus']):break
        time.sleep(2)
    else:raise RuntimeError('Requested GPUs still occupied; refusing a second job')
    out=Path(new['attempt_directory']);out.mkdir(parents=True,exist_ok=False);(out/'console.log').touch()
    write_json(out/'experiment.json',new)
    with (ASSETS/'training/attempts.jsonl').open('a') as handle:handle.write(json.dumps(json.loads(POINTER.read_text()))+'\n')
    write_json(POINTER,new)
    subprocess.run([sys.executable,str(ROOT/'launchers/local_train/publish_project_run.py')],cwd=ROOT,check=True)
    subprocess.run(['tmux','new-session','-d','-s',new['session'],'-c',str(ROOT),'bash --noprofile --norc -i'],check=True)
    command=shlex.join([sys.executable,'-u',str(Path(__file__).resolve()),str(plan_path),'--train'])+' > '+shlex.quote(str(out/'console.log'))+' 2>&1; code=$?; printf "%s\\n" "$code" > '+shlex.quote(str(out/'launcher.exit'))
    subprocess.run(['tmux','send-keys','-t',new['session'],'-l',command],check=True);subprocess.run(['tmux','send-keys','-t',new['session'],'Enter'],check=True)
    for label,script in [('memory','supervise_9b_first_five.py'),('status','watch_run_status.py'),('sync','watch_swanlab_sync.py'),('finalize','finalize_swanlab_on_exit.py')]:
        cmd=shlex.join([sys.executable,'-u',str(ROOT/'launchers/local_train'/script)])+' > '+shlex.quote(str(out/(label+'-watch.log')))+' 2>&1'
        subprocess.run(['tmux','new-session','-d','-s',new['session']+'-'+label,'-c',str(ROOT),cmd],check=True)


def controller(path):
    plan=json.loads(path.read_text());stage=path.parent
    lock=(stage/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not (stage/'handoff-claimed.json').exists(),'Handoff already claimed'
    assert plan['preflight_passed'];verify_sources(plan)
    old=plan['run']
    def status(value,**fields):
        plan.update(status=value,updated_at=time.time(),**fields);write_json(path,plan);print(json.dumps({'status':value,**fields}),flush=True)
    last=None
    while True:
        current=json.loads(POINTER.read_text());assert current['name']==old['name'],'Current experiment changed'
        ready=checkpoint_ready(plan)
        if ready:break
        assert not (Path(old['attempt_directory'])/'launcher.exit').exists(),'ScienceWorld exited before complete checkpoint 100'
        if current.get('completed_steps')!=last:
            last=current.get('completed_steps');status('waiting_for_scienceworld_step100_save',completed_steps=last)
        time.sleep(2)
    verify_sources(plan)
    with (stage/'handoff-claimed.json').open('x') as handle:json.dump({'step':100,'time':time.time()},handle)
    write_json(stage/'checkpoint-verification.json',ready);write_json(Path(old['attempt_directory'])/'step100-webshop-handoff.json',ready)
    status('step100_checkpoint_verified_stopping_scienceworld',checkpoint=ready['checkpoint'])
    stop_owned_run(old,plan['pane_identity'],stage);status('scienceworld_stopped_after_saved_step100');time.sleep(17)
    start_next(plan,path);status('webshop_9b_started',new_run=plan['next_run']['name'])
    try:
        from stop_at_step_then_restart import finish_cloud
        status('webshop_9b_started',previous_cloud_finished=finish_cloud(old,100))
    except Exception as error:print('Previous cloud finalization pending: '+type(error).__name__,flush=True)
    last=-1;url=None
    for _ in range(7200):
        new=json.loads(POINTER.read_text());assert new['name']==plan['next_run']['name']
        out=Path(new['attempt_directory']);assert not (out/'launcher.exit').exists(),'WebShop training exited; inspect console'
        text=(out/'console.log').read_text(errors='replace');urls=re.findall(r'https://wandb.ai/[\w.-]+/[\w.-]+/runs/[\w-]+',text)
        steps=[int(x) for x in re.findall(r'\bstep:(\d+) -',text)];completed=max(steps,default=0);cloud=urls[-1] if urls else None
        if completed!=last or cloud!=url:
            status('verifying_webshop_training',completed_steps=completed,wandb_url=cloud);last=completed;url=cloud
        if completed>=10 and new.get('first_five_verified'):
            assert not (out/'gpu-alert.json').exists();write_json(out/'startup-verification.json',{'verified_steps':completed,'wandb_url':cloud,'time':time.time()});status('verified_through_10_steps',completed_steps=completed,wandb_url=cloud);return
        time.sleep(2)
    status('webshop_verification_timed_out')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('plan',type=Path);parser.add_argument('--train',action='store_true');args=parser.parse_args()
    if args.train:train(args.plan)
    else:
        try:controller(args.plan)
        except Exception as error:
            value=json.loads(args.plan.read_text());value.update(status='failed',error_type=type(error).__name__,error=str(error),updated_at=time.time());write_json(args.plan,value);raise
