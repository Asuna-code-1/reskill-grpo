"""Run archived full ReSkill-GRPO on ALFWorld 4B with only lambda_skill=0.05."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[2]
ASSETS=Path('/data/fd/donghaosen/Self-Distillation-AgentRL')
POINTER=ASSETS/'training/current-run.json'


def write_json(path,value):
    pending=path.with_name(path.name+'.pending');pending.write_text(json.dumps(value,indent=2)+'\n');pending.replace(path)


def train(setup):
    stage=Path(setup['directory']);record=json.loads((stage/'experiment.json').read_text())
    runtime=Path(setup['runtime_root'])
    manifest=json.loads((stage/'runtime-hashes.json').read_text())
    for relative,digest in manifest.items():assert hashlib.sha256((runtime/relative).read_bytes()).hexdigest()==digest,'Runtime changed: '+relative
    env=dict(os.environ,EXPERIMENT_NAME=record['name'],PROJECT_ROOT=str(runtime),PYTHONPATH=str(runtime),CONDA_BASE=str(ROOT.parent/'miniconda3'),WANDB_MODE='online',WANDB_RUN_ID=record['wandb_run_id'],WANDB_RESUME='never')
    if not env.get('WANDB_API_KEY'):
        match=re.search(r'wandb_v1_[A-Za-z0-9_-]+',(ROOT.parent/'AGENTS.md').read_text());assert match,'W&B credential missing';env['WANDB_API_KEY']=match[0]
    os.chdir(runtime);os.execve('/bin/bash',['bash',setup['launcher']],env)


def start(setup):
    stage=Path(setup['directory']);runtime=Path(setup['runtime_root']);old=json.loads((stage/'previous-run.json').read_text())
    assert json.loads((stage/'config-equivalence-check.json').read_text())['passed']
    assert json.loads((stage/'source-equivalence.json').read_text())['passed']
    assert json.loads(POINTER.read_text())['name']==old['name']
    assert (Path(old['attempt_directory'])/'launcher.exit').exists(),'Previous coefficient run still running'
    assert (stage/'previous-stop-verification.json').exists()
    assert not json.loads((stage/'previous-stop-verification.json').read_text())['remaining']
    matches=[]
    for line in (ASSETS/'training/attempts.jsonl').read_text().splitlines():
        item=json.loads(line)
        if item.get('name')==setup['baseline_name']:matches.append(item)
    baseline=matches[-1];name=setup['run_name'];out=ASSETS/'training/attempts'/name
    assert not out.exists(),'Run already created; inspect it instead of launching twice'
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used','--format=csv,noheader,nounits'],text=True)
    memory={int(x.split(',')[0]):float(x.split(',')[1]) for x in raw.splitlines()}
    assert all(memory[i]<5120 for i in (0,1,2,3)),'Requested GPUs still occupied'
    record={k:v for k,v in baseline.items() if k not in ('launcher_exit','last_status_update','project_run_directory','swanlab_url','wandb_url','first_five_verified','first_five_peaks_gib')}
    record.update(name=name,session='reskill-grpo-alfworld-4b-sft005-'+setup['suffix'].rsplit('_',1)[1],attempt_directory=str(out),console_log=str(out/'console.log'),stage='starting',method='reskill_grpo',task='alfworld',env_name='alfworld/AlfredTWEnv',model_size='4B',lambda_skill=.05,completed_steps=0,resume_mode='disable',resume_step=0,resume_from_path=None,fresh_base_model=True,optimizer_state='new',starting_global_step=0,logging_backend='wandb+swanlab',wandb_run_id=setup['suffix'].rsplit('_',1)[1]+'4b',configuration_parent=setup['baseline_name'],coefficient_comparison_run=setup['comparison_run'],sensitivity_parameter='algorithm.reskill_grpo.sft_coef',sensitivity_baseline_value=.1,sensitivity_value=.05,rewrite_enabled=True,skill_sft_enabled=True,validation_size=128,validation_batch_size=128,strict_eval=False,max_env_steps=30,max_prompt_length=2048,max_response_length=512,max_actor_ckpts=1000,train_batch_size=16,ppo_mini_batch_size=256,loss_agg_mode='token-mean',runtime_root=str(runtime),training_launcher=setup['launcher'],val_before_train=True)
    original_hashes=json.loads((Path(setup['baseline_snapshot'])/'sha256.json').read_text());files=list(original_hashes)+['agent_system/multi_turn_rollout/rollout_loop.py','agent_system/multi_turn_rollout/utils.py','agent_system/environments/env_package/alfworld/envs.py','agent_system/environments/prompts/alfworld.py','launchers/local_train/run_alfworld_4b_sft005.sh']
    hashes={f:hashlib.sha256((runtime/f).read_bytes()).hexdigest() for f in files}
    snapshot=ROOT/'local_assets/run_sources'/name
    for relative in files:
        dest=snapshot/relative;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(runtime/relative,dest)
    write_json(snapshot/'sha256.json',hashes);write_json(stage/'runtime-hashes.json',hashes);record['source_snapshot']=str(snapshot)
    out.mkdir(parents=True);(out/'console.log').touch();write_json(stage/'experiment.json',record);write_json(out/'experiment.json',record)
    for file in ('config-differences.json','config-equivalence-check.json','preserved-sft03-checkpoint.json','source-equivalence.json'):
        shutil.copy2(stage/file,out/file)
    with (ASSETS/'training/attempts.jsonl').open('a') as handle:handle.write(json.dumps(json.loads(POINTER.read_text()))+'\n')
    write_json(POINTER,record)
    subprocess.run([sys.executable,str(ROOT/'launchers/local_train/publish_project_run.py')],cwd=ROOT,check=True)
    subprocess.run(['tmux','new-session','-d','-s',record['session'],'-c',str(runtime),'bash --noprofile --norc -i'],check=True)
    command=shlex.join([sys.executable,'-u',str(Path(__file__).resolve()),'--train'])+' > '+shlex.quote(str(out/'console.log'))+' 2>&1; code=$?; printf "%s\\n" "$code" > '+shlex.quote(str(out/'launcher.exit'))
    subprocess.run(['tmux','send-keys','-t',record['session'],'-l',command],check=True);subprocess.run(['tmux','send-keys','-t',record['session'],'Enter'],check=True)
    for tag,script in [('memory','supervise_9b_first_five.py'),('status','watch_run_status.py'),('sync','watch_swanlab_sync.py'),('finalize','finalize_swanlab_on_exit.py')]:
        cmd='source launchers/reskill_local_env.sh && '+shlex.join([sys.executable,'-u',str(ROOT/'launchers/local_train'/script)])+' > '+shlex.quote(str(out/(tag+'-watch.log')))+' 2>&1'
        subprocess.run(['tmux','new-session','-d','-s',record['session']+'-'+tag,'-c',str(ROOT),cmd],check=True)
    status={'stage':'started_verification_pending','name':name,'sft_coef':.05};write_json(stage/'startup-status.json',status);print(json.dumps(status),flush=True)
    last=-1;cloud=None
    for _ in range(7200):
        assert not (out/'launcher.exit').exists(),'Sensitivity run exited; inspect console'
        current=json.loads(POINTER.read_text());assert current['name']==name
        text=(out/'console.log').read_text(errors='replace');urls=re.findall(r'https://wandb.ai/[\w.-]+/[\w.-]+/runs/[\w-]+',text)
        steps=[int(x) for x in re.findall(r'\bstep:(\d+) -',text)];completed=max(steps,default=0);url=urls[-1] if urls else None
        if completed!=last or url!=cloud:
            status.update(stage='verifying_training',completed_steps=completed,wandb_url=url);write_json(stage/'startup-status.json',status);print(json.dumps(status),flush=True);last=completed;cloud=url
        if completed>=5 and current.get('first_five_verified'):
            coefficients=[float(v) for v in re.findall(r'actor/skill_refinement_sft_coef:([\d.]+)',text)];assert coefficients and all(abs(x-.05)<1e-8 for x in coefficients)
            status.update(stage='first_five_verified',observed_sft_coefficients=sorted(set(coefficients)));write_json(stage/'startup-status.json',status);write_json(out/'startup-verification.json',status);print(json.dumps(status),flush=True);return
        time.sleep(2)
    raise RuntimeError('Sensitivity startup verification timed out')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--train',action='store_true');args=parser.parse_args();setup=json.loads((ROOT/'local_assets/setup/latest-alfworld-4b-sft005.json').read_text())
    if args.train:train(setup)
    else:
        try:start(setup)
        except Exception as error:
            write_json(Path(setup['directory'])/'startup-error.json',{'error_type':type(error).__name__,'error':str(error),'time':time.time()});raise
