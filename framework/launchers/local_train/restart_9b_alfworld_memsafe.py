import datetime,json,subprocess,uuid
from pathlib import Path
root=Path(__file__).resolve().parents[2];assets=Path('/data/fd/donghaosen/Self-Distillation-AgentRL');training=assets/'training'
pointer=training/'current-run.json';old=json.loads(pointer.read_text())
assert old['model_size']=='9B' and old['method']=='reskill_grpo' and old['stage'] in {'stopped','failed','stopped_by_memory_guard'}
with (training/'attempts.jsonl').open('a') as f:f.write(json.dumps(old)+'\n')
suffix=uuid.uuid4().hex[:5];stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
name=f'reskill_grpo_qwen35_9b_alfworld_4gpu_180step_full140_kl_no_quality_memsafe_fresh_{stamp}_{suffix}'
session='reskill-9b-alfworld-'+suffix;out=training/'attempts'/name;out.mkdir(parents=True);(out/'console.log').touch()
r={**old,'name':name,'session':session,'attempt_directory':str(out),'console_log':str(out/'console.log'),
   'stage':'preparing','completed_steps':0,
   'gpu_memory_utilization':0.55,'ppo_max_token_len_per_gpu':4096,'max_actor_ckpts':1000,
   'training_launcher':'launchers/local_train/run_qwen35_9b_alfworld_full140_kl_memsafe.sh',
   'configuration_parent':old['name'],'restart_reason':'step18_actor_update_exceeded_130GiB_guard',
   'resume_step':0,'resume_mode':'disable'}
for k in list(r):
 if k.startswith('first_five'):r.pop(k)
for k in ['launcher_exit','last_status_update','project_run_directory','swanlab_url','wandb_url']:r.pop(k,None)
pointer.write_text(json.dumps(r,indent=2));(out/'experiment.json').write_text(json.dumps(r,indent=2))
with (training/'attempts.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
subprocess.run(['tmux','new-session','-d','-s',session,'-c',str(root),'bash --noprofile --norc -i'],check=True)
command='source launchers/reskill_local_env.sh; local_assets/conda/envs/agentrl-reskill/bin/python -u launchers/local_train/prepare_and_run_9b_alfworld.py > '+str(out/'console.log')+' 2>&1; code=$?; printf "%s\\n" "$code" > '+str(out/'launcher.exit')
subprocess.run(['tmux','send-keys','-t',session,'-l',command],check=True);subprocess.run(['tmux','send-keys','-t',session,'Enter'],check=True)
for tag,script in [('memory','supervise_9b_first_five.py'),('status','watch_run_status.py'),('swanlab','watch_swanlab_sync.py'),('finalize','finalize_swanlab_on_exit.py')]:
 cmd='source launchers/reskill_local_env.sh && local_assets/conda/envs/agentrl-reskill/bin/python -u launchers/local_train/'+script+' > '+str(out/(tag+'-watch.log'))+' 2>&1'
 subprocess.run(['tmux','new-session','-d','-s',f'9b-{tag}-{suffix}','-c',str(root),cmd],check=True)
print(json.dumps({'name':name,'session':session,'output':str(out)},indent=2))
