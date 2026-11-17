"""Launch the authorized 4B run after checks, retaining all earlier attempts."""
import datetime,json,shlex,subprocess,sys,uuid
from pathlib import Path
root=Path(__file__).resolve().parents[2];assets=Path('/data/fd/donghaosen/Self-Distillation-AgentRL');training=assets/'training'
previous_run=json.loads((training/'current-run.json').read_text())
old_name=previous_run['name']
number=int(sys.argv[1]);status=Path(sys.argv[2]);assert status.read_text().strip()=='0','Preflight did not pass'
name='reskill_grpo_qwen35_4b_webshop_4gpu_180step_kl_no_quality_fresh_kl_eos_fixed_swanlab_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:5]
d=training/'attempts'/name;d.mkdir(parents=True);session=f'reskill-qwen35-4b-webshop-a{number:02d}'
r={'name':name,'session':session,'attempt_directory':str(d),'console_log':str(d/'console.log'),'stage':'starting','gpus':[0,1,2,3],
   'task':'webshop','model_size':'4B','model_path':str(assets/'models/Qwen3.5-4B'),'total_training_steps':180,'save_freq':50,'test_freq':5,'max_actor_ckpts':4,
   'use_kl_loss':True,'kl_loss_coef':.01,'use_kl_in_reward':False,'rewrite_quality_enabled':False,'lambda_skill':.1,'group_size':8,'resume_mode':'disable','resume_step':0,'resume_from_path':None,'configuration_parent':old_name,
   'logging_backend':'swanlab','gpu_memory_utilization':.71,'ppo_max_token_len_per_gpu':20480,'forward_max_token_len_per_gpu':131072,
   'optimizer_offload':True,'free_cache_engine':True,'fail_on_nonfinite_gradient':False,'max_consecutive_nonfinite':3,
   'coordinated_finite_check':True,'stable_ppo_ratio':True,'audit_skills':True,'save_validation_skills':True,'validation_size':128,'completed_steps':0}
# Archive the exact training sources before any new worker imports them.
import hashlib,shutil
snapshot=root/'local_assets/run_sources'/name
files=['verl/trainer/ppo/reskill_grpo.py','verl/trainer/ppo/core_algos.py',
       'verl/trainer/ppo/ray_trainer.py','verl/workers/actor/dp_actor.py',
       'verl/utils/numerics.py','verl/trainer/config/ppo_trainer.yaml',
       'launchers/local_train/run_qwen35_4b_webshop_4gpu.sh',
       'launchers/local_train/start_webshop_4b_attempt.py',
       'launchers/run_skill_method_1gpu.sh','launchers/reskill_recipe.py',
       'tests/test_reskill_grpo.py','tests/test_numerics_stability.py',
       'tests/test_kl_eos_stability.py','verl/utils/torch_functional.py',
       'verl/workers/fsdp_workers.py','verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py',
       'launchers/local_train/supervise_9b_first_five.py','launchers/local_train/watch_run_status.py',
       'agent_system/environments/env_manager.py','agent_system/environments/env_package/webshop/envs.py',
       'agent_system/environments/env_package/webshop/projection.py','agent_system/environments/prompts/webshop.py',
       'agent_system/multi_turn_rollout/rollout_loop.py','launchers/train_reskill_webshop.sh','tests/test_reskill_webshop.py']
hashes={}
for relative in files:
 target=snapshot/relative;target.parent.mkdir(parents=True,exist_ok=True)
 shutil.copy2(root/relative,target);hashes[relative]=hashlib.sha256(target.read_bytes()).hexdigest()
(snapshot/'sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
r['source_snapshot']=str(snapshot)
r['prompt_variant']='webshop_v10_native_affordances_task_draft_failure_contrast_prompt_only'
r['require_changed_rewrite']=False
r['webshop_num_products']=1000
r['webshop_search_index']='indexes_1k'
r['fresh_base_model']=True
r['stable_kl_exponent']=True
r['response_mask_from_engine_lengths']=True
r['tokenizer_eos_metadata']=True
r['optimizer_state']='new'
r['starting_global_step']=0
r['max_env_steps']=15
r['max_prompt_length']=4096
r['webshop_use_small']=True
r['webshop_goal_catalog_seed']=0
r['validation_goal_range']=[0,500]
r['training_goal_range']=[500,6910]
r['fixed_validation_goals']=True
r['skill_parser_literal_angle_brackets']=True
r['webshop_rewrite_feedback']='native_page_anchor_complete_action_sequence'
r['method_reference']='reskill_grpo_qwen35_4b_alfworld_4gpu_180step_kl_no_quality_fresh_kl_eos_fixed_swanlab_20261103T032858Z_14bcd'
r['worker_python']=str(root/'local_assets/conda/envs/agentrl-webshop/bin/python')
pointer=training/'current-run.json'
if pointer.exists():
 with (training/'attempts.jsonl').open('a') as f:f.write(json.dumps(json.loads(pointer.read_text()))+'\n')
pointer.write_text(json.dumps(r,indent=2)+'\n')
cmd='export EXPERIMENT_NAME='+shlex.quote(name)+'; bash launchers/local_train/run_qwen35_4b_webshop_4gpu.sh > '+shlex.quote(str(d/'console.log'))+' 2>&1; code=$?; printf "%s\\n" "$code" > '+shlex.quote(str(d/'launcher.exit'))
subprocess.run(['tmux','new-session','-d','-s',session,'-c',str(root),'bash --noprofile --norc -i'],check=True)
subprocess.run(['tmux','send-keys','-t',session,'-l',cmd],check=True);subprocess.run(['tmux','send-keys','-t',session,'Enter'],check=True)
subprocess.run([sys.executable,str(root/'launchers/local_train/publish_project_run.py')],check=True)
for suffix,script,log in [('supervise','supervise_9b_first_five.py','supervision.log'),('swanlab-sync','watch_swanlab_sync.py','swanlab-watch.log'),('finalize','finalize_swanlab_on_exit.py','cloud-finalize.log'),('status','watch_run_status.py','status-watch.log')]:
 command='local_assets/conda/envs/agentrl-reskill/bin/python -u launchers/local_train/'+script+' > '+shlex.quote(str(d/log))+' 2>&1'
 subprocess.run(['tmux','new-session','-d','-s',f'sdar-4b-webshop-{suffix}-a{number:02d}','-c',str(root),command],check=True)
with (training/'attempts.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
print(json.dumps(r,indent=2))
