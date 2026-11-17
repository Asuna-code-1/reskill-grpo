"""Start the verified native SearchQA/ReSkill recipe in an isolated tmux run."""
import datetime
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import uuid

root=Path(__file__).resolve().parents[2]
assets=Path('/data/fd/donghaosen/Self-Distillation-AgentRL')
training=assets/'training'
preflight=Path(sys.argv[1])
checks=json.loads(preflight.read_text())
assert checks['checks_passed'] and checks['http_retrieval_verified']
assert checks['native_reset_step_verified'] and checks['local_gateway_authorized']
previous=json.loads((training/'current-run.json').read_text())
assert not checks.get('reuse_verified_baseline'), 'Fresh runs require a new step-0 evaluation; baseline reuse is disabled'
assert (Path(previous['attempt_directory'])/'launcher.exit').exists(), 'Previous training is active'
for name,value in checks['source_hashes'].items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==value, name
gpu=subprocess.run(['nvidia-smi','--query-gpu=index,memory.used','--format=csv,noheader,nounits'],
                   text=True,capture_output=True,check=True)
memory={int(line.split(',')[0]):float(line.split(',')[1])/1024 for line in gpu.stdout.splitlines()}
assert all(memory[i]<5 for i in range(4)), 'Unexpected GPU workers remain; the small E5 encoder is allowed'
name=('reskill_grpo_qwen35_4b_searchqa_4gpu_180step_kl_no_quality_fresh_swanlab_'+
      datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:5])
suffix=name.rsplit('_',1)[1]
session='reskill-qwen35-4b-searchqa-'+suffix
directory=training/'attempts'/name
directory.mkdir(parents=True)
record={'name':name,'session':session,'attempt_directory':str(directory),
        'console_log':str(directory/'console.log'),'stage':'starting','gpus':[0,1,2,3],
        'task':'searchQA','env_name':'search','model_size':'4B',
        'model_path':str(assets/'models/Qwen3.5-4B'),'total_training_steps':180,'completed_steps':0,
        'save_freq':50,'test_freq':5,'max_actor_ckpts':4,'use_kl_loss':True,'kl_loss_coef':.01,
        'use_kl_in_reward':False,'rewrite_quality_enabled':False,'lambda_skill':.1,'group_size':8,
        'resume_mode':'disable','resume_step':0,'resume_from_path':None,'starting_global_step':0,
        'fresh_base_model':True,'optimizer_state':'new','logging_backend':'swanlab',
        'val_before_train':True,'baseline_policy':'fresh_evaluation_at_step_zero',
        'require_changed_rewrite':False,'reject_copied_execution_answer':False,'reject_scripted_answer_policy':False,'configuration_parent':previous['name'],
        'prompt_variant':'searchqa_alfworld_informed_procedural_v7_prompt_only',
        'no_pre_supplied_solution_steps':True,'sft_budget_matches_student':True,
        'rewrite_evidence_policy':'adaptive_all_documents_all_actions_same_context_budget',
        'skill_advice_policy':'brief_procedural_guidance','sft_filter_policy':'format_success_budget_only','gpu_memory_utilization':.71,
        'ppo_max_token_len_per_gpu':20480,'forward_max_token_len_per_gpu':131072,
        'optimizer_offload':True,'free_cache_engine':True,'fail_on_nonfinite_gradient':False,
        'max_consecutive_nonfinite':3,'coordinated_finite_check':True,'stable_ppo_ratio':True,
        'stable_kl_exponent':True,'response_mask_from_engine_lengths':True,'tokenizer_eos_metadata':True,
        'audit_skills':True,'save_validation_skills':True,'validation_size':3125,
        'validation_batch_size':128,'train_dataset_size':checks['train_tasks'],
        'max_env_steps':4,'max_prompt_length':4096,
        'retriever_url':'http://127.0.0.1:19080/retrieve','retriever_gpu':0,'faiss_gpu':False,
        'local_gateway_authorized':True,'native_reward':'exact match: 0 or 1',
        'retriever_record':str(training/'retrievers/current-searchqa.json')}
snapshot=root/'local_assets/run_sources'/name
for relative in checks['source_hashes']:
    target=snapshot/relative
    target.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(root/relative,target)
(snapshot/'sha256.json').write_text(json.dumps(checks['source_hashes'],indent=2)+'\n')
record['source_snapshot']=str(snapshot)
shutil.copy2(preflight,directory/'preflight.json')
shutil.copy2(preflight.parent/'prompts.json',directory/'skill-prompts.json')
shutil.copy2(preflight.parent/'disjoint-split.json',directory/'dataset-split.json')
with (training/'attempts.jsonl').open('a') as handle:handle.write(json.dumps(previous)+'\n')
(training/'current-run.json').write_text(json.dumps(record,indent=2)+'\n')
command=('export EXPERIMENT_NAME='+shlex.quote(name)+'; export VAL_BEFORE_TRAIN=true'+'; bash launchers/local_train/run_qwen35_4b_search_4gpu.sh > '+
         shlex.quote(str(directory/'console.log'))+' 2>&1; code=$?; printf "%s\\n" "$code" > '+
         shlex.quote(str(directory/'launcher.exit')))
subprocess.run(['tmux','new-session','-d','-s',session,'-c',str(root),'bash --noprofile --norc -i'],check=True)
subprocess.run(['tmux','send-keys','-t',session,'-l',command],check=True)
subprocess.run(['tmux','send-keys','-t',session,'Enter'],check=True)
subprocess.run([sys.executable,str(root/'launchers/local_train/publish_project_run.py')],check=True)
for label,script,log in [('supervise','supervise_9b_first_five.py','supervision.log'),
                         ('swanlab-sync','watch_swanlab_sync.py','swanlab-watch.log'),
                         ('finalize','finalize_swanlab_on_exit.py','cloud-finalize.log'),
                         ('status','watch_run_status.py','status-watch.log')]:
    command=('local_assets/conda/envs/agentrl-reskill/bin/python -u launchers/local_train/'+script+' > '+
             shlex.quote(str(directory/log))+' 2>&1')
    subprocess.run(['tmux','new-session','-d','-s',f'sdar-searchqa-{label}-{suffix}',
                    '-c',str(root),command],check=True)
with (training/'attempts.jsonl').open('a') as handle:handle.write(json.dumps(record)+'\n')
print(json.dumps(record,indent=2))
