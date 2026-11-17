"""Prepare original 9B assets, verify the recipe, then run the authorized fresh experiment."""
import hashlib,json,os,re,shutil,subprocess,sys
from pathlib import Path
root=Path(__file__).resolve().parents[2];assets=Path('/data/fd/donghaosen/Self-Distillation-AgentRL')
record=json.loads((assets/'training/current-run.json').read_text());out=Path(record['attempt_directory'])
source=root/'models/Qwen3.5-9B';target=assets/'models/Qwen3.5-9B';target.mkdir(parents=True,exist_ok=True)
manifest=json.loads((source/'local-download-manifest.json').read_text())
for name in manifest['files']:
 src,dst=source/name,target/name
 if not dst.exists():shutil.copy2(src,dst)
 if src.stat().st_size!=dst.stat().st_size:raise RuntimeError('Model file size mismatch: '+name)
for shard in manifest['weight_shards']:
 digest=hashlib.file_digest((target/shard['file']).open('rb'),'sha256').hexdigest() if hasattr(hashlib,'file_digest') else None
 if digest is None:
  h=hashlib.sha256()
  with (target/shard['file']).open('rb') as f:
   for block in iter(lambda:f.read(16*1024*1024),b''):h.update(block)
  digest=h.hexdigest()
 if digest!=shard['sha256']:raise RuntimeError('Model shard hash mismatch: '+shard['file'])
 print('Verified 9B shard',shard['file'],flush=True)
manifest.update(path=str(target),copied_from=str(source));(target/'local-download-manifest.json').write_text(json.dumps(manifest,indent=2))
subprocess.run([sys.executable,str(root/'launchers/local_train/prepare_alfworld_full_validation.py'),
 '--output-dir',str(assets/'data/verl-agent/alfworld_fixed_valid_seen_140')],check=True)
env=dict(os.environ,EXPERIMENT_NAME=record['name'],WANDB_MODE='online',WANDB_DIR=str(assets/'wandb'),
         WANDB_CACHE_DIR=str(assets/'cache/wandb'),WANDB_CONFIG_DIR=str(assets/'cache/wandb-config'))
if not env.get('WANDB_API_KEY'):
 m=re.search(r'wandb_v1_[A-Za-z0-9_-]+',(root.parent/'AGENTS.md').read_text())
 if not m:raise RuntimeError('Missing W&B credential')
 env['WANDB_API_KEY']=m.group()
env.pop('WANDB_RUN_ID',None);env.pop('WANDB_RESUME',None)
script=str(root/record.get('training_launcher','launchers/local_train/run_qwen35_9b_alfworld_full140_kl.sh'))
with (out/'resolved-config.yaml').open('w') as f:
 subprocess.run(['bash',script,'--cfg','job'],env=dict(env,EXPERIMENT_NAME=record['name']+'_configcheck'),stdout=f,check=True)
text=(out/'resolved-config.yaml').read_text()
# Inspect config content without credentials or importing the GPU trainer.
import yaml
start=text.find('data:\n')
config=yaml.safe_load(text[start:] if start>=0 else text)
assert config['actor_rollout_ref']['model']['path']==str(target)
assert config['algorithm']['reskill_grpo']['enable'] is True
assert config['algorithm']['reskill_grpo']['enable_rewrite'] is True
assert config['algorithm']['reskill_grpo']['rewrite_quality']['enable'] is False
assert config['data']['val_batch_size']==140
assert config['actor_rollout_ref']['actor']['use_kl_loss'] is True
assert config['algorithm']['reskill_grpo']['sft_coef']==0.1
assert config['actor_rollout_ref']['actor']['ppo_max_token_len_per_gpu']==record['ppo_max_token_len_per_gpu']
assert config['actor_rollout_ref']['rollout']['gpu_memory_utilization']==record['gpu_memory_utilization']
(out/'startup-config-verified.json').write_text(json.dumps({'verified':True,'model':str(target),'validation_size':140,
 'fresh_model':True,'kl_coef':0.01,'skill_sft_coef':0.1,'total_steps':180},indent=2))
print('9B model and fresh ReSkill-GRPO configuration verified. Starting training.',flush=True)
os.execve('/bin/bash',['bash',script],env)
