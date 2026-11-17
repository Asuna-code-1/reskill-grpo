import json,copy
from pathlib import Path
from agent_system.environments.env_package.alfworld.envs import AlfworldWorker,load_config_file,get_environment
root=Path(__file__).resolve().parents[2]
cfg=load_config_file(str(root/'agent_system/environments/env_package/alfworld/configs/config_tw.yaml'))
b=get_environment(cfg['env']['type'])(cfg,train_eval='train')
w=AlfworldWorker(cfg,0,copy.copy(b))
files=[next(w.env._gamefiles_iterator) for _ in range(8)];w.env.close()
src=Path('/data/fd/donghaosen/Self-Distillation-AgentRL/training/checkpoints/reskill_grpo/alfworld/reskill_grpo_qwen35_4b_alfworld_4gpu_180step_kl_no_quality_fresh_kl_eos_fixed_swanlab_20261103T032858Z_14bcd')
a=json.loads((src/'skill_refinement/step-5.jsonl').read_text().splitlines()[0])['groups'][0]['trajectories'][0]['steps'][0]['observation']
for i,path in enumerate(files):
 w=AlfworldWorker(cfg,0,copy.copy(b),path)
 try:
  obs,info=w.reset();print(json.dumps({'iterator_index':i,'match':obs[0]==a,'task':obs[0].split('Your task is to: ')[-1],'gamefile':path}),flush=True)
 finally:w.env.close()
