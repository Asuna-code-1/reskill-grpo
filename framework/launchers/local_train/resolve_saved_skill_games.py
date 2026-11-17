import copy,json
from pathlib import Path
from agent_system.environments.env_package.alfworld.envs import AlfworldWorker,load_config_file,get_environment
root=Path(__file__).resolve().parents[2]
p=Path('/data/fd/donghaosen/Self-Distillation-AgentRL/data/saved_skill_replay/three_conditions_14bcd_20261112')
cases=[json.loads(l) for l in (p/'cases.jsonl').open()]
cfg=load_config_file(str(root/'agent_system/environments/env_package/alfworld/configs/config_tw.yaml'))
base=get_environment(cfg['env']['type'])(cfg,train_eval='train');count=0
for group in range(16):
 w=AlfworldWorker(cfg,group,copy.copy(base))
 try:
  for step in range(5,101,5):
   w.env.skip(4);obs,info=w.reset()
   rows=[c for c in cases if c['source_step']==step and c.get('group_index')==group]
   assert len(rows)==2
   for c in rows:
    assert all(anchor==obs[0] for anchor in c['original_observations']), (step,group,'observation mismatch')
    assert obs[0].split('Your task is to: ',1)[-1].strip()==c['task']
    c.update(gamefile=info['extra.gamefile'][0],task_instance_resolved=True,
             resolution='native_seeded_iterator_and_exact_observation')
   count+=1
  print('Resolved group',group,'total paired tasks',count,flush=True)
 finally:w.env.close()
with (p/'resolved-cases.jsonl').open('x') as f:
 for c in cases:f.write(json.dumps(c,ensure_ascii=False)+'\n')
(p/'resolution-report.json').write_text(json.dumps({'matched_training_pairs':count,'all_task_instances_resolved':all(c['task_instance_resolved'] for c in cases)},indent=2))
print('ALL_GAMES_RESOLVED',flush=True)
