"""Replay archived actions in CPU simulators; no model, training, or oracle calls."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import uuid

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
stage=Path(json.loads((ROOT/'local_assets/setup/latest-scienceworld-chain-audit.json').read_text())['directory'])
auth=ROOT/'local_assets/setup/reskill-scienceworld-20261105T020133Z/authorization.json'
assert json.loads(auth.read_text())['local_gateway_authorized']
import scienceworld.scienceworld as native_module
# Retain simulator temporary artifacts to honor the shared machine's no-delete rule.
class RetainedDirectory:
    def __init__(self,*args,**kwargs):
        self.name=str(stage/'retained-native-temp'/uuid.uuid4().hex);Path(self.name).mkdir(parents=True)
    def cleanup(self):pass
    def __enter__(self):return self.name
    def __exit__(self,*args):pass
native_module.tempfile.TemporaryDirectory=RetainedDirectory
spec=importlib.util.spec_from_file_location('scienceworld_native_replay',ROOT/'agent_system/environments/env_package/scienceworld/envs.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
from agent_system.scienceworld_protocol import verify_simulator_catalog
cases=json.loads((stage/'native-replay-input.json').read_text());reports=[]
for case in cases:
    worker=module.ScienceWorldWorker(20,'score')
    result={'task_id':case['task']['item_id'],'category':case['category'],'label':case['label'],'expected_final_score':case['expected_final_score'],'expected_total_reward':case['expected_total_reward'],'steps':[]}
    try:
        obs,info=worker.reset(case['task']);verify_simulator_catalog(worker.env)
        result['task_description_matches']=info['task_description']==case['task_description']
        gateway=worker.env._gateway
        result['java_gateway_address']=gateway.java_gateway_server.getAddress().getHostAddress()
        assert result['java_gateway_address'] in ('127.0.0.1','::1')
        total=0.
        for turn in case['trace']:
            obs,reward,done,info=worker.step(turn['response']);total+=reward
            result['steps'].append({'action':module.scienceworld_projection(turn['response'])[0],'expected_score':turn['native_score'],'score':info['task_score'],'score_matches':abs(info['task_score']-turn['native_score'])<1e-6,'reward':reward,'done':done,'observation':obs[:700]})
            if done:break
        result.update(final_score=worker.score,total_reward=total,final_score_matches=abs(worker.score-case['expected_final_score'])<1e-6,all_step_scores_match=all(x['score_matches'] for x in result['steps']))
    except Exception as error:
        result['error']=type(error).__name__+': '+str(error)
    finally:
        worker.close()
    reports.append(result);(stage/'native-replay-results.json').write_text(json.dumps(reports,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='steps'}),flush=True)
print('Native CPU replay completed; all diagnostic artifacts retained.',flush=True)
