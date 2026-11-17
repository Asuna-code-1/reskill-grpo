"""Check the existing local WebShop simulator and index without starting training."""
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from agent_system.environments.env_package.webshop.envs import WebshopWorker
setup=json.loads((ROOT/'local_assets/setup/latest-webshop-9b-handoff.json').read_text());stage=Path(setup['plan']).parent
worker=WebshopWorker(0,{'observation_mode':'text','num_products':1000,'goal_catalog_seed':0})
try:
    server=worker.env.unwrapped.server
    assert len(server.all_products)==int(server.search_engine.num_docs)==1000
    obs,info=worker.reset(0);assert obs and info['webshop_goal_id']==0
    search,_,_,info=worker.step('search[shirt]');assert search
    obs2,info2=worker.reset(500);assert obs2 and info2['webshop_goal_id']==500
    result={'passed':True,'product_count':len(server.all_products),'indexed_products':int(server.search_engine.num_docs),'goal_count':len(server.goals),'reset_goal_0':True,'reset_goal_500':True,'native_search':True,'training_started':False}
    (stage/'webshop-native-preflight.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
finally:worker.close()
