"""Continuously mirror saved frozen-model replay results into the existing ALFWorld project."""
import json,os,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
ASSETS=Path('/data/fd/donghaosen/Self-Distillation-AgentRL')
os.environ.setdefault('SWANLAB_ROOT',str(ROOT/'local_assets/swanlab-config'))
os.environ.setdefault('SWANLAB_CONFIG_DIR',str(ROOT/'local_assets/swanlab-config'))
os.environ['SWANLAB_API_KEY']=(ROOT.parent/'.credentials/swanlab-20261031-4b.key').read_text().strip()
import swanlab
record=json.loads((ASSETS/'training/current-skill-quality.json').read_text())
destination=Path(record['directory'])
run=swanlab.init(project='agentic_alfworld',workspace='Dhs2004',experiment_name=record['name'],
                mode='cloud',logdir=str(ASSETS/'swanlab'/record['name']),
                config={**record,'experiment_kind':'frozen_4b_three_skill_quality',
                        'source_steps':list(range(5,101,5)),'num_parameter_updates':0})
metadata={'url':run.url,'run_id':run.id,'project':'agentic_alfworld','workspace':'Dhs2004'}
(destination/'swanlab-run.json').write_text(json.dumps(metadata,indent=2))
record['swanlab_url']=run.url
(ASSETS/'training/current-skill-quality.json').write_text(json.dumps(record,indent=2))
print(json.dumps(metadata),flush=True)

def read_results():
    rows=[]
    for shard in range(4):
        path=destination/f'results-{shard}.jsonl'
        if path.exists():
            rows.extend(json.loads(line) for line in path.open() if line.strip() and line.endswith('\n'))
    return rows

swanlab.log({'progress/attached_completed':sum(r['status']=='completed' for r in read_results())},step=0)
logged=set()
while True:
    rows=read_results()
    for step in range(5,101,5):
        if step in logged:continue
        batch=[r for r in rows if r['source_step']==step]
        if len(batch)!=160:break
        metrics={'source_step':step}
        for condition in ['initial','refined','validation']:
            valid=[r for r in batch if r['condition']==condition and r['status']=='completed']
            metrics[f'{condition}/success_rate']=sum(r['success'] for r in valid)/max(len(valid),1)
            metrics[f'{condition}/evaluated']=len(valid)
            metrics[f'{condition}/mean_episode_steps']=sum(r['episode_steps'] for r in valid)/max(len(valid),1)
            metrics[f'{condition}/skipped']=sum(r['condition']==condition and r['status']!='completed' for r in batch)
        pairs={}
        for r in batch:
            if r['condition'] in ['initial','refined'] and r['status']=='completed':
                pairs.setdefault(r['paired_case'],{})[r['condition']]=r['success']
        paired=[v for v in pairs.values() if len(v)==2]
        metrics['paired/refined_minus_initial']=sum(int(v['refined'])-int(v['initial']) for v in paired)/max(len(paired),1)
        metrics['paired/evaluated']=len(paired)
        swanlab.log(metrics,step=step);logged.add(step)
        with (destination/'swanlab-synced-metrics.jsonl').open('a') as f:f.write(json.dumps(metrics)+'\n')
        print('Synced source step',step,flush=True)
    state=destination/'stage.json'
    stage=json.loads(state.read_text()).get('stage') if state.exists() else None
    if stage in ['completed','failed']:
        swanlab.finish();break
    time.sleep(20)
