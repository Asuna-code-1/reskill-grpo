"""Gate full frozen replay on exact task resolution and a completed smoke run."""
import json,os,sys,time
from pathlib import Path
root=Path(__file__).resolve().parents[2]
assets=Path('/data/fd/donghaosen/Self-Distillation-AgentRL')
smoke=assets/'training/attempts/skill_quality_frozen4b_smoke_20261112'
data=assets/'data/saved_skill_replay/three_conditions_14bcd_20261112'
output=Path(sys.argv[1]);output.mkdir(parents=True,exist_ok=True)
(output/'stage.json').write_text(json.dumps({'stage':'waiting_for_task_resolution_and_smoke'}))
for attempt in range(90):
    stage=smoke/'stage.json'
    if stage.exists() and json.loads(stage.read_text())['stage']=='failed':
        raise RuntimeError('Smoke replay failed; full evaluation not launched')
    ready=(data/'resolution-report.json').exists() and stage.exists()
    if ready:
        resolution=json.loads((data/'resolution-report.json').read_text())
        assert resolution['all_task_instances_resolved'] and resolution['matched_training_pairs']==320
        assert json.loads(stage.read_text())['stage']=='completed'
        rows=[json.loads(l) for l in (smoke/'results-0.jsonl').open() if l.strip()]
        assert len(rows)==2 and all(r['status']=='completed' for r in rows)
        print('Preflight passed: 320 exact training instances resolved; paired smoke completed.',flush=True)
        break
    print('Waiting for verified task mapping; elapsed seconds',attempt*10,flush=True)
    time.sleep(10)
else:raise RuntimeError('Preflight timeout; evaluation not launched')
os.execv(sys.executable,[sys.executable,'-u',str(root/'launchers/local_train/run_saved_skill_quality.py'),
                        '--output',str(output),'--shards','4'])
