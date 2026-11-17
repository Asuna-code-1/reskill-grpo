"""Audit three archived skill conditions without generating or modifying skills."""
import hashlib
import json
from pathlib import Path

ROOT=Path('/data/fd/donghaosen/Self-Distillation-AgentRL')
RUN='reskill_grpo_qwen35_4b_alfworld_4gpu_180step_kl_no_quality_fresh_kl_eos_fixed_swanlab_20261103T032858Z_14bcd'
source=ROOT/'training/checkpoints/reskill_grpo/alfworld'/RUN
out=ROOT/'data/saved_skill_replay/three_conditions_14bcd_20261112'
out.mkdir(parents=True,exist_ok=True)
cases=[];summary=[];digests={}
for step in range(5,101,5):
    train=source/f'skill_refinement/step-{step}.jsonl'
    valid=source/f'validation_skills/step-{step}.jsonl'
    for path in [train,valid]:
        digests[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
    batches=[json.loads(line) for line in train.open() if line.strip()]
    if len(batches)!=1:raise ValueError(f'Ambiguous retry batches: {train}')
    groups=batches[0]['groups']
    for group in groups:
        traces=group['trajectories']
        anchors=[t['steps'][0]['observation'] if t['steps'] else None for t in traces]
        for condition,field in [('initial','initial_skill'),('refined','refined_skill')]:
            cases.append(dict(source_step=step,condition=condition,task=group['task'],
                              group_index=group['group_index'],skill=group.get(field),
                              source_file=str(train),
                              original_observations=anchors,
                              gamefile=None,task_instance_resolved=False,
                              paired_case=f'{step}:train:{group["group_index"]}'))
    rows=[json.loads(line) for line in valid.open() if line.strip()]
    for index,row in enumerate(rows):
        if not Path(row['gamefile']).is_file():raise FileNotFoundError(row['gamefile'])
        cases.append(dict(source_step=step,condition='validation',task=row['task'],
                          source_row=index,skill=row['skill'],source_file=str(valid),
                          gamefile=row['gamefile'],task_instance_resolved=True,
                          source_success=row['success'],
                          paired_case=f'{step}:validation:{index}'))
    summary.append(dict(step=step,initial=len(groups),refined=len(groups),validation=len(rows)))
report=dict(source_run=RUN,snapshots=summary,total_cases=len(cases),
            conditions=['initial','refined','validation'],source_sha256=digests,
            missing_refined=sum(c['skill'] is None for c in cases if c['condition']=='refined'),
            unresolved_training_cases=sum(not c['task_instance_resolved'] for c in cases),
            requirements=['Replay skill verbatim; no skill generation/rewrite or skill SFT.',
                          'Resolve training task instances from original observations before execution.',
                          'Pair initial/refined on identical tasks and decoding settings.',
                          'Validation skills come from a different task split; report separately.',
                          'Source snapshots end at 100; no invented snapshots after 100.'])
for name,content in [('cases.jsonl',''.join(json.dumps(c,ensure_ascii=False)+'\n' for c in cases)),
                     ('audit.json',json.dumps(report,ensure_ascii=False,indent=2)+'\n')]:
    with (out/name).open('x') as f:f.write(content)
print(json.dumps(dict(destination=str(out),total_cases=len(cases),missing_refined=report['missing_refined'],
                      unresolved_training_cases=report['unresolved_training_cases']),indent=2))
