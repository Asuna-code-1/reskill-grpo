"""Prepare exact saved-skill replay cases without model inference or training."""
import argparse
import hashlib
import json
from pathlib import Path


def prepare(source, destination):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if not destination.is_relative_to(Path('/data/fd/donghaosen')):
        raise ValueError('Replay data must stay under /data/fd/donghaosen')
    destination.mkdir(parents=True, exist_ok=True)
    cases_path = destination / 'cases.jsonl'
    report_path = destination / 'source-audit.json'
    if cases_path.exists() or report_path.exists():
        raise FileExistsError('Refusing to overwrite an existing replay manifest')
    files = sorted(source.glob('step-*.jsonl'), key=lambda p: int(p.stem.split('-')[1]))
    cases, summaries = [], []
    for path in files:
        step = int(path.stem.split('-')[1])
        if step % 5:
            continue
        raw = path.read_bytes()
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
        for index, row in enumerate(rows):
            if row['step'] != step or row['phase'] != 'validation':
                raise ValueError(f'Unexpected source phase/step in {path}')
            game = Path(row['gamefile'])
            if not game.is_file():
                raise FileNotFoundError(game)
            skill = row['skill']
            if bool(skill) != bool(row['skill_valid']):
                raise ValueError(f'Skill validity mismatch in {path}:{index+1}')
            cases.append(dict(source_step=step, source_row=index,
                              source_file=str(path), gamefile=str(game),
                              task=row['task'], skill=skill,
                              skill_valid=row['skill_valid'],
                              source_success=row['success'],
                              source_reward=row['episode_reward'],
                              source_episode_steps=row['episode_steps']))
        summaries.append(dict(step=step, rows=len(rows),
                              unique_games=len({r['gamefile'] for r in rows}),
                              valid_skills=sum(bool(r['skill_valid']) for r in rows),
                              source_success_rate=sum(bool(r['success']) for r in rows)/len(rows),
                              sha256=hashlib.sha256(raw).hexdigest()))
    if not cases:
        raise ValueError('No saved validation cases')
    report = dict(source=str(source), total_cases=len(cases), snapshots=summaries,
                  rules=['Preserve every source row, including repeated task instances.',
                         'Use the saved skill field verbatim; empty skill means no guidance.',
                         'Do not generate, rewrite, select by outcome, or substitute skills.',
                         'Replay each skill on its recorded exact gamefile.',
                         'Original success rates are descriptive, not a controlled skill-quality comparison.',
                         'Snapshot task mixes vary; compare with a paired no-skill baseline for attribution.'])
    with cases_path.open('x') as handle:
        for case in cases:
            handle.write(json.dumps(case, ensure_ascii=False)+'\n')
    with report_path.open('x') as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print(json.dumps(dict(total_cases=len(cases), snapshots=len(summaries),
                          first_step=summaries[0]['step'], last_step=summaries[-1]['step'],
                          manifest=str(cases_path)), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--source', required=True)
    parser.add_argument('--destination', required=True)
    args = parser.parse_args()
    prepare(args.source, args.destination)
