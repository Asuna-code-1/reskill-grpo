"""Prepare text transport rows and audit the native, complete valid_seen pool.

ALFWorld tasks and rewards come from TextWorld. The parquet rows only set the
modality and episode count, as in examples/data_preprocess/prepare.py.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import yaml


def prepare(output_dir):
    root = Path(__file__).resolve().parents[2]
    assets = Path('/data/fd/donghaosen/Self-Distillation-AgentRL')
    native_config = yaml.safe_load((root / 'agent_system/environments/env_package/alfworld/configs/config_tw.yaml').read_text())
    types = {1: 'pick_and_place_simple', 2: 'look_at_obj_in_light',
             3: 'pick_clean_then_place_in_recep', 4: 'pick_heat_then_place_in_recep',
             5: 'pick_cool_then_place_in_recep', 6: 'pick_two_obj_and_place'}
    allowed = {types[index] for index in native_config['env']['task_types']}
    catalog = []
    for parent, dirs, files in os.walk(assets / 'data/alfworld/json_2.1.1/valid_seen', topdown=False):
        if 'traj_data.json' not in files or 'movable' in parent or 'Sliced' in parent:
            continue
        parent = Path(parent)
        if json.loads((parent / 'traj_data.json').read_text())['task_type'] not in allowed:
            continue
        game = parent / 'game.tw-pddl'
        if not game.is_file():
            continue
        content = game.read_bytes()
        if json.loads(content).get('solvable'):
            catalog.append({'gamefile': str(game), 'sha256': hashlib.sha256(content).hexdigest()})
    catalog.sort(key=lambda item: item['gamefile'])
    assert len(catalog) == 140 and len({item['gamefile'] for item in catalog}) == 140
    source = assets / 'data/verl-agent/text/test.parquet'
    train = assets / 'data/verl-agent/text/train.parquet'
    original_train_hash = hashlib.sha256(train.read_bytes()).hexdigest()
    table = pq.read_table(source)
    rows = table.to_pylist()
    assert rows and all(row['data_source'] == 'text' and
                        row['prompt'] == [{'role': 'user', 'content': ''}] for row in rows)
    # Retain the original schema and existing transport rows. These placeholders
    # never select the game: strict evaluation pins worker i to catalog[i].
    expanded = [copy.deepcopy(rows[index % len(rows)]) for index in range(140)]
    for index, row in enumerate(expanded):
        row['extra_info'] = {'split': 'test', 'index': index}
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / 'test.parquet'
    if destination.exists():
        assert pq.read_table(destination).to_pylist() == expanded, 'Refusing to overwrite a different validation dataset'
    else:
        pq.write_table(pa.Table.from_pylist(expanded, schema=table.schema), destination)
    assert pq.read_metadata(destination).num_rows == 140
    assert hashlib.sha256(train.read_bytes()).hexdigest() == original_train_hash
    manifest = {'split': 'valid_seen', 'episodes': 140, 'unique_instances': 140,
                'selection': 'ALFWORLD_STRICT_EVAL=1; sorted native game pool, one fixed game per worker',
                'games': catalog, 'parquet': str(destination), 'transport_rows_only': True,
                'source_parquet': str(source), 'training_parquet_unchanged_sha256': original_train_hash}
    manifest_path = output_dir / 'validation-manifest.json'
    if manifest_path.exists():
        assert json.loads(manifest_path.read_text()) == manifest
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({'validation_parquet': str(destination), 'manifest': str(manifest_path),
                      'episodes': 140, 'unique_native_games': 140}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', type=Path,
                        default=Path('/data/fd/donghaosen/Self-Distillation-AgentRL/data/verl-agent/alfworld_fixed_valid_seen_140'))
    prepare(parser.parse_args().output_dir)
