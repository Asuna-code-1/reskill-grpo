"""Verify ALFWorld step 100 is fully saved, then launch fresh ScienceWorld 9B.

Runs in tmux. Never deletes artifacts or signals unrelated jobs.
"""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

from handoff_alfworld_full140 import (
    ROOT, ASSETS, POINTER, checkpoint_ready, process_info, stop_owned_run, write_json,
)

LAUNCHER = 'launchers/local_train/run_qwen35_9b_scienceworld_4gpu.sh'
AUTHORIZATION = ROOT / 'local_assets/setup/reskill-scienceworld-20261105T020133Z/authorization.json'


def verify_sources(plan):
    for relative, expected in plan['source_hashes'].items():
        assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == expected, 'Source changed: ' + relative


def run_training(plan_path):
    plan = json.loads(plan_path.read_text())
    verify_sources(plan)
    env = dict(os.environ)
    env.update(EXPERIMENT_NAME=plan['next_run']['name'], WANDB_MODE='online',
               WANDB_RUN_ID=plan['next_run']['wandb_run_id'], WANDB_RESUME='never')
    if not env.get('WANDB_API_KEY'):
        match = re.search(r'wandb_v1_[A-Za-z0-9_-]+', (ROOT.parent / 'AGENTS.md').read_text())
        assert match, 'Missing W&B credential'
        env['WANDB_API_KEY'] = match[0]
    os.execve('/bin/bash', ['bash', str(ROOT / LAUNCHER)], env)


def start_next(plan, plan_path):
    old, new = plan['run'], plan['next_run']
    assert json.loads(POINTER.read_text())['name'] == old['name']
    assert (Path(old['attempt_directory']) / 'launcher.exit').exists()
    # Do not start another job if detached workers still occupy these GPUs.
    for _ in range(60):
        result = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used',
                                         '--format=csv,noheader,nounits'], text=True)
        memory = {int(row.split(',')[0]):float(row.split(',')[1]) for row in result.splitlines()}
        if all(memory[index] < 5120 for index in new['gpus']):
            break
        time.sleep(2)
    else:
        raise RuntimeError('Requested GPUs remain occupied; no new training started')
    directory = Path(new['attempt_directory'])
    directory.mkdir(parents=True, exist_ok=False)
    (directory / 'console.log').touch()
    write_json(directory / 'experiment.json', new)
    with (ASSETS / 'training/attempts.jsonl').open('a') as handle:
        handle.write(json.dumps(json.loads(POINTER.read_text())) + '\n')
    write_json(POINTER, new)
    subprocess.run([sys.executable, str(ROOT/'launchers/local_train/publish_project_run.py')], check=True, cwd=ROOT)
    subprocess.run(['tmux', 'new-session', '-d', '-s', new['session'], '-c', str(ROOT),
                    'bash --noprofile --norc -i'], check=True)
    command = (shlex.join([sys.executable, '-u', str(Path(__file__).resolve()), str(plan_path), '--train'])
               + ' > ' + shlex.quote(str(directory/'console.log'))
               + ' 2>&1; code=$?; printf "%s\\n" "$code" > ' + shlex.quote(str(directory/'launcher.exit')))
    subprocess.run(['tmux', 'send-keys', '-t', new['session'], '-l', command], check=True)
    subprocess.run(['tmux', 'send-keys', '-t', new['session'], 'Enter'], check=True)
    for label, script in [('memory', 'supervise_9b_first_five.py'), ('status', 'watch_run_status.py'),
                          ('sync', 'watch_swanlab_sync.py'), ('finalize', 'finalize_swanlab_on_exit.py')]:
        cmd = (shlex.join([sys.executable, '-u', str(ROOT/'launchers/local_train'/script)])
               + ' > ' + shlex.quote(str(directory/(label+'-watch.log'))) + ' 2>&1')
        subprocess.run(['tmux', 'new-session', '-d', '-s', new['session']+'-'+label,
                        '-c', str(ROOT), cmd], check=True)


def controller(plan_path):
    plan = json.loads(plan_path.read_text())
    stage = plan_path.parent
    lock = (stage/'controller.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert not (stage/'handoff-claimed.json').exists(), 'Handoff already claimed'
    assert json.loads(AUTHORIZATION.read_text())['local_gateway_authorized']
    assert plan['preflight_passed']
    record, target = plan['run'], plan['target_step']

    def status(value, **fields):
        plan.update(status=value, updated_at=time.time(), **fields)
        write_json(plan_path, plan)
        print(json.dumps({'status':value, **fields}), flush=True)

    verify_sources(plan)
    last = None
    while True:
        current = json.loads(POINTER.read_text())
        assert current['name'] == record['name'], 'Current experiment changed; refusing handoff'
        ready = checkpoint_ready(record, target)
        if ready:
            break
        assert not (Path(record['attempt_directory'])/'launcher.exit').exists(), 'Current experiment exited before complete step 100'
        assert current.get('completed_steps', 0) <= target, 'Target checkpoint was missed; inspect before stopping'
        if current.get('completed_steps') != last:
            last = current.get('completed_steps')
            status('waiting_for_step_100_checkpoint', completed_steps=last)
        time.sleep(2)
    verify_sources(plan)
    with (stage/'handoff-claimed.json').open('x') as handle:
        json.dump({'step':target, 'time':time.time()}, handle)
    write_json(stage/'checkpoint-verification.json', ready)
    status('checkpoint_verified_stopping_alfworld', checkpoint=ready['checkpoint'])
    stop_owned_run(record, plan['pane_identity'], stage)
    status('alfworld_stopped_after_step_100')
    time.sleep(17)  # Let the existing metadata watcher finish before replacing its pointer.
    start_next(plan, plan_path)
    status('scienceworld_9b_started', next_run_name=plan['next_run']['name'])
    # Finish the previous cloud run after its finalizer, without blocking new training.
    try:
        from stop_at_step_then_restart import finish_cloud
        status('scienceworld_9b_started', previous_cloud_finished=finish_cloud(record, target))
    except Exception as error:
        print('Previous cloud completion pending: '+type(error).__name__, flush=True)
    cloud_reported = False
    for _ in range(3600):
        new = json.loads(POINTER.read_text())
        assert new['name'] == plan['next_run']['name'], 'New experiment changed'
        console = Path(new['console_log']).read_text(errors='replace')
        urls = re.findall(r'https://wandb.ai/[\w.-]+/[\w.-]+/runs/[\w-]+', console)
        assert not (Path(new['attempt_directory'])/'launcher.exit').exists(), 'ScienceWorld training stopped; inspect console and memory logs'
        if urls and not cloud_reported:
            status('scienceworld_cloud_initialized', wandb_url=urls[-1], new_session=new['session'])
            cloud_reported = True
        if urls and new.get('completed_steps', 0) >= 10 and new.get('first_five_verified'):
            status('startup_verified_through_10_steps', wandb_url=urls[-1], verified_steps=new['completed_steps'])
            return
        time.sleep(2)
    status('startup_verification_timed_out')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('plan', type=Path)
    parser.add_argument('--train', action='store_true')
    args = parser.parse_args()
    if args.train:
        run_training(args.plan)
    else:
        try:
            controller(args.plan)
        except Exception as error:
            plan = json.loads(args.plan.read_text())
            plan.update(status='failed', error_type=type(error).__name__, error=str(error), updated_at=time.time())
            write_json(args.plan, plan)
            raise
