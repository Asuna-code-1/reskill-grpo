"""Complete one saved ALFWorld step, then start the authorized fresh GRPO run.

This controller runs in tmux, changes no training code, and never deletes artifacts.
"""
import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ASSETS = Path('/data/fd/donghaosen/Self-Distillation-AgentRL')
POINTER = ASSETS / 'training/current-run.json'


def write_json(path, value):
    pending = path.with_name(path.name + '.pending')
    pending.write_text(json.dumps(value, indent=2) + '\n')
    pending.replace(path)


def checkpoint_ready(record, target, checkpoint_root=None):
    """Require trainer completion, every rank, and full completed validation."""
    console = Path(record['console_log'])
    if not console.exists() or not re.search(r'\bstep:' + str(target) + r' -', console.read_text(errors='replace')):
        return None
    base = (Path(checkpoint_root) if checkpoint_root is not None else
            ASSETS / 'training/checkpoints' / record['method'] / record['task'] / record['name'])
    checkpoint = base / f'global_step_{target}'
    files = [checkpoint / 'data.pt'] + [
        checkpoint / 'actor' / f'{kind}_world_size_4_rank_{rank}.pt'
        for kind in ('model', 'optim', 'extra_state') for rank in range(4)]
    if not all(p.is_file() and p.stat().st_size > 0 for p in files):
        return None
    marker = base / 'latest_checkpointed_iteration.txt'
    if not marker.exists() or marker.read_text().strip() != str(target):
        return None
    validation = base / 'validation_skills' / f'step-{target}.jsonl'
    if not validation.is_file():
        return None
    try:
        with validation.open() as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
        manifest = json.loads(Path(record['validation_manifest']).read_text())
    except (json.JSONDecodeError, OSError):
        return None
    expected = [row['gamefile'] for row in manifest['games']]
    actual = [row.get('gamefile') for row in rows]
    if not (len(rows) == record['validation_size'] == len(set(expected)) == 140
            and actual == expected and all(row.get('step') == target for row in rows)):
        return None
    return {'checkpoint': str(checkpoint), 'files': {str(p.relative_to(checkpoint)): p.stat().st_size for p in files},
            'validation_file': str(validation), 'validation_instances': len(rows),
            'unique_validation_instances': len(set(actual)), 'step': target}


def process_info(pid):
    try:
        raw = Path('/proc', str(pid), 'stat').read_text()
        values = raw[raw.rfind(')') + 2:].split()
        return {'pid': int(pid), 'state': values[0], 'ppid': int(values[1]),
                'pgid': int(values[2]), 'start_ticks': int(values[19])}
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return None


def same_live_process(identity):
    actual = process_info(identity['pid'])
    return bool(actual and actual['state'] != 'Z' and actual['start_ticks'] == identity['start_ticks'])


def descendants(pane_pid, previous=()):
    processes = {int(p.name): process_info(int(p.name)) for p in Path('/proc').iterdir() if p.name.isdigit()}
    processes = {pid: item for pid, item in processes.items() if item}
    owned = {pane_pid} | {p['pid'] for p in previous if same_live_process(p)}
    while True:
        extra = {pid for pid, item in processes.items() if item['ppid'] in owned}
        if extra <= owned:
            break
        owned |= extra
    return [processes[pid] for pid in sorted(owned) if pid != pane_pid and pid in processes]


def send_command(session, command):
    subprocess.run(['tmux', 'send-keys', '-t', session, '-l', command], check=True)
    subprocess.run(['tmux', 'send-keys', '-t', session, 'Enter'], check=True)


def stop_owned_run(record, pane_identity, stage):
    assert same_live_process(pane_identity), 'Training pane identity changed'
    pane_pid = int(subprocess.check_output(['tmux', 'display-message', '-p', '-t', record['session'], '#{pane_pid}'], text=True).strip())
    assert pane_pid == pane_identity['pid'], 'Different tmux pane; refusing to stop'
    owned = descendants(pane_pid)
    assert any(item['pgid'] != pane_identity['pgid'] for item in owned), 'No owned foreground training job'
    write_json(stage / 'owned-processes-before-stop.json', {'pane_pid': pane_pid, 'processes': owned})
    subprocess.run(['tmux', 'send-keys', '-t', record['session'], 'C-z'], check=True)
    time.sleep(1)
    send_command(record['session'], 'kill %1')
    time.sleep(1)
    send_command(record['session'], 'kill -CONT %1')
    # Detached Ray children may have their own process group. Signal only exact
    # descendant identities captured before stopping, never unrelated GPU jobs.
    for attempt in range(60):
        owned = descendants(pane_pid, owned)
        remaining = [item for item in owned if same_live_process(item)]
        if not remaining:
            break
        if attempt >= 5:
            for item in remaining:
                if not same_live_process(item):
                    continue
                try:
                    os.kill(item['pid'], signal.SIGKILL if attempt >= 45 else signal.SIGTERM)
                    if attempt < 45:
                        os.kill(item['pid'], signal.SIGCONT)
                except ProcessLookupError:
                    pass
        time.sleep(1)
    remaining = [item for item in owned if same_live_process(item)]
    write_json(stage / 'previous-stop-verification.json', {'remaining': remaining, 'time': time.time()})
    assert not remaining, 'Previous training descendants remain; refusing a second job'
    exitfile = Path(record['attempt_directory']) / 'launcher.exit'
    assert exitfile.exists(), 'Shell has not recorded training exit'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('plan')
    args = parser.parse_args()
    plan_path = Path(args.plan)
    plan = json.loads(plan_path.read_text())
    record, target = plan['run'], plan['target_step']
    stage = plan_path.parent

    def status(value, **extra):
        plan.update(status=value, updated_at=time.time(), **extra)
        write_json(plan_path, plan)
        print(json.dumps({'status': value, **extra}), flush=True)

    import fcntl
    lock = (stage / 'controller.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert not (stage / 'handoff-claimed.json').exists(), 'Handoff already claimed; inspect state before retrying'
    status('waiting_for_step', target_step=target)
    last_step = None
    while True:
        current = json.loads(POINTER.read_text())
        assert current['name'] == record['name'], 'Current experiment changed; handoff cancelled'
        ready = checkpoint_ready(record, target)
        if ready:
            break
        assert not (Path(record['attempt_directory']) / 'launcher.exit').exists(), 'Experiment exited before full checkpoint completion'
        if current.get('completed_steps') != last_step:
            last_step = current.get('completed_steps')
            status('waiting_for_step', completed_steps=last_step)
        time.sleep(2)
    # Source drift is checked before stopping the user's otherwise healthy run.
    for relative, expected in plan['source_hashes'].items():
        assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == expected, 'Source changed while waiting: ' + relative
    with (stage / 'handoff-claimed.json').open('x') as handle:
        json.dump({'target_step': target, 'time': time.time()}, handle)
    write_json(stage / 'checkpoint-verification.json', ready)
    write_json(Path(record['attempt_directory']) / 'checkpoint-100-handoff-verification.json', ready)
    status('checkpoint_verified_stopping_old_run', checkpoint=ready['checkpoint'])
    stop_owned_run(record, plan['pane_identity'], stage)
    status('old_run_stopped')
    # Let the old metadata watcher finish before replacing its current-run pointer.
    time.sleep(17)
    current = json.loads(POINTER.read_text())
    assert current['name'] == record['name']
    from stop_at_step_then_restart import finish_cloud
    try:
        finished = finish_cloud(current, target)
    except Exception as error:
        finished = False
        print('Previous cloud completion pending: ' + type(error).__name__, flush=True)
    status('starting_fresh_grpo', old_cloud_marked_finished=finished)
    environment = dict(os.environ)
    for key in ('SWANLAB_API_KEY', 'SWANLAB_RUN_ID', 'SWANLAB_RESUME', 'WANDB_API_KEY'):
        environment.pop(key, None)
    with (stage / 'next-run-launch.log').open('x') as handle:
        subprocess.run([sys.executable, str(stage / 'start-experiment.py')], cwd=ROOT,
                       env=environment, stdout=handle, stderr=subprocess.STDOUT,
                       check=True, timeout=120)
    new = json.loads(POINTER.read_text())
    assert new['name'] != record['name'] and new['method'] == 'grpo'
    assert new['fresh_base_model'] and new['resume_mode'] == 'disable' and new['strict_eval']
    status('new_run_started', new_run_name=new['name'], new_run_directory=new['project_run_directory'])
    for _ in range(900):
        current = json.loads(POINTER.read_text())
        assert current['name'] == new['name'], 'Experiment changed while checking GRPO startup'
        assert not (Path(new['attempt_directory']) / 'launcher.exit').exists(), 'GRPO exited during startup; inspect console log'
        try:
            text = Path(new['console_log']).read_text(errors='replace')
        except FileNotFoundError:
            # tmux may return before its new shell creates the redirected log.
            time.sleep(2)
            continue
        urls = re.findall(r'https://swanlab\.(?:cn|ai)/@[\w.-]+/[\w.+-]+/runs/[\w-]+', text)
        runners = re.findall(r'TaskRunner pid=(\d+)', text)
        strict_verified = False
        if runners:
            try:
                entries = Path('/proc', runners[-1], 'environ').read_bytes().split(b'\x00')
                strict_verified = b'ALFWORLD_STRICT_EVAL=1' in entries
            except (FileNotFoundError, PermissionError):
                pass
        if urls and strict_verified:
            report = {'name': new['name'], 'swanlab_url': urls[-1], 'strict_eval_runtime_verified': True,
                      'validation_size': 140, 'fresh_base_model': True, 'time': time.time()}
            write_json(stage / 'startup-verification.json', report)
            write_json(Path(new['attempt_directory']) / 'startup-verification.json', report)
            status('complete', new_swanlab_url=urls[-1], strict_eval_runtime_verified=True)
            return
        time.sleep(2)
    raise RuntimeError('GRPO startup verification timed out; training was left available for inspection')


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        if len(sys.argv) > 1:
            path = Path(sys.argv[1])
            if path.exists():
                plan = json.loads(path.read_text())
                plan.update(status='failed', error_type=type(error).__name__, error=str(error), updated_at=time.time())
                write_json(path, plan)
        raise
