"""Exercise the handoff gate without stopping jobs or starting training.

Fixtures are retained under local_assets/setup to respect the shared no-delete rule.
"""
import importlib.util
import json
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('alfworld_handoff', ROOT / 'launchers/local_train/handoff_alfworld_full140.py')
HANDOFF = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(HANDOFF)


class CheckpointGateTests(unittest.TestCase):
    def setUp(self):
        self.directory = ROOT / 'local_assets/setup/handoff-test-artifacts' / uuid.uuid4().hex
        self.directory.mkdir(parents=True)
        self.base = self.directory / 'checkpoints'
        self.actor = self.base / 'global_step_100/actor'
        self.actor.mkdir(parents=True)
        self.console = self.directory / 'console.log'
        self.console.write_text('step:99 - training/global_step:99\nstep:100 - training/global_step:100\n')
        self.marker = self.base / 'latest_checkpointed_iteration.txt'
        self.marker.write_text('100')
        self.validation = self.base / 'validation_skills/step-100.jsonl'
        self.validation.parent.mkdir()
        self.games = [f'/valid_seen/game-{i}/game.tw-pddl' for i in range(140)]
        # NEL is valid inside JSON strings and must not split a JSONL record.
        self.games[0] += '\u0085name'
        self.manifest = self.directory / 'manifest.json'
        self.manifest.write_text(json.dumps({'games': [{'gamefile': game} for game in self.games]}))
        self.rows = [{'step': 100, 'gamefile': game} for game in self.games]
        self.write_rows()
        (self.base / 'global_step_100/data.pt').write_bytes(b'fixture')
        for kind in ('model', 'optim', 'extra_state'):
            for rank in range(4):
                (self.actor / f'{kind}_world_size_4_rank_{rank}.pt').write_bytes(b'fixture')
        self.record = {'console_log': str(self.console), 'validation_manifest': str(self.manifest), 'validation_size': 140}

    def write_rows(self):
        self.validation.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in self.rows))

    def ready(self):
        return HANDOFF.checkpoint_ready(self.record, 100, self.base)

    def test_completed_checkpoint_and_full_validation_pass(self):
        report = self.ready()
        self.assertEqual(report['unique_validation_instances'], 140)
        self.assertEqual(len(report['files']), 13)

    def test_checkpoint_before_logged_training_completion_waits(self):
        self.console.write_text('step:99 - training/global_step:99\n')
        self.assertIsNone(self.ready())

    def test_incomplete_rank_optimizer_waits(self):
        (self.actor / 'optim_world_size_4_rank_3.pt').write_bytes(b'')
        self.assertIsNone(self.ready())

    def test_previous_checkpoint_marker_waits(self):
        self.marker.write_text('50')
        self.assertIsNone(self.ready())

    def test_partial_validation_waits(self):
        self.rows = self.rows[:-1]
        self.write_rows()
        self.assertIsNone(self.ready())

    def test_duplicate_validation_game_waits(self):
        self.rows[-1]['gamefile'] = self.rows[0]['gamefile']
        self.write_rows()
        self.assertIsNone(self.ready())

    def test_wrong_validation_step_waits(self):
        self.rows[0]['step'] = 95
        self.write_rows()
        self.assertIsNone(self.ready())

    def test_reused_pid_is_not_owned(self):
        with patch.object(HANDOFF, 'process_info', return_value={'state': 'R', 'start_ticks': 200}):
            self.assertFalse(HANDOFF.same_live_process({'pid': 123, 'start_ticks': 100}))

    def test_different_pane_identity_prevents_stop(self):
        with patch.object(HANDOFF, 'same_live_process', return_value=False), patch.object(HANDOFF.subprocess, 'run') as commands:
            with self.assertRaises(AssertionError):
                HANDOFF.stop_owned_run({}, {}, self.directory)
            commands.assert_not_called()


if __name__ == '__main__':
    unittest.main()
