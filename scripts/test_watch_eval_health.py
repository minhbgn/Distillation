"""Failure-only notification tests using fake /proc and evaluation artifacts."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import watch_eval_health as health


class HealthTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / 'results'
        self.root.mkdir()
        self.proc = Path(self.tmp.name) / 'proc'
        self.proc.mkdir()
        self.state = dict(root=str(self.root), controller=dict(pid=100, start='123'), attempts={})
        self.args = SimpleNamespace(root=self.root, state=self.root / 'watcher.json',
            grace_seconds=120, dry_run=False, ntfy_url='https://ntfy.sh', topic='fyp-process-health')
        self.sender = Mock()
        self.process(100, ['python3', '/code/run_parallel_video_evaluation.py'], '123')
        self.attempt = self.job('uniform_r025')
        self.process(200, ['python3', '/code/parallel_video_worker.py', str(self.attempt / 'job.json')])

    def process(self, pid, argv, start='456', state='S'):
        path = self.proc / str(pid)
        path.mkdir(exist_ok=True)
        fields = [state] + ['0'] * 18 + [start] + ['0'] * 6
        (path / 'stat').write_text(f'{pid} (python worker) ' + ' '.join(fields))
        (path / 'cmdline').write_bytes('\0'.join(argv).encode() + b'\0')

    def job(self, config, controller=100, name='attempt_20261109_1'):
        path = self.root / 'qat_w4' / 'videomme' / config / name
        path.mkdir(parents=True)
        (path / 'job.json').write_text(json.dumps(dict(controller_pid=controller, gpu='1')))
        return path

    def poll(self, now=1000):
        return health.poll(self.args, self.state, self.sender, now=now, proc=self.proc)

    def test_healthy_and_completed_jobs_never_notify(self):
        self.poll()
        self.sender.assert_not_called()
        (self.attempt.parent / 'COMPLETE.json').write_text(json.dumps(dict(attempt=self.attempt.name)))
        self.poll()
        self.assertEqual(self.state['attempts'][str(self.attempt)]['status'], 'complete')
        self.sender.assert_not_called()

    def test_nonzero_exit_sends_error_reason_and_saved_progress_once(self):
        (self.attempt / 'exit.json').write_text('{"returncode": 1}')
        (self.attempt / 'run.log').write_text('Traceback...\ntorch.OutOfMemoryError: CUDA out of memory\n')
        (self.attempt / 'answers.checkpoint.jsonl').write_text('{"index": 350}\n')
        self.poll()
        body = self.sender.call_args.args[2]
        self.assertIn('CUDA out of memory', body)
        self.assertIn('Saved questions: 351', body)
        self.assertIn('uniform_r025', body)
        self.assertEqual(self.sender.call_args.args[1], 'fyp-process-health')
        self.poll(now=1060)
        # A watcher restart reads durable notification state, so it remains quiet.
        self.state = health.read_json(self.args.state)
        self.poll(now=1120)
        self.sender.assert_called_once()

    def test_missing_worker_waits_for_grace_then_reports_unknown_cause(self):
        (self.proc / '200' / 'stat').unlink()
        self.poll(now=1000)
        self.poll(now=1060)
        self.sender.assert_not_called()
        self.poll(now=1120)
        self.assertIn('Worker disappeared', self.sender.call_args.args[2])
        self.assertIn('unconfirmed', self.sender.call_args.args[2])

    def test_dead_controller_alerts_even_if_worker_is_still_alive(self):
        (self.proc / '100' / 'stat').unlink()
        self.poll(now=1000)
        self.sender.assert_not_called()
        self.poll(now=1120)
        self.assertIn('controller exited', self.sender.call_args.args[2])

    def test_network_failure_is_retried_without_marking_notified(self):
        (self.attempt / 'exit.json').write_text('{"returncode": -9}')
        self.sender.side_effect = OSError('network unavailable')
        self.poll()
        self.assertFalse(self.state['attempts'][str(self.attempt)]['notified'])
        self.sender.side_effect = None
        self.poll(now=1060)
        self.assertTrue(self.state['attempts'][str(self.attempt)]['notified'])
        self.assertIn('SIGKILL', self.sender.call_args.args[2])

    def test_old_controller_failure_and_memory_warning_do_not_notify(self):
        old = self.job('merge_r050', controller=99)
        (old / 'exit.json').write_text('{"returncode": 1}')
        (self.attempt / 'run.log').write_text('WARNING memory pressure; admissions deferred\n')
        self.poll()
        self.sender.assert_not_called()
        self.assertNotIn(str(old), self.state['attempts'])

    def test_new_retry_attempt_is_enrolled_and_torn_exit_file_waits(self):
        self.poll()
        new = self.job('merge_r010', name='attempt_20261109_2')
        (new / 'exit.json').write_text('{"returncode":')
        self.poll(now=1060)
        self.sender.assert_not_called()
        (new / 'exit.json').write_text('{"returncode": 2}')
        self.poll(now=1120)
        self.sender.assert_called_once()
        self.assertIn('merge_r010', self.sender.call_args.args[2])

    def test_reused_pid_is_not_considered_original_controller(self):
        self.process(100, ['other'], start='999')
        self.poll(now=1000)
        self.poll(now=1120)
        self.sender.assert_called_once()

    def test_publish_uses_failure_topic_without_real_network(self):
        response = Mock(status=200)
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        with patch('watch_eval_health.urllib.request.urlopen', return_value=response) as opened:
            health.publish('https://ntfy.sh', 'fyp-process-health', 'CUDA OOM')
        request = opened.call_args.args[0]
        self.assertEqual(request.full_url, 'https://ntfy.sh/fyp-process-health')
        self.assertEqual(request.data, b'CUDA OOM')
        self.assertEqual(request.get_header('Title'), 'FYP evaluation failed')


if __name__ == '__main__':
    unittest.main()
