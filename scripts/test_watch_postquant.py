"""Local process tests. All ntfy requests are mocked."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

if __package__:
    from . import watch_postquant as w
else:
    import watch_postquant as w


class MonitorTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.output = Path(temp.name)
        self.root = self.output/'full'
        self.path = self.output/'state.json'
        self.args = SimpleNamespace(output=self.output, grace_seconds=120, dry_run=False, controller_log=None)
        self.proc = self.output/'proc'
        self.proc.mkdir()
        (self.proc/'stat').write_text('btime 1234\n')
        self.send = Mock()
        self.process(100)
        self.a = self.attempt(0)

    def process(self, pid, start=111, action='run', state='R'):
        base = self.proc/str(pid)
        base.mkdir(exist_ok=True)
        if not (base/'cwd').exists():
            (base/'cwd').symlink_to(w.p.ROOT)
        fields = [state]+['0']*18+[str(start)]
        (base/'stat').write_text(f'{pid} (python) '+ ' '.join(fields))
        args = ['python','-u','evaluation/runners/run_postquant_images.py',action,
                '--with-video','--output',str(self.output),'--gpus','0,1,2,4']
        (base/'cmdline').write_bytes(('\0'.join(args)+'\0').encode())

    def attempt(self, index, pid=100):
        path = self.root/w.p.cell(*w.CELLS[index])/f'attempt_{pid}'
        path.mkdir(parents=True)
        (path/'job.json').write_text(json.dumps(dict(controller_pid=pid,gpu='2')))
        return path

    def poll(self, now):
        return w.poll(self.args,self.path,now,self.proc,self.send)

    def complete(self):
        (self.root/'protocol.json').write_text(json.dumps(dict(kind=w.v.CONTRACT,videos=w.v.COUNTS)))
        for i in range(len(w.CELLS)):
            attempt = self.attempt(i) if i else self.a
            (attempt.parent/'COMPLETE.json').write_text(json.dumps(dict(attempt=attempt.name)))

    def test_live_and_resumed_controllers_are_silent(self):
        self.poll(0)
        (self.a/'exit.json').write_text('{"returncode":-15,"interrupted":true}')
        self.poll(300)
        self.process(100,state='Z')
        self.poll(305)
        self.poll(424)
        self.process(101)
        self.poll(425)
        self.process(101,start=123)
        self.poll(500)
        self.assertEqual(w.p.read(self.path)['owner']['ticks'],123)
        self.send.assert_not_called()
        self.assertFalse(self.poll(700))

    def test_single_verified_success_and_restart(self):
        self.poll(0)
        self.complete()
        self.process(100,state='Z')
        self.poll(60)
        with patch.object(w.p,'pending',return_value=[]) as verify:
            self.assertTrue(self.poll(180))
            self.assertTrue(self.poll(600))
            verify.assert_called_once()
        self.send.assert_called_once_with('finished work with no errors')

    def test_bad_evidence_and_missing_markers_cannot_pass(self):
        self.poll(0)
        self.complete()
        self.process(100,state='Z')
        self.poll(10)
        with patch.object(w.p,'pending',side_effect=ValueError('invalid completion')):
            self.assertFalse(self.poll(130))
        self.assertIn('verification failed',self.send.call_args.args[0])

    def test_failure_log_is_filtered_and_cancelled_siblings_do_not_duplicate(self):
        self.poll(0)
        sibling = self.attempt(1)
        (sibling/'exit.json').write_text('{"returncode":-15,"interrupted":true}')
        (self.a/'exit.json').write_text('{"returncode":1,"interrupted":false}')
        (self.a/'run.log').write_text('prompt: SECRET\n  File "/home/user/main.py", line 45, in main\n'
            'torch.OutOfMemoryError: CUDA out of memory. Bearer SECRET\n')
        old = self.attempt(2,999)
        (old/'run.log').write_text('AssertionError: previous failure\n')
        self.process(100,state='Z')
        self.poll(10)
        self.poll(130)
        self.poll(500)
        self.send.assert_called_once()
        body = self.send.call_args.args[0]
        self.assertIn('CUDA out of memory',body)
        self.assertIn('main.py line 45',body)
        self.assertIn('SIGTERM',body)
        self.assertNotIn('SECRET',body)
        self.assertNotIn('/home',body)
        self.assertNotIn('AssertionError',body)
        self.assertLess(len(body.encode()),4096)

    def test_unfinished_stop_retry_then_later_session(self):
        self.poll(0)
        self.process(100,state='Z')
        self.poll(10)
        self.send.side_effect=OSError('disconnected')
        with self.assertRaises(OSError):
            self.poll(130)
        self.send.side_effect=None
        self.poll(160)
        self.assertIn('no exit record',self.send.call_args.args[0])
        self.assertEqual(self.send.call_count,2)
        self.process(200)
        self.poll(300)
        self.process(200,state='Z')
        self.poll(305)
        self.poll(425)
        self.assertEqual(self.send.call_count,3)
        self.assertIn('No current worker',self.send.call_args.args[0])

    def test_full_queue_with_real_completion_hashes_and_corruption(self):
        owner = w.controller(self.output, self.proc)
        population = dict(count=1, sample_identity='sample', metric='accuracy')
        policy = dict(image_pilot=dict(suites={s: population for s in w.p.COUNTS}))
        videos = {s: dict(subset_identity='subset') for s in w.v.COUNTS}
        frozen = dict(kind=w.v.CONTRACT, policy=policy, videos=videos,
                      video_prompt_hashes={s: [] for s in videos},
                      model_identity={'qat_quantized_weights.bin': 'sidecar'})
        (self.root/'protocol.json').write_text(json.dumps(frozen))
        static = self.output/'reference'
        for suite in videos:
            folder = static/w.p.cell(suite, 'baseline')
            folder.mkdir(parents=True)
            (folder/'completion.json').write_text(json.dumps(population))
        for i, (suite, method) in enumerate(w.CELLS):
            attempt = self.attempt(i) if i else self.a
            job = dict(controller_pid=100, protocol_identity=w.p.digest(frozen), suite=suite,
                       method=method, model='qat_w8', retention=.5, w8_runtime='packed', policy=policy)
            validation = dict(population, scoring=dict(errors=0), score_percent=100)
            files = ['results.json','telemetry.jsonl','private.jsonl']
            if suite in videos:
                job.update(video_manifest=videos[suite], video_prompt_hashes=[])
                validation.update(population_estimates=videos[suite])
                files.extend(['samples.jsonl','scoring_numeric.jsonl','dataset.json'])
            for filename in files:
                (attempt/filename).write_text('{}')
            (attempt/'job.json').write_text(json.dumps(job))
            (attempt/'validated.json').write_text(json.dumps(validation))
            (attempt/'exit.json').write_text('{"returncode": 0}')
            (attempt/'runtime.json').write_text(json.dumps(dict(converted_modules=196,
                exact_export_reconstruction=True, sidecar_sha256='sidecar')))
            marker = dict(validation, attempt=attempt.name,
                          sha256={f.name: w.p.audit.sha(f) for f in attempt.iterdir()})
            (attempt.parent/'COMPLETE.json').write_text(json.dumps(marker))
        with patch.object(w.p, 'STATIC', static):
            self.assertEqual(w.outcome(self.root, owner), w.SUCCESS)
            (attempt/'results.json').write_text('altered')
            self.assertIn('verification failed', w.outcome(self.root, owner))

    def test_resume_while_verifying_suppresses_pending_message(self):
        self.poll(0)
        self.process(100, state='Z')
        self.poll(5)

        def verify(*args):
            self.process(101)
            return 'stopped'

        with patch.object(w, 'outcome', side_effect=verify):
            self.assertFalse(self.poll(125))
        self.poll(130)
        self.send.assert_not_called()
        self.assertEqual(w.p.read(self.path)['owner']['pid'], 101)

    def test_ignore_other_outputs_and_nonrun_and_dry_run(self):
        self.process(100,action='check')
        self.process(101)
        (self.proc/'101/cmdline').write_bytes(b'python\0'+str(w.RUNNER).encode()+
            b'\0run\0--with-video\0--output=/another\0')
        self.assertFalse(self.poll(500))
        self.assertFalse(self.path.exists())
        self.args.dry_run=True
        self.process(100)
        self.poll(600)
        self.process(100,state='Z')
        self.poll(610)
        self.poll(730)
        self.send.assert_not_called()

    def test_detect_real_linux_process_without_touching_a_gpu(self):
        runner = self.output/'run_postquant_images.py'
        runner.write_text('import time; time.sleep(60)\n')
        with patch.object(w,'RUNNER',runner),patch.object(w,'DEFAULT',self.output):
            with subprocess.Popen([sys.executable,str(runner),'run','--with-video','--gpus','1,4']) as child:
                try:
                    self.assertEqual(w.controller(self.output)['pid'],child.pid)
                    w.poll(self.args,self.path,0,send=self.send)
                finally:
                    child.terminate()
            w.poll(self.args,self.path,5,send=self.send)
            self.send.assert_not_called()
            w.poll(self.args,self.path,125,send=self.send)
            self.send.assert_called_once()

    def test_parent_script_finds_grace_from_another_working_directory(self):
        script = Path(__file__).resolve().with_name('watch_postquant.py')
        self.assertEqual(w.p.ROOT, script.parents[1] / 'reproduction/GRACE')
        result = subprocess.run([sys.executable, '-B', str(script), '--help'], cwd=self.output,
                                capture_output=True, text=True, check=True)
        self.assertIn('--grace-seconds', result.stdout)

    def test_ntfy_request_no_real_network(self):
        with patch.dict(os.environ,NTFY_TOKEN='fake'),patch.object(w.urllib.request,'urlopen') as post:
            post.return_value.__enter__.return_value.status=200
            w.publish(w.SUCCESS)
            req = post.call_args.args[0]
            self.assertEqual(req.full_url,'https://ntfy.sh/fyp-process-health')
            self.assertEqual(req.data,b'finished work with no errors')
            self.assertEqual(req.get_method(),'POST')
            self.assertEqual(req.get_header('Authorization'),'Bearer fake')
            post.return_value.__enter__.return_value.status=503
            with self.assertRaises(RuntimeError):
                w.publish('failure')
            self.assertEqual(post.call_args.args[0].get_header('Priority'),'high')
