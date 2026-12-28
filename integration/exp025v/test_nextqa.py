"""Synthetic ZIPs only. No benchmark media, GPU, or network."""
import csv
from pathlib import Path
import sys
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from unittest import TestCase, mock
from zipfile import ZipFile

from . import nextqa as n, q2_runtime as runtime


class NextQA(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.dest = self.root / 'out'
        images = []
        mapping = {}
        self.zip = self.root / n.FILES[-1]
        with ZipFile(self.zip, 'w') as archive:
            for i in range(70):
                path = self.root / f'{i}.png'
                path.write_text(f'image {i}')
                images.append(dict(path=str(path), prompt='Describe.'))
                mapping[str(i)] = f'group/v{i}'
                archive.writestr(f'NExTVideo/group/v{i}.mp4', f'video {i}')
        n.lc.write(self.root / n.FILES[2], mapping)
        self.csv('train', range(68))
        self.csv('val', [68, 69])
        subset = self.root / 'subset.json'
        n.lc.write(subset, {})
        dev = {n.hashlib.sha256(b'video 0').hexdigest()}
        for patch in (mock.patch.multiple(n, COUNTS={'train': (68, 136), 'val': (2, 4)},
                                          SUBSET=subset, SUBSET_HASH=n.sha(subset)),
                      mock.patch.object(n.prep, 'image_pool', return_value=images),
                      mock.patch.object(n.prep, 'development_hashes', return_value=('frame', dev))):
            patch.start()
            self.addCleanup(patch.stop)

    def csv(self, name, ids):
        with (self.root / (name + '.csv')).open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['video', 'question', 'qid', 'answer', 'a0'])
            for key in ids:
                for q in range(2):
                    writer.writerow([key, f'Question {q}, clip {key}?', q, 'SECRET', 'SECRET'])

    def build(self):
        n.build(self.root, self.root, self.dest)

    def test_end_to_end(self):
        self.build()
        cal = self.dest / 'calibration.json'
        data = n.lc.read(cal)
        inventory = n.lc.read(self.dest / 'inventory.json')
        self.assertEqual(set(inventory['validation']), {'68', '69'})
        self.assertTrue({'0', '68', '69'}.isdisjoint(inventory['selected']))
        self.assertEqual(len(list((self.dest / 'clips').iterdir())), 64)
        self.assertNotIn('SECRET', cal.read_text())
        self.assertEqual(len(n.prep.calibration.validate(data)), 128)
        self.assertTrue(all(n.sha(r['path']) == r['media'] for r in data['rows']))
        n.review(self.dest, Path(sys.executable), 1, {'videomme': 3}, quality='development')
        policy = n.lc.read(self.dest / 'review-development.json')
        n.validate_review(policy)
        self.assertEqual(policy['quality'], 'development')
        self.assertEqual(policy['calibration'], n.sha(cal))
        with self.assertRaises(FileExistsError):
            n.review(self.dest, Path(sys.executable), 1, {'videomme': 3}, quality='development')
        with self.assertRaisesRegex(ValueError, 'fresh'):
            self.build()
        self.dest = self.root / 'second'
        self.build()
        self.assertEqual(inventory, n.lc.read(self.dest / 'inventory.json'))

    def test_split_and_coverage(self):
        self.csv('val', [68, 1])
        with self.assertRaisesRegex(ValueError, 'Overlapping'):
            self.build()
        self.csv('val', [68])
        with self.assertRaisesRegex(ValueError, 'split drift'):
            self.build()
        self.assertFalse(self.dest.exists())

    def test_holdout_overlap(self):
        overlap = n.hashlib.sha256(b'video 69').hexdigest()
        with mock.patch.object(n.prep, 'development_hashes', return_value=('frame', {overlap})):
            with self.assertRaisesRegex(ValueError, 'overlaps development'):
                self.build()
        self.assertFalse(self.dest.exists())

    def test_bad_zip(self):
        with ZipFile(self.zip, 'a') as archive:
            archive.writestr('other/group/v69.mp4', 'ambiguous')
        with self.assertRaisesRegex(ValueError, 'Expected one MP4'):
            self.build()
        with ZipFile(self.zip, 'r') as archive:
            with self.assertRaisesRegex(ValueError, 'found 0'):
                n.index(archive, {'99': 'missing'}, {'99'})
            with self.assertRaisesRegex(ValueError, 'Reused'):
                n.index(archive, {'0': 'group/v1', '1': 'group/v1'}, {'0', '1'})

    def test_review_drift(self):
        self.build()
        with self.assertRaisesRegex(ValueError, 'loss limits'):
            n.review(self.dest, Path(sys.executable), 1, {}, quality='development')
        with (self.dest / 'confirmation.json').open('a') as f:
            f.write(' ')
        with self.assertRaisesRegex(ValueError, 'inventory drift'):
            n.review(self.dest, Path(sys.executable), 1, {'videomme': 3}, quality='development')
        self.assertFalse((self.dest / 'review-development.json').exists())

    def test_media_drift(self):
        self.build()
        (self.dest / 'clips/000.mp4').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'media changed'):
            n.read_sample(self.dest)

    def test_combined_proposal(self):
        from . import v3
        self.build()
        exe = Path(sys.executable)
        n.review(self.dest, exe, 1, dict.fromkeys(runtime.SUITES, 3), quality="development")
        args = SimpleNamespace(phase='de', abc=n.ABC, binary=self.root / 'standin',
                               calibration=self.dest / 'calibration.json', export_python=exe,
                               review=self.dest / 'review-development.json', minutes=3060,
                               v0=n.ROOT / 'reproduction/LLMC/reports/exp025v/group_v0_20261227T145119_751817Z')
        binary = n.lc.read(n.ABC / 'manifest.json')['spec']['binary']
        with mock.patch.object(v3, 'sha', side_effect=lambda f: binary if f == args.binary else n.sha(f)), \
                mock.patch('builtins.print'):
            spec = v3.proposal(args)
        runtime.check_plan(spec)
        self.assertTrue(spec['scoring'])
        self.assertEqual(spec['minutes'], 3060)
        self.assertEqual(spec['qualified_rtn'], [])
        self.assertEqual(len(spec['arms']), 5)

    def test_two_deadlines(self):
        start = 500
        self.assertEqual(runtime.scoring_deadline(start, start+100, start+101), start+100+48*3600)
        for at in (start-1, start+3*3600, start+3*3600+1):
            with self.assertRaises(ValueError):
                runtime.scoring_deadline(start, at, start+4*3600)
        self.assertTrue(runtime.fits(47, 48*3600))
        for estimate in (0, 48, float('inf'), float('nan')):
            self.assertFalse(runtime.fits(estimate, 48*3600))

    def test_marker_only_for_eligible_scoring(self):
        marker = self.root / 'quality-start.json'
        with mock.patch.object(runtime.v3, 'worker', return_value=None):
            runtime.worker(self.root)
            self.assertFalse(marker.exists())
        with mock.patch.object(runtime.v3_quality, 'evaluate') as score, \
                mock.patch.object(runtime.v3, 'worker', side_effect=lambda root: runtime.v3_quality.evaluate(42)):
            runtime.worker(self.root)
            score.assert_called_once_with(42)
            self.assertIs(runtime.v3_quality.evaluate, score)
            self.assertGreater(n.lc.read(marker)['at'], 0)

    def test_wrapper_controls(self):
        import os, subprocess
        env = dict(os.environ, PY='/bin/echo', EXT='standin', Q2_PRIVATE=str(self.root),
                   GPU_INDEX='1', DE_DIGEST='example')
        env.pop('Q2_QUALITY', None)
        for quality in ('development', 'off'):
            for action in ('review', 'plan', 'run'):
                result = subprocess.check_output(['bash', n.HERE/'q2.sh', action], env=env, text=True)
                if action == 'review':
                    self.assertIn('--quality '+quality, result)
                    self.assertEqual('--pooled-pp 1' in result, quality=='development')
                else:
                    self.assertIn('review-'+quality+'.json', result)
                    self.assertIn('--minutes 180' if quality=='off' else '--minutes 3060', result)
                    self.assertEqual('q2_runtime' in result, quality=='development')
                    self.assertEqual('--allow-scoring' in result, quality=='development' and action=='run')
                    self.assertEqual('--allow-calibration' in result, action=='run')
            env['Q2_QUALITY'] = 'off'

    def test_supervised_transitions(self):
        from contextlib import ExitStack, nullcontext
        import io, os, tempfile
        spec = dict(phase='de', minutes=3060, scoring=True, review=dict(
            quality='development', pooled_pp=1, priority_pp=dict.fromkeys(runtime.SUITES, 3)))
        device = dict(uuid='synthetic')
        for forecast, response, expected in [(None, '', None), (50, 'DEVELOPMENT', False),
                                             (5, 'STOP', False), (5, 'DEVELOPMENT', True)]:
            with self.subTest(forecast=forecast, response=response), ExitStack() as stack:
                root = Path(stack.enter_context(TemporaryDirectory()))
                n.lc.write(root/'device.json', dict(gpu_uuid_hash=runtime.p.digest(device['uuid'])))
                now = runtime.time.monotonic()
                if forecast:
                    n.lc.write(root/'quality-start.json', dict(at=now-30))
                    n.lc.write(root/'review.json', dict(projected_hours=forecast))
                def patch(obj, name, **kw):
                    return stack.enter_context(mock.patch.object(obj, name, **kw))
                patch(runtime, 'open', create=True, return_value=stack.enter_context(tempfile.TemporaryFile()))
                patch(runtime.os, 'sched_getaffinity', return_value=set(range(6)))
                patch(runtime.runner, 'memory', return_value=100*runtime.t.GIB)
                patch(runtime.runner, 'gpu_lock', return_value=nullcontext())
                patch(runtime.runner, 'ensure_gpu_idle')
                patch(runtime.runner, 'gpu_state', return_value=dict(processes=[42]))
                patch(runtime.runner, 'check_gpu', return_value=100)
                patch(runtime.guards, 'device', return_value=device)
                patch(runtime.guards, 'cancel')
                process = patch(runtime.multiprocessing, 'get_context').return_value.Process.return_value
                process.pid, process.exitcode = os.getpid(), 0
                process.is_alive.side_effect = [True, False]
                alarm = patch(runtime.signal, 'setitimer')
                patch(runtime.signal, 'signal')
                patch(runtime.select, 'select', return_value=([1], [], []))
                patch(runtime.sys, 'stdin', new=io.StringIO(response+'\n'))
                status = dict(host_peak=0, device_peak_sampled=0, compute_samples=0)
                runtime.supervise(root, SimpleNamespace(gpu=0), spec, now-60+51*3600, status)
                self.assertAlmostEqual(alarm.call_args_list[0].args[1], 3*3600-60, delta=5)
                self.assertEqual(alarm.call_args_list[-1].args[1], 0)
                if forecast:
                    self.assertAlmostEqual(alarm.call_args_list[1].args[1], 48*3600-30, delta=5)
                    self.assertIs(n.lc.read(root/'continue.json')['approved'], expected)
                else:
                    self.assertEqual(alarm.call_count, 2)
                    self.assertFalse((root/'continue.json').exists())
