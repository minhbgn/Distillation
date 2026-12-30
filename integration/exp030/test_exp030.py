"""Tests use synthetic in-memory inputs with no model, media or network."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import design as d, pipeline, run


def producer(name, stop):
    return {'name': name}, .00001


def producers():
    return [lambda n, stop: producer(n, stop) for _ in range(4)]


def fixture():
    pair = [dict(rows=[dict(case=n, input=d.digest({'name': n}), request=.001, wait=.0005, cpu=.0001)
                       for n in ['a', 'b', 'c']]) for _ in range(2)]
    return pair


class Scheduling(unittest.TestCase):
    def test_parallel_order_and_overlap(self):
        first = Event()
        barrier = Barrier(2, timeout=3)

        def slow(name, stop):
            if name == 'a':
                barrier.wait()
                self.assertTrue(first.wait(3))
            return name, .1

        def fast(name, stop):
            if name == 'b':
                barrier.wait()
                first.set()
            return name, .1

        names = list('abcde')
        result = []
        pipeline.stream(names, [slow, fast], lambda n, v, *_: result.append((n, v)), Event())
        self.assertEqual(result, list(zip(names, names)))

    def test_bounded_and_fresh(self):
        for width in (1, 2):
            for names in ('abcde', 'f'):
                delivered = []
                def check(n, stop):
                    self.assertLess(names.index(n), len(delivered)+width+1)
                    return n, .1
                pipeline.stream(names, [lambda n, s: check(n, s) for _ in range(width)],
                                lambda n, *_: delivered.append(n), Event())
                self.assertEqual(delivered, list(names))

    def test_shared_and_independent(self):
        for mode, (count, width) in d.MODES.items():
            banks = [producers()[:width] for _ in range(count)]
            a, b = [], []
            pipeline.paired('abc', banks, [lambda n, v, *_: a.append(v), lambda n, v, *_: b.append(v)])
            self.assertEqual(a, b)
            self.assertEqual(len(a), 3)
            self.assertTrue(all((x is y) == (mode == 'shared') for x, y in zip(a, b)))

    def test_errors_and_cancellation(self):
        def fail(*args):
            raise ValueError('synthetic failure')
        noop = lambda *args: None
        with self.assertRaises(ValueError):
            pipeline.paired('a', [[producer], [producer]], [noop, noop])
        with self.assertRaisesRegex(ValueError, 'synthetic failure'):
            pipeline.paired('ab', [[producer, fail]], [noop, noop])
        with self.assertRaisesRegex(ValueError, 'synthetic failure'):
            pipeline.paired('ab', [[producer]], [fail, noop])
        with self.assertRaises(InterruptedError):
            stop = Event()
            stop.set()
            pipeline.stream('a', [producer], noop, stop)

    def test_model(self):
        self.assertEqual(d.simulate([5, 7, 4], [2, 2, 2], 1), 18)
        self.assertEqual(d.simulate([5, 7, 4], [2, 2, 2], 2), 11)
        for m in d.MODES:
            self.assertAlmostEqual(d.estimate(fixture(), m), .0016)
        with self.assertRaises(ValueError):
            d.service(dict(request=1, wait=2))


class Evidence(unittest.TestCase):
    def setUp(self):
        self.plan = dict(pins=dict(GRACE='a'*40, LLMC='b'*40))
        self.selected = {'suite': fixture()}
        self.result = dict(plan=d.digest(self.plan), commits=dict(self.plan['pins'], Distillation='0'*40),
                           cpu_model='f'*64, slots=12, elapsed=10, peak=100,
                           windows=[[[run.measure(m, self.selected['suite'], producers(), d.digest)]
                                     for m in order] for order in d.ORDERS])

    def test_report(self):
        with TemporaryDirectory() as root:
            path = Path(root)/'result.json'
            d.lc.write(path, dict(result=self.result, sha256=d.digest(self.result)))
            reports = run.verify(path, self.plan, self.selected)
            self.assertEqual([r['base']['ratio'] for r in reports], [1., 1.])
            with self.assertRaises(FileExistsError):
                d.lc.write(path, {})
            path.write_text('{"result": {}, "sha256": "bad"}')
            with self.assertRaises(ValueError):
                run.verify(path, self.plan, self.selected)

    def test_input_drift(self):
        for mode in d.MODES:
            with self.assertRaisesRegex(ValueError, 'Input drift'):
                run.measure(mode, fixture(), producers(), lambda value: 'wrong')

    def test_synthetic_handoff(self):
        import contextlib
        import io
        import os
        import tempfile
        from integration.exp029 import run as old

        args = SimpleNamespace(name='synthetic', digest=d.digest(self.plan))
        with TemporaryDirectory() as folder, contextlib.ExitStack() as stack:
            stack.enter_context(patch.object(d, 'HERE', Path(folder)))
            stack.enter_context(patch.dict(os.environ))
            stack.enter_context(patch.object(tempfile, 'tempdir', folder))
            stack.enter_context(patch.object(os, 'sched_setaffinity'))
            stack.enter_context(patch.object(os, 'sched_getaffinity', return_value=set(range(12))))
            stack.enter_context(patch.object(old.guards, 'admission'))
            stack.enter_context(patch.object(old.guards.runner, 'memory', return_value=120*2**30))
            stack.enter_context(patch.object(old, 'checkouts', return_value=self.result['commits']))
            stack.enter_context(patch.object(run, 'inputs', return_value=(producers(), d.digest)))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            reports = run.pilot(args, self.plan, {}, self.selected)
            path = Path(folder)/'outputs/synthetic/result.json'
            self.assertEqual(reports, run.verify(path, self.plan, self.selected))
            with self.assertRaises(FileExistsError):
                run.pilot(args, self.plan, {}, self.selected)

    def test_invalid_records(self):
        for change in [
                lambda r: r.update(peak=97*2**30),
                lambda r: r.update(elapsed=d.LIMIT+1),
                lambda r: r['windows'].pop(),
                lambda r: r['windows'][0].reverse(),
                lambda r: r['windows'][0][0][0].update(seconds=.00001),
                lambda r: r['windows'][0][0][0]['streams'][0].pop(),
                lambda r: r['windows'][0][1][0]['streams'][1][0].update(input='b'*64),
                lambda r: r['windows'][0][2][0]['streams'][1][0].update(wait=0.)]:
            item = deepcopy(self.result)
            change(item)
            with self.assertRaises(ValueError):
                run.summary(self.plan, self.selected, item)
