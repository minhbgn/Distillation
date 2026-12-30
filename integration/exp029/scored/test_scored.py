"""CPU-only synthetic answers, local receipts and mocked harness. No private data."""
import contextlib
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import protocol as v, report, run, scoring, worker
from ..test_exp029 import fixture
from ..contract import GPUS, SUITES, digest, lc, p, population


def predictions(window):
    rows = []
    for r in window['rows']:
        ids = [5]*(r['steps']-1)+[151645]
        r['output'] = digest(ids)
        name = r['case']
        rows.append(dict(case=name, question=population()[name]['question_identity'],
                         raw='PRIVATE_SYNTHETIC', tokens=ids))
    return rows


def cells():
    return {label: {s: dict(sample=digest(s), native_pct=100 if label != 'C' else 0,
                            correct={name: int(label != 'C') for name in scoring.ordered_cases(s)})
                    for s in SUITES} for label in v.PAIRS}


class ScoredTests(unittest.TestCase):
    def test_capture_after_decode_excludes_warmup_and_fixed(self):
        import torch
        name = 'tempcompass-0'
        model = SimpleNamespace(lm_head=torch.nn.Identity())
        proc = SimpleNamespace(tokenizer=SimpleNamespace(decode=lambda *a, **kw: 'PRIVATE_SYNTHETIC'))

        class Inputs(dict):
            def to(self, device):
                return self

        def decode(*args):
            model.lm_head(torch.tensor([1., 0.]))
            return torch.tensor([[5, 151645]]), dict(prefill_seconds=.1, selector_seconds=.01,
                                                      decode_seconds=.1), {}
        with patch.object(worker.r5, 'encode', return_value=(None, .1, .1)), \
                patch.object(worker, 'tensor_receipt', return_value='ok'), \
                patch.multiple(torch.cuda, empty_cache=lambda: None, synchronize=lambda: None,
                               reset_peak_memory_stats=lambda: None, max_memory_allocated=lambda: 1,
                               max_memory_reserved=lambda: 2):
            for fixed in (None, 2, 32):
                with patch.object(worker, 'measured_decode', side_effect=decode if fixed != 32 else
                                  lambda *a: (torch.ones(1, 32, dtype=torch.long), *decode()[1:])):
                    win, answers = worker.window((model, {}, proc, None), 'A', [], lambda *a: (Inputs(), 0., None),
                                                  [name], fixed, {}, None, 3, None)
                self.assertEqual(len(answers), int(fixed is None))
                self.assertNotIn('PRIVATE_SYNTHETIC', str(win))
                if not fixed:
                    self.assertEqual(answers[0]['tokens'], [5, 151645])
                    self.assertEqual(answers[0]['raw'], 'PRIVATE_SYNTHETIC')

    def test_harness_uses_frozen_order_and_prompt(self):
        names = scoring.ordered_cases('videomme')[:2]
        answers = {n: {'raw': str(i)} for i, n in enumerate(names)}
        model = scoring.replay_model(object, names, answers)
        def request(i, prompt):
            return SimpleNamespace(args=(prompt, None, None, i, None, None))
        with self.assertRaises(ValueError):
            model.generate_until([request(1, '')])
        with self.assertRaises(ValueError):
            model.generate_until([request(0, 'wrong')])
        with patch.object(p, 'digest', side_effect=[population()[n]['prompt_sha256'] for n in names]):
            self.assertEqual(model.generate_until([request(0, ''), request(1, '')]), ['0', '1'])
        self.assertEqual(model.seen, names)

    def test_pinned_scalar_requires_numeric_coverage_and_aggregate(self):
        validated = dict(sample_identity='ok', score_percent=50, count=2)
        manifest = dict(selected=[dict(expansion_weight=1.)]*2, population_count=2)
        samples = [dict(doc_id=1, avg_accuracy={'rating': 0}), dict(doc_id=0, avg_accuracy={'rating': 1})]
        def score():
            return scoring.reconcile('tempcompass', ['x', 'y'], samples, validated, manifest, None, 'ok')
        self.assertEqual(score()['correct'], {'x': 1, 'y': 0})
        for field, value in [('score_percent', 0), ('count', 1), ('sample_identity', 'drift')]:
            with patch.dict(validated, {field: value}), self.assertRaises(ValueError):
                score()
        samples[0]['avg_accuracy'] = {}
        with self.assertRaises(ValueError):
            score()

    def test_cpu_score_replays_all_twenty_cells(self):
        import sys
        from types import ModuleType
        from evaluation.protocols import postquant_video_worker as w
        lmms = w.configure_tasks()
        modules = {k: ModuleType(k) for k in ('lmms_eval', 'lmms_eval.api', 'lmms_eval.api.model',
                                               'lmms_eval.tasks', 'lmms_eval.evaluator')}
        modules['lmms_eval.api.model'].lmms = object
        modules['lmms_eval.tasks'].TaskManager = SimpleNamespace
        modules['lmms_eval'].evaluator = modules['lmms_eval.evaluator']
        identities = {s: digest(s) for s in SUITES}
        answers = {label: {name: dict(raw=label+'-'+name) for name in population()} for label in v.PAIRS}
        seen = []

        def evaluate(model, tasks, **kwargs):
            suite, = tasks
            names = scoring.ordered_cases(suite)
            label = list(v.PAIRS)[len(seen) % 4]
            reqs = [SimpleNamespace(args=(name, None, None, i, None, None)) for i, name in enumerate(names)]
            self.assertEqual(model.generate_until(reqs), [label+'-'+key for key in names])
            seen.append((label, suite))
            task = lmms.VIDEO_TASKS[suite][0]
            return dict(samples={task: [dict(doc_id=i, avg_accuracy=1, videomme_perception_score=1,
                                             mmmu_acc=1) for i in range(len(names))]})

        def validate(result, samples, suite, *args):
            return dict(sample_identity=identities[suite], score_percent=100., count=len(samples))

        def rendered(suite, *_):
            return [dict(prompt=k) for k in scoring.ordered_cases(suite)], []

        modules['lmms_eval.evaluator'].simple_evaluate = evaluate
        v.sample()
        with tempfile.TemporaryDirectory() as temp, patch.dict(sys.modules, modules), \
                patch.object(lmms, 'source_check', return_value='pinned'), \
                patch.object(lmms, 'environment', return_value={'packages': {}}), \
                patch.object(lmms, 'video_task', side_effect=lambda s, *_: s), \
                patch.object(lmms, 'validate_result', side_effect=validate), \
                patch.object(w, 'resolved_rows', return_value=([], {})), \
                patch.object(w, 'rendered_rows', side_effect=rendered), \
                patch.object(p, 'digest', side_effect=lambda name: population()[name]['prompt_sha256']), \
                patch.object(scoring, 'load_videommmu_scorers', return_value={}), \
                contextlib.redirect_stdout(io.StringIO()):
            spec = dict(harness='pinned', device=dict(packages={}), cap=256)
            result = scoring.score(Path(temp), spec, answers, identities)
            self.assertEqual(len(set(seen)), 20)
            self.assertEqual(sum(sum(x.values()) for x in report.scores_by_case(result).values()), 3400)

    def test_invalid_or_unexpected_score_fields(self):
        scores = cells()
        for bad in [dict(answer='private'), dict(native_pct=32.), dict(correct={}), dict(sample='x')]:
            with patch.dict(scores['B']['videomme'], bad), self.assertRaises(ValueError):
                report.scores_by_case(scores)
        del scores['A_C']
        with self.assertRaises(ValueError):
            report.scores_by_case(scores)

    def test_cap_included_and_token_drift_rejected(self):
        name = 'videomme-14'
        win = dict(rows=[dict(case=name, steps=256, stop='cap')], fixed=None)
        preds = predictions(win)
        preds[0]['tokens'][-1] = 7
        win['rows'][0]['output'] = digest(preds[0]['tokens'])
        v.private_record(win, preds, 'test', 1, '4', 0)
        preds[0]['tokens'][0] = 8
        with self.assertRaises(ValueError):
            v.private_record(win, preds, 'test', 1, '4', 0)
        win['fixed'] = 32
        with self.assertRaises(ValueError):
            v.private_record(win, preds, 'test', 1, '4', 0)

    def test_resume_all_passes_and_retry_scoring_without_inference(self):
        state = fixture()
        spec = state['spec']
        spec['sources'] = {}
        state['reviewed'] = digest(spec)
        prior = lc.read(v.ORIGINAL)
        inputs = {r['case']: r['input'] for a in prior['attempts'] for pair in a['pairs']
                  for w in pair for r in w['rows']}
        # Simulate an interruption after the first two accepted windows.
        a = state['attempts'][0]
        state['attempts'][:1] = [dict(a, pairs=a['pairs'][:2], outcome='interrupt'),
                                 dict(a, pairs=a['pairs'][2:], offset=2)]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dest = root/'reports'/'synthetic'
            run.publish(root/'run.json', {k: v for k, v in state.items() if k != 'attempts'})
            for seq, attempt in enumerate(state['attempts']):
                for j, g in enumerate(GPUS):
                    path = root/f'launch-{seq:04}'/g
                    path.mkdir(parents=True)
                    lc.write(path/'sample.json', {s: digest(s) for s in SUITES})
                    for i, pair in enumerate(attempt['pairs'], attempt['offset']):
                        w = pair[j]
                        for r in w['rows']:
                            r['input'] = inputs[r['case']]
                        if not w['fixed']:
                            private = v.private_record(w, predictions(w), state['reviewed'], attempt['round'], g, i)
                            lc.write(path/f'answers-{i}.json', private)
                run.checkpoint(root, seq, attempt)
            restored = run.completed(root, spec)
            answers, ids = v.collect(root, restored, complete=True)
            self.assertEqual(sum(map(len, answers.values())), 3400)
            self.assertEqual(len(ids), 5)
            self.assertEqual(v.PAIRS['A_C'], ((0, 1), (3, 0)))
            with patch.object(run, 'checkouts', return_value=state['commits']), \
                    patch.object(run, 'worker', side_effect=AssertionError), \
                    patch.object(scoring, 'score', side_effect=[ValueError('failed'), cells()]), \
                    contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(ValueError, 'failed'):
                    run.finalize(root, dest, restored, spec)
                self.assertFalse(dest.exists())
                with patch.object(run, 'sources', return_value={}):
                    run.finalize(root, dest, restored, spec)
            text = report.verify(dest, spec)
            self.assertIn('850/850', text)
            self.assertIn('0/850', text)
            self.assertNotIn('Accuracy was not scored', text)
            self.assertNotIn(b'PRIVATE_SYNTHETIC', (dest/'result.json').read_bytes())
            (dest/'summary.md').write_text('tampered')
            with self.assertRaises(ValueError):
                report.verify(dest, spec)
            path = root/'launch-0000/2/answers-0.json'
            item = lc.read(path)
            item['data']['predictions'][0]['raw'] = 'tampered'
            path.write_bytes(lc.canonical(item))
            with self.assertRaises(ValueError):
                v.collect(root, restored, complete=True)


if __name__ == '__main__':
    unittest.main()
