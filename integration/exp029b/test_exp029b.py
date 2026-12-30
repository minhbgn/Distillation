"""Local-only tests. Synthetic predictions and mock devices, no weights or benchmark media."""
import contextlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import analysis, report, run, worker, protocol, scoring
from integration.exp029 import test_exp029
from integration.exp029.contract import digest, lc, population, GPUS, SUITES
from integration.exp029.scored import test_scored, protocol as scored


def fixture(joint=False):
    state = test_exp029.fixture()
    spec = state['spec']
    spec.update(seconds_per_gpu=86400, sources={}, inputs=state['attempts'][0]['headers'][0]['inputs'])
    spec.update(rounds=list(protocol.ROUNDS), score_sets=list(protocol.ARMS), half_by_gpu={'2': 0, '4': 1})
    if joint:
        spec.update(with_r10=True, rounds=list(protocol.ALL_ROUNDS), score_sets=list(protocol.ALL_ARMS),
                    budget_seconds=86400)
    state['reviewed'] = digest(spec)
    templates = state.pop('attempts')
    state['attempts'] = []
    for i, arms in enumerate(spec['rounds']):
        streams = [templates[0], templates[3]]
        headers = [dict(src['headers'][j], arm=arms[j]) for j, src in enumerate(streams)]
        pairs = []
        for left, right in zip(streams[0]['pairs'], streams[1]['pairs'], strict=True):
            pair = [dict(win, rows=[dict(r) for r in win['rows']]) for win in (left[0], right[1])]
            for j, win in enumerate(pair):
                win['seconds'] /= dict(A=1., B=1.03, C=.99, D=2., E=2.02, F=1.99)[arms[j]]
            pairs.append(pair)
        state['attempts'].append(dict(templates[0], round=i, headers=headers, pairs=pairs))
    for a in state['attempts']:
        for j, h in enumerate(a['headers']):
            h['checks'] = [dict(check) for check in h['checks']]
            arm = h['arm']
            for gate in h['checks']:
                del gate['lineage']
                if arm in protocol.R10:
                    ref = analysis.pruned(gate['case'], 2, arm, 3, [1]*3)
                    gate.update(raters=3, ranks=[1]*3, retained=ref['retained'], kv_bytes=ref['kv_bytes'],
                                lineage=digest(arm))
                else:
                    ref = analysis.dense(gate['case'], 2, arm)
                gate.update(errors=[0., 0.], calls=ref['calls'], cache=ref['cache'])
            for pair in a['pairs']:
                for r in pair[j]['rows']:
                    for k in ('raters', 'layers', 'selector', 'stages', 'visual_token_layers', 'lineage', 'kv'):
                        del r[k]
                    if arm in protocol.R10:
                        r.update(analysis.pruned(r['case'], r['steps'], arm, 3, [1]*3))
                        r.update(raters=3, ranks=[1]*3, selector=.01, lineage=digest(arm), prefill=.04, model=.17)
                    else:
                        r.update(analysis.dense(r['case'], r['steps'], arm))
                        r['model'] = .23 if arm == 'A' else .25
    return state


class Test029B(unittest.TestCase):
    def test_input_normalization(self):
        a = dict(requested_method='baseline', requested_retention=1., temporal_groups=1)
        x = dict(_video_adaptation=a, pixels='tensor')
        old = dict(x, _video_adaptation=dict(a, requested_method='sparsevlm', requested_retention=.05))
        with patch.object(worker, 'r5_inputs', return_value={'n': digest(old)}):
            self.assertEqual(worker.input_digest('n', x), digest(x))
            for bad in (old, dict(x, pixels='changed')):
                with self.assertRaises(ValueError):
                    worker.input_digest('n', bad)

    def test_dense_dispatch_and_model_timer(self):
        import torch
        name = 'tempcompass-0'
        case = population()[name]
        n, text = case['original_input_visual_tokens'], case['input_text_tokens']
        chunks, tail = divmod(n+text, 512)
        audit = dict(fused_calls=5, optimized_calls=2)
        def generate(*args):
            audit['fused_calls'] += 196*(chunks+bool(tail)+1)
            audit['optimized_calls'] += 196*chunks
            return torch.tensor([[7, 151645]]), dict(input_visual_tokens=n, input_text_tokens=text,
                decoder_layer_visual_tokens=[n]*28, cache_lengths_by_step=[[n+text+i]*28 for i in range(2)],
                final_kv_bytes=(n+text+1)*28*4096, model_seconds=.42, vision_and_embedding_seconds=.1,
                staging_seconds_before_decoder=.01, prefill_seconds=.2, decode_seconds=.03)
        with patch.object(worker, 'generate', side_effect=generate):
            _, row = worker.measured((None, audit), 'C', None, {}, None, 1, name, None)
        self.assertEqual(row['model'], .42)
        self.assertEqual(row['calls']['optimized'], 196*chunks)
        self.assertEqual(row['calls']['selector'], 0)
        with patch.object(worker, 'generate', return_value=generate()), self.assertRaises(ValueError):
            worker.measured((None, audit), 'C', None, {}, None, 1, name, None)

    def test_answer_capture_and_fixed_exclusion(self):
        import torch
        name = 'tempcompass-0'
        model = SimpleNamespace(lm_head=torch.nn.Identity())
        proc = SimpleNamespace(tokenizer=SimpleNamespace(decode=lambda *a, **kw: 'private answer'))

        class Batch(dict):
            def to(self, device):
                return self

        def fake_measure(*args):
            model.lm_head(torch.tensor([1., 0.]))
            return torch.tensor([[7, 151645]]), dict(model=.1)

        with patch.object(worker, 'input_digest', return_value=digest(name)), \
                patch.object(worker, 'measured', side_effect=fake_measure), \
                patch.multiple(torch.cuda, empty_cache=lambda: None, synchronize=lambda: None,
                               reset_peak_memory_stats=lambda: None, max_memory_allocated=lambda: 1,
                               max_memory_reserved=lambda: 2):
            for fixed in (None, 2):
                win, answers = worker.window((model, {}, proc, None), 'A', lambda *a: (Batch(), 0., None),
                                             [name], fixed, {}, None, 3, None)
                self.assertEqual(len(answers), int(fixed is None))
                self.assertNotIn('private answer', str(win))
                self.assertEqual(win['rows'][0]['model'], .1)
                if fixed is None:
                    self.assertEqual(answers[0]['raw'], 'private answer')
                    self.assertEqual(answers[0]['tokens'], [7, 151645])

    def test_budget(self):
        spec = dict(seconds_per_gpu=86400)
        self.assertEqual(run.budget(0, 720, spec), 43200)
        self.assertEqual(run.budget(86300, 720, spec), 100)
        for elapsed, minutes in ((86400, 1), (0, 0), (0, 1441)):
            with self.assertRaises(ValueError):
                run.budget(elapsed, minutes, spec)
        for hours in (0, 25, True):
            with self.assertRaises(ValueError):
                protocol.plan(hours)

    def test_drift_and_mismatches(self):
        state = fixture()
        spec = state['spec']
        first = state['attempts'][0]
        row = first['pairs'][0][0]['rows'][0]
        for obj, key, bad in [(row,'kv_bytes',0), (row,'calls',{}), (row,'visual',1), (row,'model',.01),
                              (row,'model',.31), (row,'raw','private'), (row,'input',digest('drift')),
                              (first['headers'][0],'inputs',{}), (first,'elapsed',86401)]:
            with patch.dict(obj, {key: bad}), self.assertRaises(ValueError):
                analysis.replay(state, spec)
        windows = [first['pairs'][0][0]]
        other = dict(windows[0], rows=[dict(r, steps=3) for r in windows[0]['rows']])
        changed, ratio, wall = report.compare(windows, [other])
        self.assertGreater(changed, 0)
        self.assertEqual(ratio, 1)
        self.assertIsNone(wall)
        state['attempts'].pop()
        with self.assertRaises(ValueError):
            analysis.replay(state, spec)

    def test_cpu_score_replays_thirty_cells(self):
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
        answers = {label: {name: dict(raw=label+'-'+name) for name in population()} for label in protocol.ALL_ARMS}
        seen = []

        def evaluate(model, tasks, **kwargs):
            suite, = tasks
            names = scoring.ordered_cases(suite)
            label = list(protocol.ALL_ARMS)[len(seen) % 6]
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
        scored.sample()
        with TemporaryDirectory() as temp, patch.dict(sys.modules, modules), \
                patch.object(lmms, 'source_check', return_value='pinned'), \
                patch.object(lmms, 'environment', return_value={'packages': {}}), \
                patch.object(lmms, 'video_task', side_effect=lambda s, *_: s), \
                patch.object(lmms, 'validate_result', side_effect=validate), \
                patch.object(w, 'resolved_rows', return_value=([], {})), \
                patch.object(w, 'rendered_rows', side_effect=rendered), \
                patch.object(scoring.p, 'digest', side_effect=lambda name: population()[name]['prompt_sha256']), \
                patch.object(scoring, 'load_videommmu_scorers', return_value={}), \
                contextlib.redirect_stdout(io.StringIO()):
            spec = dict(harness='pinned', device=dict(packages={}), cap=256, score_sets=list(protocol.ALL_ARMS))
            result = scoring.score(Path(temp), spec, answers, identities)
            self.assertEqual(len(set(seen)), 30)
            self.assertEqual(scoring.score(Path(temp), spec, answers, identities), result)
            self.assertEqual(len(seen), 30)
            self.assertEqual(sum(sum(c['correct'].values()) for arm in result.values()
                                 for c in arm.values()), 5100)

    def test_three_pass_schedule(self):
        state = fixture()
        spec = state['spec']
        passes, index, _, _ = analysis.replay(state, spec)
        self.assertEqual(index, 3)
        groups = protocol.group_windows(passes)
        self.assertEqual(set(groups), {'A', 'B', 'C'})
        for wins in groups.values():
            names = [row['case'] for win in wins for row in win['rows']]
            self.assertEqual(len(names), 850)
            self.assertEqual(set(names), population().keys())
        for j in range(2):
            self.assertEqual([a['headers'][j]['arm'] for a in state['attempts']],
                             list(('ABC', 'CBA')[j]))
        with self.assertRaises(ValueError):
            run.supervise(None, None, spec, None, 3, 0, 0, {})
        with patch.dict(state['attempts'][0]['headers'][1], arm='A'), self.assertRaises(ValueError):
            analysis.replay(state, spec)

    def test_interruption_and_scoring_retry(self):
        self.retry(False)

    def test_joint_interruption_and_scoring_retry(self):
        self.retry(True)

    def retry(self, joint):
        state = fixture(joint)
        spec = state['spec']
        stage = 3 if joint else 0
        a = state['attempts'][stage]
        state['attempts'][stage:stage+1] = [
            dict(a, pairs=a['pairs'][:2], outcome='interrupt', status=[-15, -15]),
            dict(a, pairs=a['pairs'][2:], offset=2)]
        fake = test_scored.cells()
        cells = dict(A=fake['A_B'], B=fake['B'], C=fake['C'])
        if joint:
            cells.update({key: cells[arm] for key, arm in protocol.R10.items()})
        identities = {s: v['sample'] for s,v in protocol.history()['scores']['B'].items()}
        for suites in cells.values():
            for s in SUITES:
                suites[s]['sample'] = identities[s]
        with TemporaryDirectory() as temp:
            root = Path(temp)
            dest = root/'reports'/'test'
            run.publish(root/'run.json', {k: v for k, v in state.items() if k != 'attempts'})
            for seq, attempt in enumerate(state['attempts']):
                for j, g in enumerate(GPUS):
                    path = root/f'launch-{seq:04}'/g
                    path.mkdir(parents=True)
                    lc.write(path/'sample.json', identities)
                    for i, pair in enumerate(attempt['pairs'], attempt['offset']):
                        w = pair[j]
                        if w['fixed'] is None:
                            private = protocol.private_record(w, test_scored.predictions(w), state['reviewed'],
                                                            attempt['round'], g, i)
                            lc.write(path/f'answers-{i}.json', private)
                run.checkpoint(root, seq, attempt)
            restored = run.completed(root, spec)
            answers, _ = protocol.collect(root, restored, complete=True)
            self.assertEqual(sum(map(len, answers.values())), 5100 if joint else 2550)
            self.assertEqual(answers.keys(), cells.keys())
            with patch.object(run, 'checkouts', return_value=state['commits']), \
                    patch.object(run, 'worker', side_effect=AssertionError), \
                    patch.object(run.scoring, 'score', side_effect=[ValueError('failed'), cells]), \
                    patch.object(run, 'sources', return_value={}), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(ValueError, 'failed'):
                    run.finalize(root, dest, restored, spec)
                self.assertFalse(dest.exists())
                run.finalize(root, dest, restored, spec)
            text = report.verify(dest, spec)
            if joint:
                self.assertIn('All 6 rounds completed', text)
                self.assertIn('LightCompress W8A8 r10', text)
                self.assertIn('1.3529×', text)
            expected = ('0.9200×', '1.03000×', '0.99000×', '418/850', '417/850')
            for word in ('850/850', '0/850', *expected):
                self.assertIn(word, text)
            self.assertNotIn(b'PRIVATE_SYNTHETIC', (dest/'result.json').read_bytes())
            (dest/'summary.md').write_text('tampered')
            with self.assertRaises(ValueError):
                report.verify(dest, spec)
            path = root/'launch-0000/2/answers-0.json'
            corrupt = lc.read(path)
            corrupt['data']['predictions'][0]['raw'] = 'corrupt'
            path.write_bytes(lc.canonical(corrupt))
            with self.assertRaises(ValueError):
                protocol.collect(root, restored, complete=True)


if __name__ == '__main__':
    unittest.main()
