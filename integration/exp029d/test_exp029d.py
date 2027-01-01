"""Offline protocol tests. Fixtures never leave a temporary directory."""
from copy import deepcopy
import contextlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from integration.exp029 import adapter, contract as c
from integration.exp029.contract import digest, p, population
from integration.exp029b import worker as historical
from . import analysis, protocol, report, run, worker


def fixture():
    """Adapt the returned C schedule in memory to exercise the new verifier without GPUs."""
    prior = protocol.reference()
    spec = deepcopy(prior['timing']['spec'])
    spec.update(rounds=list(protocol.ROUNDS), score_sets=list(protocol.ARMS),
                selector=dict(spec['methods']['r10'], retention=c.RATIO),
                seconds_per_gpu=25200, budget_seconds=25200, devices=prior['timing']['devices'])
    attempts = deepcopy(prior['timing']['attempts'][3:])
    for i, attempt in enumerate(attempts):
        attempt['round'] = i
        for j, h in enumerate(attempt['headers']):
            arm = h['arm'] = protocol.ROUNDS[i][j]
            h['pilot'] = []
            if i == j == 0:
                for name in protocol.CHECKS:
                    for value in (protocol.bc.RATIO, c.RATIO):
                        r = protocol.corresponding(arm, value)[name]
                        record = {k: r[k] for k in ('case','peak','vision','staging','prefill','selector','decode',
                                                     'visual','text','raters','lineage','kv_bytes','cache','calls','output')}
                        record.update(retention=value, input=protocol.controls()['bc','A'][name]['input'],
                                      model=sum(r[k] for k in analysis.PHASES))
                        if 'stages' in r:
                            record.update(ranks=[s['rank'] for s in r['stages']], retained=[s['after'] for s in r['stages']])
                        else:
                            record.update(ranks=r['ranks'], retained=r['retained'])
                        h['pilot'].append(record)
            for check in h['checks']:
                check.update(analysis.pruned(check['case'], 2, arm, check['raters'], check['ranks'], c.RATIO))
                del check['visual'], check['text']
            for pair in attempt['pairs']:
                win = pair[j]
                win.update(drain=0.)
                for row in win['rows']:
                    row.update(analysis.pruned(row['case'], row['steps'], arm, row['raters'], row['ranks'], c.RATIO))
                    row.update(prep=dict(media=0., probe=0., geometry=0., reopen=0., decode=row['cpu'],
                                         resize=0., stack=0., processor=0., total=row['cpu']),
                               transfer=0., output_text=0.)
    return dict(prior['timing'], spec=spec, attempts=attempts, reviewed=digest(spec))


class TestRetention(unittest.TestCase):
    def test_parameter(self):
        for v in [0., 1., -.1, 1.01, True, float('inf'), float('nan'), '0.05']:
            with self.assertRaises(ValueError):
                protocol.retention(v)
        for v in [.05, .1, .25]:
            self.assertEqual(protocol.retention(v), v)

    def test_inputs(self):
        old = dict(requested_method=c.METHOD, requested_retention=c.RATIO)
        expected = digest(dict(_video_adaptation=old))
        with patch.object(worker, 'r5_inputs', return_value={'x': expected}):
            for ratio in (.05, .1, .25):
                receipt = dict(_video_adaptation=dict(old, requested_retention=ratio))
                self.assertEqual(worker.input_digest('x', receipt, ratio),
                    digest(dict(_video_adaptation=dict(requested_method='baseline', requested_retention=1.))))
                with self.assertRaises(ValueError):
                    worker.input_digest('x', receipt, ratio/2)
                with self.assertRaises(ValueError):
                    worker.input_digest('x', dict(receipt, pixels='changed'), ratio)

    def test_budget_and_resume(self):
        spec = dict(budget_seconds=25200)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            with patch.object(run.time, 'monotonic', side_effect=[0., 20000., 30000., 35200.]):
                with run.session(root, spec) as first:
                    self.assertEqual(first, 25200)
                with self.assertRaises(InterruptedError), run.session(root, spec) as second:
                    self.assertEqual(second-30000, 5200)
                    raise InterruptedError
            with self.assertRaises(ValueError), run.session(root, spec):
                self.fail('Cumulative cap reset')

    def test_bundle_and_recovery(self):
        state = fixture()
        spec = state['spec']
        pilot = state['attempts'][0]['headers'][0]['pilot']
        row = state['attempts'][0]['pairs'][0][0]['rows'][0]
        for target, change in [(row, dict(retained=[1]*3)), (row, dict(input=digest('bad'))),
                               (pilot[-1], dict(output=digest('bad'))), (row, dict(kv_bytes=0)),
                               (row, dict(selector=1e6)), (row, dict(prep={})), (row, dict(transfer=-1))]:
            with patch.dict(target, change), self.assertRaises(ValueError):
                analysis.replay(state, spec)
        first = state['attempts'][0]
        interrupted = dict(first, outcome='interrupt', pairs=first['pairs'][:2], status=[None, None])
        partial = dict(state, attempts=[interrupted])
        self.assertEqual(analysis.replay(partial, spec, complete=False)[1:3], (0, 2))
        with self.assertRaises(ValueError):
            analysis.replay(partial, spec)
        with patch.dict(spec['selector'], retention=.1), patch.dict(state, reviewed=digest(spec)), self.assertRaises(ValueError):
            analysis.replay(state, spec)
        scores = {k: protocol.reference()['scores'][k] for k in protocol.ARMS}
        with TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            path = Path(folder)
            report.export(path, path/'numeric', state, scores, spec)
            body = report.verify(path/'numeric', spec)
            self.assertIn('Model ratio', body)
            self.assertIn('Observed wall ratio', body)
            self.assertIn('videommmu_comprehension-224', body)
            (path/'numeric/summary.md').write_text('broken')
            with self.assertRaises(ValueError):
                report.verify(path/'numeric', spec)

    def test_configurable_decoder_matches_grace_r10(self):
        # Exercise GRACE's real segmentation, selection, DeepStack and per-layer
        # cache validation. Replace only the Transformer primitives and weights.
        import sys
        import torch
        from types import ModuleType
        from evaluation.protocols import video_trial_inputs
        class Cache:
            def __init__(self, config):
                self.layers = [SimpleNamespace(keys=None) for _ in range(28)]
            def get_seq_length(self, i):
                keys = self.layers[i].keys
                return 0 if keys is None else keys.shape[-2]
        class Block(torch.nn.Module):
            def __init__(self, i):
                super().__init__()
                self.i = i
                self.input_layernorm = torch.nn.Identity()
                self.self_attn = SimpleNamespace(q_proj=torch.nn.Identity(), q_norm=torch.nn.Identity(),
                                                head_dim=4, num_key_value_groups=1, scaling=.5)
            def forward(self, x, past_key_values, **kwargs):
                layer = past_key_values.layers[self.i]
                length = past_key_values.get_seq_length(self.i)+x.shape[1]
                layer.keys = x.new_ones(1, 1, length, 4)
                layer.values = x.new_zeros(1, 1, length, 2044)
                return self.self_attn.q_proj(x)
        modules = {name: ModuleType(name) for name in (
            'transformers', 'transformers.cache_utils', 'transformers.models.qwen3_vl.modeling_qwen3_vl')}
        modules['transformers'].__version__ = '5.9.0'
        modules['transformers.cache_utils'].DynamicCache = Cache
        modules['transformers.cache_utils'].DynamicLayer = object
        modules['transformers.models.qwen3_vl.modeling_qwen3_vl'].apply_rotary_pos_emb = lambda a,b: (a,b)
        embedding = torch.nn.Embedding(3, 4, dtype=torch.bfloat16)
        decoder = SimpleNamespace(embed_tokens=embedding, layers=[Block(i) for i in range(28)],
            rotary_emb=lambda x,pos: (), norm=torch.nn.Identity(), config=SimpleNamespace(_attn_implementation='sdpa'),
            _deepstack_process=lambda x,mask,level: x)
        model = SimpleNamespace(model=SimpleNamespace(language_model=decoder, get_input_embeddings=lambda:embedding),
            training=False, config=SimpleNamespace(text_config=SimpleNamespace(max_position_embeddings=131072)),
            generation_config=SimpleNamespace(eos_token_id=0), lm_head=lambda x: torch.tensor([[[1., 0.]]]))
        case = population()[c.PROBES[0]]
        n = case['original_input_visual_tokens']
        length = n + case['input_text_tokens']
        features = (torch.ones(1, length, 4, dtype=torch.bfloat16), torch.arange(length).expand(3, 1, -1),
                    torch.arange(length)[None] < n, [torch.ones(n, 4, dtype=torch.bfloat16) for _ in range(3)])
        policy = dict(feature_reduction=p.read(p.EXP/'feature_reduction.json'))
        with patch.dict(sys.modules, modules), torch.no_grad(), adapter.query_dispatch(model,'A') as queries:
            import importlib
            rt = importlib.import_module('evaluation.protocols.video_trial_runtime')
            with patch.object(rt, 'chunk_attention_mask', return_value=(None, False)):

                def invoke(ratio, original=False):
                    inputs = dict(input_ids=torch.zeros((1, length)), _video_adaptation=dict(
                        temporal_groups=case['groups'], requested_retention=ratio, requested_method=c.METHOD))
                    batch = (*features[:3], list(features[3]))
                    with patch.object(rt, 'validate_video_inputs'), patch.object(rt, 'vision', return_value=contextlib.nullcontext()), \
                            patch.object(rt, 'prepare_features', return_value=batch), \
                            patch.object(rt, 'device_features', return_value=batch):
                        args = (inputs, policy, video_trial_inputs.CANDIDATES['features'], 1000, c.PROBES[0], 2, queries)
                        if original:
                            ids, row = historical.measured((model, {}), 'D', *args)
                        else:
                            ids, row = worker.measured((model, {}), 'A', *args, ratio)
                    self.assertEqual(batch[3], [None]*3)
                    self.assertEqual(ids.numel(), 2)
                    ref = analysis.pruned(c.PROBES[0], 2, 'A', row['raters'], row['ranks'], ratio)
                    for key in ref:
                        self.assertEqual(row[key], ref[key])
                    return {k: row[k] for k in (*ref, 'lineage', 'ranks', 'raters')}
                ten = invoke(.1)
                self.assertEqual(ten, invoke(.1, True))
                self.assertLess(invoke(.05)['retained'][0], ten['retained'][0])
                self.assertGreater(invoke(.25)['retained'][0], ten['retained'][0])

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
                win, answers = worker.window((model, {}, proc, None), 'A', lambda *a: (Batch(), dict(total=0.), None),
                                             [name], fixed, {}, None, 3, None, [], .05)
                self.assertEqual(len(answers), int(fixed is None))
                self.assertNotIn('private answer', str(win))
                self.assertEqual(win['rows'][0]['model'], .1)
                if fixed is None:
                    self.assertEqual(answers[0]['raw'], 'private answer')
                    self.assertEqual(answers[0]['tokens'], [7, 151645])

    def test_prep_forwards_ratio(self):
        from threading import Event
        from . import runtime
        for v in (.05, .1, .25):
            a = dict(requested_method=c.METHOD, requested_retention=v)
            with patch.object(runtime.cpu, 'local_video', return_value=contextlib.nullcontext('mock')), \
                    patch.object(runtime.cpu, 'build', return_value=({'_video_adaptation': a},
                                                                   {'adaptation': a})) as build:
                _, meta, _, _ = runtime.prepare(None, {'asset': 'mock'}, dict(video_fps=2, max_new_tokens=256),
                                               runtime.cpu.CANDIDATES['threads-2'], Event(), v)
                self.assertEqual(build.call_args.args[4:6], (c.METHOD, v))
                self.assertEqual(meta['adaptation']['requested_retention'], v)
