"""CPU-only checks of the r10 route and shared time budget."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from . import analysis, protocol, worker, run
from .test_exp029b import fixture
from integration.exp029 import adapter, contract as c
from integration.exp029.contract import digest, p, population


class TestR10(unittest.TestCase):
    def test_replay_rejects_policy_drift(self):
        state = fixture(True)
        spec = state['spec']
        passes, index, _, _ = analysis.replay(state, spec)
        self.assertEqual(index, 6)
        groups = protocol.group_windows(passes)
        self.assertEqual(list(groups), list('ABCDEF'))
        for windows in groups.values():
            cases = [r['case'] for win in windows for r in win['rows']]
            self.assertEqual(len(cases), 850)
            self.assertEqual(set(cases), population().keys())
        r = state['attempts'][4]['pairs'][0][0]['rows'][0]
        for key, value in [('retained', [1]*3), ('ranks', [999]*3), ('selector', 10),
                           ('cache', digest('bad')), ('calls', {}), ('kv_bytes', 0)]:
            with patch.dict(r, {key: value}), self.assertRaises(ValueError):
                analysis.check_row(r, r['case'], None, 'E', 1024)
        with self.assertRaises(ValueError):
            analysis.check_row(r, r['case'], None, 'B', 1024)
        with patch.dict(state['attempts'][3], {'round': 0}), self.assertRaises(ValueError):
            analysis.replay(state, spec)
        with patch.dict(spec, {'seconds_per_gpu': 30000}), patch.dict(state, {'reviewed': digest(spec)}), self.assertRaises(ValueError):
            analysis.replay(state, spec)

    def test_input_identity(self):
        a = dict(requested_method='baseline', requested_retention=1.)
        b = dict(requested_method='sparsevlm', requested_retention=.1)
        def receipt(adapt):
            meta = dict(adaptation=adapt)
            return meta, dict(sampling=p.digest(meta), tensors={'_video_adaptation': p.digest(adapt)})
        self.assertEqual(worker.normalized_witness(*receipt(b), 'E'), p.digest(receipt(a)[1]))
        with self.assertRaises(ValueError):
            worker.normalized_witness(*receipt(b), 'B')
        old = dict(_video_adaptation=dict(b, requested_retention=.05))
        with patch.object(worker, 'r5_inputs', return_value={'n': digest(old)}):
            self.assertEqual(worker.input_digest('n', dict(_video_adaptation=b), 'F'),
                             worker.input_digest('n', dict(_video_adaptation=a), 'C'))

    def test_budget_carries_across_stages_and_scoring(self):
        spec = dict(with_r10=True, budget_seconds=86400)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            with patch.object(run.time, 'monotonic', side_effect=[0., 46800., 90000., 129590.]):
                with run.session(root, spec) as first:
                    self.assertEqual(first, 86400.)
                with self.assertRaises(InterruptedError), run.session(root, spec) as second:
                    self.assertEqual(second-90000, 39600.)
                    raise InterruptedError
            with self.assertRaises(ValueError), run.session(root, spec):
                self.fail('Budget reset after interruption')
            with self.assertRaises(ValueError), run.session(root, dict(spec, budget_seconds=90000)):
                self.fail('Changed plan allowed')

    def test_r10_decoder_with_cpu_blocks(self):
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
                import contextlib
                inputs = dict(input_ids=torch.zeros((1, length)), _video_adaptation=dict(temporal_groups=case['groups']))
                with patch.object(rt, 'validate_video_inputs'), patch.object(rt, 'vision', return_value=contextlib.nullcontext()), \
                        patch.object(rt, 'prepare_features', return_value=features), \
                        patch.object(rt, 'device_features', return_value=features):
                    ids, row = worker.measured((model, {}), 'D', inputs, policy,
                        video_trial_inputs.CANDIDATES['features'], 1000, c.PROBES[0], 2, queries)
                self.assertEqual(ids.numel(), 2)
                self.assertEqual(row['calls']['selector'], 3)
                ref = analysis.pruned(c.PROBES[0], 2, 'D', row['raters'], row['ranks'])
                self.assertEqual(row['retained'], ref['retained'])
                self.assertEqual(row['cache'], ref['cache'])
