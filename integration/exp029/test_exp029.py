"""CPU-only paired replay, selector and supervision tests. No GPU or model assets."""
import contextlib
import io
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import adapter, analysis, contract as c, run
from .contract import digest, lc, p, population, schedule


def synthetic(name, fixed, arm):
    case = population()[name]
    visual, text = case['original_input_visual_tokens'], case['input_text_tokens']
    steps = fixed or 2
    layers, stages = [visual]*28, []
    for i in c.LAYERS:
        n = layers[i]
        drop = int(.95*(n-1))
        recycle = min(drop, int(drop*.3)+1)
        merged = min(recycle, int(recycle*.1)+1)
        after = n-drop+merged
        stages.append(dict(layer=i, rank=1, before=n, kept=n-drop, recycled=recycle, merged=merged, after=after))
        layers[i+1:] = [after]*(27-i)
    lengths = [n+text for n in layers]
    kv = [n+steps-1 for n in lengths]
    return dict(case=name, visual=visual, text=text, layers=layers, raters=3, stages=stages,
                visual_token_layers=sum(layers), steps=steps, stop='fixed' if fixed else 'eos',
                input=digest(name), output=digest(steps), lineage=digest(layers), kv=kv, kv_bytes=sum(kv)*4096,
                cache=digest([[x+i for x in lengths] for i in range(steps)]),
                calls=adapter.dispatch(arm, lengths, 3, steps), peak=100, reserved=200, wait=.02, cpu=.1,
                vision=.1, staging=.01, prefill=.1, selector=.02, decode=.01, ttft=.23, request=.3)


def fixture():
    spec = dict(device=dict(limit=1024), pins=dict(GRACE='1'*40, LLMC='2'*40), margin=1.02)
    state = dict(spec=spec, reviewed=digest(spec), commits=dict(spec['pins'], Distillation='3'*40),
                 devices={g: digest(g) for g in c.GPUS}, attempts=[])
    for i, arms in enumerate(c.ROUNDS):
        headers = []
        for g, arm in zip(c.GPUS, arms, strict=True):
            checks = [dict(case=n, peak=1, errors=[0]*4, lineage=digest(n), cache=digest(n),
                           calls=synthetic(n, 2, arm)['calls']) for n in c.PROBES]
            headers.append(dict(gpu=g, uuid=digest(g), arm=arm, load=1, warmup=1,
                                inputs={k: digest(k) for k in c.CASES}, checks=checks))
        pairs = []
        for j, (names, fixed) in enumerate(schedule(i//2)):
            pair = []
            for slot, arm in enumerate(arms):
                # Asymmetric controls expose wrong-GPU pooling.
                seconds = len(names)*[1., 2.][slot] / dict(A=1, B=1.03, C=.99)[arm]
                pair.append(dict(start=1+j*150., seconds=seconds, cpu_seconds=.2, fixed=fixed,
                                 rows=[synthetic(n, fixed, arm) for n in names]))
            pairs.append(pair)
        state['attempts'].append(dict(round=i, offset=0, elapsed=7500, outcome='ok', status=[0, 0],
            device=[100]*2, host=[123]*2, samples=[123]*2, headers=headers, pairs=pairs))
    return state


def waiting_worker(path, args, spec, gpu, arm, uuid, cpus, barrier, *rest):
    os.setsid()
    if gpu == '4':
        os._exit(3)
    barrier.wait()


class TestExperiment(unittest.TestCase):
    def test_population_and_windows(self):
        halves = []
        for order in (0, 1):
            names = []
            for group, fixed in schedule(order):
                self.assertEqual(len({population()[k]['suite'] for k in group}), 1)
                if not fixed:
                    names.extend(group)
                    self.assertLessEqual(sum(population()[k]['original_input_visual_tokens'] for k in group), 360000)
            self.assertEqual(len(set(names)), 425)
            for suite, n in c.SUITES.items():
                self.assertEqual(sum(population()[k]['suite'] == suite for k in names), n//2)
            halves.extend(names)
        self.assertEqual(len(set(halves)), 850)
        self.assertIn([[c.SPECIAL], None], schedule(1))
        self.assertEqual([len(schedule(i)) for i in (0, 1)], [48, 48])

    def test_witness_normalization(self):
        def make(method, ratio):
            a = dict(requested_method=method, requested_retention=ratio)
            meta = dict(adaptation=a)
            receipt = dict(sampling=p.digest(meta), tensors=dict(_video_adaptation=p.digest(a), pixels='same'))
            return meta, receipt
        expected = p.digest(make('baseline', 1.)[1])
        meta, receipt = make('sparsevlm', .05)
        self.assertEqual(adapter.witness(meta, receipt, expected), p.digest(receipt))
        with self.assertRaises(ValueError):
            adapter.witness(*make('sparsevlm', .1), expected)
        receipt['tensors']['pixels'] = 'different'
        with self.assertRaises(ValueError):
            adapter.witness(meta, receipt, expected)

    def test_r5_decoder_with_cpu_blocks(self):
        # Exercise GRACE's real segmentation, selection, DeepStack and per-layer
        # cache validation. Replace only the Transformer primitives and weights.
        import sys
        import torch
        from types import ModuleType
        from evaluation.protocols import video_trial_inputs
        from .worker import measured_decode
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
                ids, trace, receipt = measured_decode((model, {}), 'A', queries, features, policy,
                    video_trial_inputs.CANDIDATES['features'], 1000, c.PROBES[0], 2)
                self.assertEqual(ids.numel(), 2)
                self.assertEqual(trace['method_config']['retention'], .05)
                self.assertEqual(len(set(receipt['kv'])), 4)
                self.assertEqual(receipt['calls']['selector'], 3)
                ids, _ = adapter.decode(model, features, policy, video_trial_inputs.CANDIDATES['features'],
                                        1000, None)
                self.assertEqual(ids.numel(), 1)

    def test_real_rank_compaction(self):
        import torch
        from evaluation.protocols import video_reducers as r
        config = r.config_from_policy(c.METHOD, c.RATIO, p.read(p.EXP/'feature_reduction.json'))
        priority = torch.ones((2, 40))
        kept, groups, evidence = r.sparse_selection(priority, torch.arange(80.).reshape(40, 2), config)
        self.assertEqual((evidence['priority_rank'], len(kept), len(groups)), (1, 3, 2))
        hidden = torch.arange(86.).reshape(1, 43, 2)
        pos = torch.arange(129).reshape(3, 1, 43)
        mask = torch.ones(1, 43, dtype=torch.bool)
        mask[0, [0, 19, 42]] = False
        deep = [None, None, torch.arange(80.).reshape(40, 2)]
        out, ids, anchors = r.compact_video(hidden, (hidden, pos, mask, deep), kept, groups, 1)
        self.assertEqual(ids[~out[2][0]].tolist(), [0, 19, 42])
        self.assertTrue(torch.equal(out[1], pos[..., ids]))
        for center, members in groups:
            self.assertIn(center, members)
            self.assertTrue(torch.equal(out[3][2][anchors.tolist().index(center)], deep[2][members].sum(0)))

    def test_selector_isolated(self):
        import torch
        class Query(torch.nn.Module):
            mode = 'shared'
            inputs = SimpleNamespace(index=0, source=None)
            def forward(self, x):
                return self.mode
        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.self_attn = SimpleNamespace(q_proj=Query())
            def forward(self, x):
                return self.self_attn.q_proj(x)
        layers = [Block() for _ in range(28)]
        model = SimpleNamespace(model=SimpleNamespace(language_model=SimpleNamespace(layers=layers)))
        x = torch.ones(1, 1, 4)
        with adapter.query_dispatch(model, 'B') as calls:
            self.assertEqual(layers[1](x), 'shared')
            self.assertEqual(layers[1].self_attn.q_proj(x), 'independent')
            self.assertEqual(calls, [[1, 1]])
            self.assertEqual(layers[1].self_attn.q_proj.mode, 'shared')

    def test_projection_accounting(self):
        lengths = [513]*28
        queries = [[layer, n] for layer in c.LAYERS for n in (8, 1)]
        b = dict(full=196, tail=3, decode=395, encode_full=112, encode_tail=3, encode_decode=227)
        counts = adapter.dispatch('B', lengths, 9, 2, (queries, b))
        self.assertEqual(counts['conversions'], 342)
        with self.assertRaises(ValueError):
            adapter.dispatch('B', lengths, 9, 2, (queries, dict(b, tail=0)))
        fast = dict(fused_calls=594, optimized_calls=196)
        adapter.dispatch('C', lengths, 9, 2, (queries, fast))
        with self.assertRaises(ValueError):
            adapter.dispatch('C', lengths, 9, 2, (queries, dict(fast, optimized_calls=0)))

    def test_stopping(self):
        self.assertEqual(adapter.stop_reason([1, 151645], None), 'eos')
        self.assertEqual(adapter.stop_reason([1]*256, None), 'cap')
        self.assertEqual(adapter.stop_reason([151645]*32, 32), 'fixed')
        for tokens, fixed in [([151645, 2], None), ([1], None), ([1]*31, 32)]:
            with self.assertRaises(ValueError):
                adapter.stop_reason(tokens, fixed)

    def test_full_replay_resume_and_publication(self):
        state = fixture()
        spec = state['spec']
        original = state['attempts'].pop(0)
        first = dict(original, pairs=original['pairs'][:2], elapsed=350, outcome='interrupt', status=[-15, -15])
        second = dict(original, offset=2, pairs=original['pairs'][2:])
        state['attempts'][:0] = [first, second]
        report = analysis.summary(state, spec)
        self.assertIn('B versus A · 1.03000×', report)
        self.assertIn('C versus A · 0.99000×', report)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dest = root/'report'
            with contextlib.redirect_stdout(io.StringIO()):
                run.export(root, dest, state, spec)
            self.assertEqual(run.verify(dest, spec), report)
            with (dest/'summary.md').open('a') as stream:
                stream.write('changed')
            with self.assertRaises(ValueError):
                run.verify(dest, spec)
        state['attempts'].pop()
        with self.assertRaises(ValueError):
            analysis.summary(state, spec)

    def test_drift(self):
        state = fixture()
        first = state['attempts'][0]
        row = first['pairs'][0][0]['rows'][0]
        for data, key, replacement in [(first['headers'][0], 'gpu', '4'), (row, 'kv', [0]*28),
                                        (first, 'offset', 1), (row, 'input', digest(0)),
                                        (row['stages'][0], 'rank', 99), (first, 'elapsed', 50000)]:
            original = data[key]
            data[key] = replacement
            with self.assertRaises(ValueError):
                analysis.replay(state, state['spec'])
            data[key] = original

    def test_unmatched(self):
        row = synthetic(c.PROBES[0], None, 'A')
        win = [dict(rows=[row], seconds=2)]
        for field, value in [('steps', 3), ('layers', [0]), ('lineage', digest('a'))]:
            other = [dict(rows=[dict(row, **{field: value})], seconds=1)]
            result = analysis.compare(win, other)
            self.assertEqual(result['ratio'], None if field == 'steps' else 2)
            self.assertEqual(result['work'], int(field == 'layers'))

    def test_budget_and_interrupt(self):
        self.assertEqual(run.budget(43100, 720), 100)
        self.assertEqual(run.budget(42000, 5), 300)
        with self.assertRaises(ValueError):
            run.budget(43200, 720)
        with self.assertRaises(TimeoutError):
            run.guards.check_stop([], time.monotonic()-1)
        with self.assertRaises(InterruptedError):
            run.guards.check_stop([1], time.monotonic()+30)

    def test_checkpoint_and_pack_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(ValueError):
                c.assets(Path(__file__), root, dict(device=dict(operators=dict(binary=c.sha(__file__)))))
            run.restore(root, dict(x=1))
            run.checkpoint(root, 0, dict(round=0))
            with self.assertRaises(FileExistsError):
                run.checkpoint(root, 0, dict(round=1))
            with self.assertRaises(ValueError):
                run.restore(root, dict(x=2))
            path = root/'attempt-0000.json'
            path.write_text(path.read_text().replace('"round":0','"round":1'))
            with self.assertRaises(ValueError):
                run.restore(root, dict(x=1))

    def test_lock_contention(self):
        import fcntl
        with tempfile.TemporaryDirectory() as folder:
            with patch('builtins.open', side_effect=lambda *a: Path(folder,'lock').open('a')):
                with Path(folder,'lock').open('a') as stream:
                    fcntl.flock(stream, fcntl.LOCK_EX)
                    with self.assertRaises(BlockingIOError), run.guards.allocation(c.GPUS, 48):
                        self.fail('Acquired busy host lock')

    def test_interrupted_launch_recovery(self):
        state = fixture()
        spec = state['spec']
        first = state.pop('attempts')[0]
        pair = first['pairs'][0]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run.restore(root, state)
            folder = root/'launch-0000'
            folder.mkdir()
            run.publish(folder/'begin.json', dict(allowed=500, wall=time.time()-180))
            for j, gpu in enumerate(c.GPUS):
                path = folder/gpu
                path.mkdir()
                lc.write(path/'header.json', first['headers'][j])
                lc.write(path/'window-0.json', pair[j])
            run.publish(folder/'accepted-000.json', dict(pair=digest(pair), host=[10]*2,
                                                         device=[10]*2, samples=[20]*2))
            partial = run.restore(root, state)
            _, index, offset, elapsed = analysis.replay(partial, spec, complete=False)
            self.assertEqual((index, offset), (0, 1))
            self.assertGreaterEqual(elapsed, 180)
            self.assertEqual(run.restore(root, state), partial)

    def test_session_timeout_checkpoint(self):
        state = fixture()
        spec = state['spec']
        state['attempts'] = []
        with tempfile.TemporaryDirectory() as tmp, patch.object(run, 'supervise', side_effect=TimeoutError):
            with self.assertRaises(TimeoutError):
                run.run_round(Path(tmp), None, state, None, 0, 0, time.monotonic()+100)
            self.assertEqual(state['attempts'][0]['outcome'], 'timeout')
            self.assertGreater(analysis.replay(state, spec, complete=False)[3], 0)

    def test_clock_and_tensor_witness(self):
        import torch
        from . import worker
        records = []
        class Inputs(dict):
            def to(self, device):
                return self
        head = torch.nn.Identity()
        def generate(*args):
            records.append('generate')
            head(torch.ones(1, 1, 2))
            trace = dict(prefill_seconds=.1, selector_seconds=.01, decode_seconds=.1)
            return torch.tensor([[151645]]), trace, {}
        def prepare(*args):
            records.append('read')
            return Inputs(x=torch.zeros(1)), .1, None
        def stamp():
            records.append('clock')
            return len(records)
        tok = SimpleNamespace(decode=lambda *a, **kw: records.append('decode'))
        task = SimpleNamespace(lm_head=head), {}, SimpleNamespace(tokenizer=tok), None
        barrier = SimpleNamespace(wait=lambda: records.append('barrier'))
        with patch.object(worker, 'monotonic', side_effect=stamp), patch.object(torch, 'cuda') as cuda, \
                patch.object(adapter, 'encode', return_value=(None, .1, .1)), \
                patch.object(worker, 'measured_decode', side_effect=generate), \
                patch.object(worker, 'tensor_receipt', side_effect=lambda x: records.append('hash')):
            cuda.synchronize.side_effect = lambda: records.append('sync')
            cuda.max_memory_allocated.return_value = cuda.max_memory_reserved.return_value = 1
            w = worker.window(task, 'A', [], prepare, [c.PROBES[0]], None, {}, None, 100, barrier)
            self.assertEqual(w['rows'][0]['stop'], 'eos')
            self.assertEqual(records, ['sync','barrier','clock','read','generate','clock','decode','clock',
                                       'clock','sync','clock','hash'])
            with self.assertRaises(ValueError):
                worker.window(task, 'A', [], prepare, c.PROBES, None, {}, None, 100, barrier)

    def test_peer_cancellation(self):
        devices = {g: dict(uuid=g) for g in c.GPUS}
        allocation = devices, dict.fromkeys(c.GPUS, []), []
        info = dict(host=[0, 0], samples=[0, 0], device=[0, 0], status=[None, None], pairs=[])
        with tempfile.TemporaryDirectory() as directory, patch.object(run, 'runner') as runner, \
                patch.object(run.guards, 'device', side_effect=lambda g, live: devices[g]):
            runner.memory.return_value = 100*analysis.GIB
            runner.check_gpu.return_value = 1
            runner.gpu_state.return_value = dict(processes='x')
            with self.assertRaisesRegex(ValueError, 'GPU 4 failed'):
                run.supervise(Path(directory), None, dict(device=dict(limit=10)), allocation, 0, 0,
                              time.monotonic()+30, info, waiting_worker)
        self.assertEqual(info['status'][1], 3)
        self.assertLess(info['status'][0], 0)


if __name__ == '__main__':
    unittest.main()
