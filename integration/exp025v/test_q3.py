"""Synthetic CPU checks for V4. No checkpoint, media, CUDA or deployment results."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase, mock

from . import q3, q3_analysis as a, q3_calibration as adapter, q3_worker
from .v3_contract import digest, lc, sha

H = 'a'*64


def fixture():
    exports = {size: dict(inputs=H, statistics=digest([size]), pack=digest(size),
                          folds=2*d, products=7*d, fold_error=.001, load_s=1, calibration_s=2, export_s=3)
               for size, (d, _) in a.MODELS.items()}
    rows = []
    for order, size, arm in a.SCHEDULE:
        quant = arm == 'w8a8'
        time = (12 if size == '2B' else 5) if quant else 10
        launches = {f'{m}-{k}x{n}': H for k, n in a.shapes(size) for m in (512, 1)} if quant else {}
        proj = {k: [time]*5 for k in (['encoded', 'inclusive'] if quant else ['bf16'])}
        cells = []
        for length in a.LENGTHS:
            s = dict(prefill_ms=time, decode_ms=20, output=digest([size, arm, length]), allocated=15,
                     reserved=20, cache=length+32, calls=a.counts(size, length) if quant else {})
            cells.append(dict(length=length, ids=digest(a.tokens(length)), samples=[deepcopy(s) for _ in range(5)]))
        rows.append(dict(size=size, arm=arm, order=order, pilot_s=1, load_s=2, launches=launches,
                         pack=exports[size]['pack'] if quant else None, oracle=quant, projection_ms=proj, cells=cells))
    return dict(exports=exports, rows=rows, timing_s=10)


class Comparison(TestCase):
    def test_ids_and_counts(self):
        longest = a.tokens(8192)
        for n in a.LENGTHS:
            self.assertEqual(a.tokens(n), longest[:n]+longest[-32:])
        self.assertTrue(0 < min(longest) <= max(longest) < 151643)
        self.assertEqual(a.counts('8B', 2048), dict(full=1008, decode=8064, encode_full=576, encode_decode=4608))
        self.assertEqual(a.counts('2B', 512)['full'], 196)

    def test_medians_order_and_spread(self):
        self.assertEqual(a.ratio([1, 3, 20], [2, 4, 6]), (.75, 1/6, 10))
        data = fixture()
        summary = a.render(data, 32)
        self.assertIn('2.4000', summary)
        self.assertIn('larger at 8B', summary)
        data['rows'][4]['cells'][0]['samples'][0]['prefill_ms'] = 15
        self.assertIn('unresolved', a.render(data, 32))
        for s in data['rows'][4]['cells'][0]['samples']:
            s['prefill_ms'] = 20
        self.assertIn('unresolved', a.render(data, 32))

    def test_reject_drift(self):
        for key, value in [('calls', {}), ('output', H), ('cache', 512), ('reserved', 33),
                           ('prefill_ms', float('nan')), ('decode_ms', 0)]:
            data = fixture()
            data['rows'][3]['cells'][0]['samples'][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                a.validate(data, 32)
        for key, value in [('inputs', digest('new')), ('products', 196), ('folds', 56),
                           ('statistics', digest(['2B']))]:
            data = fixture()
            data['exports']['8B'][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                a.validate(data, 32)

    def test_reject_missing_or_wrong_cells(self):
        for change in (lambda r: r.pop(), lambda r: r.reverse(), lambda r: r[1]['launches'].clear(),
                       lambda r: r[1]['projection_ms'].pop('encoded'), lambda r: r[1].update(oracle=False),
                       lambda r: r[2]['cells'][0].update(ids=H), lambda r: r[3]['cells'][0]['samples'].pop()):
            rows = fixture()
            change(rows['rows'])
            with self.assertRaises(ValueError):
                a.validate(rows, 32)

    def test_raw_inventory(self):
        models = q3.inventory()
        self.assertEqual(models['2B']['files']['model.safetensors'], q3.WEIGHT2)
        self.assertEqual(len([k for k in models['8B']['files'] if k.endswith('.safetensors')]), 4)
        with self.assertRaises(ValueError):
            q3.inventory(H)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'model.safetensors').write_bytes(b'fixture')
            info = {'2B': dict(name='.', files={'model.safetensors': sha(root/'model.safetensors')})}
            q3.check_models(root, info)
            (root/'adapter_config.json').touch()
            with self.assertRaises(ValueError):
                q3.check_models(root, info)

    def test_returned_q2_no_speed_win_or_e(self):
        receipt = q3.reviewed_q2(q3.DE)
        state = lc.read(q3.DE/'manifest.json')
        self.assertEqual(state['decision']['qualified'], [])
        self.assertIsNone(state['exit']['e_start_seconds'])
        self.assertEqual(receipt['calibration'], state['spec']['review']['calibration'])
        self.assertEqual(receipt['packages'], lc.read(q3.DE/'stage-001.json')['data']['llmc']['environment'])
        self.assertEqual(state['device']['operators'], lc.read(q3.prior.ABC/'manifest.json')['device']['operators'])
        with self.assertRaisesRegex(ValueError, 'Wrong Q2'):
            q3.reviewed_q2(q3.prior.ABC)

    def test_changed_sample_stops_before_media_reads(self):
        args = NS(minutes=60, de=q3.DE, weight2=q3.WEIGHT2, binary='ext', export_python='xp', sample=Path('sample'))
        spec = dict(device=dict(operators=dict(binary=H)), q2=dict(export_python=H, calibration='b'*64))
        with mock.patch.object(q3, 'check_live_plan'), mock.patch.object(q3, 'contract', return_value=spec), \
                mock.patch.object(q3, 'sha', return_value=H), mock.patch.object(q3.nextqa, 'read_sample') as read:
            with self.assertRaisesRegex(ValueError, 'original Q2'):
                q3.proposal(args)
            read.assert_not_called()

    def test_cpu_bundle_replay(self):
        spec = q3.contract(60)
        state = dict(spec=spec, reviewed=digest(spec), commits=dict(spec['pins'], Distillation='a'*40),
                     exit=dict(status=0, host_peak=10, device_peak_sampled=11, compute_samples=1, elapsed=20),
                     device=dict(spec['device'], gpu_uuid_hash=H), data=fixture())
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            summary = q3.validate(state, spec)
            lc.write(folder/'result.json', state)
            (folder/'summary.md').write_text(summary)
            lc.write(folder/'complete.json', {f.name: sha(f) for f in folder.iterdir()})
            self.assertEqual(q3.verify(folder), summary)
            (folder/'summary.md').write_text('wrong')
            with self.assertRaises(ValueError):
                q3.verify(folder)


class Adapters(TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.torch = torch

    def test_meta_layout(self):
        torch = self.torch
        nn = torch.nn
        for size, (depth, width) in a.MODELS.items():
            cfg = NS(hidden_size=width, intermediate_size=3*width, num_attention_heads=width//128,
                     num_key_value_heads=8, head_dim=128, vocab_size=151936, _attn_implementation='sdpa')
            with torch.device('meta'):
                model = nn.Module()
                model.model = nn.Module()
                decoder = model.model.language_model = nn.Module()
                decoder.config = cfg
                decoder.embed_tokens = nn.Embedding(151936, width)
                model.lm_head = nn.Linear(width, 151936, bias=False)
                if size == '2B':
                    model.lm_head.weight = decoder.embed_tokens.weight
                decoder.layers = nn.ModuleList()
                for _ in range(depth):
                    layer = nn.Module()
                    layer.self_attn, layer.mlp = nn.Module(), nn.Module()
                    for name in lc.NORMS:
                        setattr(layer, name, nn.RMSNorm(width))
                    for name, (k, n) in zip(lc.LINEARS, a.shapes(size), strict=True):
                        branch, attr = name.split('.')
                        setattr(getattr(layer, branch), attr, nn.Linear(k, n, bias=False))
                    decoder.layers.append(layer)
                model.bfloat16().eval()
                self.assertEqual(len(adapter.layout(model, size)), depth)
                decoder.layers[-1].mlp.down_proj = nn.Linear(width, width, bias=False).bfloat16()
                with self.assertRaises(ValueError):
                    adapter.layout(model, size)

    def test_bad_code_and_fold(self):
        torch = self.torch
        norms = [torch.nn.RMSNorm(4).bfloat16() for _ in range(2)]
        modules = [torch.nn.Linear(4, 8, bias=False).bfloat16() for _ in range(7)]
        out = {}
        for j in range(2):
            out[f'd{j}'] = torch.full((4,), 2., dtype=torch.bfloat16)
            out[f'n{j}'] = norms[j].weight.detach()/2
        for j, layer in enumerate(modules):
            w = layer.weight.detach() * (1 if j in (3, 6) else 2)
            s = w.abs().amax(1)/127
            out[f'q{j}'] = (w/s[:, None]).round().clamp(-128, 127).to(torch.int8)
            out[f's{j}'] = s.float()
        self.assertEqual(adapter.validate_block(norms, modules, out), 0.)
        out['q0'][0, 0] ^= 1
        with self.assertRaises(ValueError):
            adapter.validate_block(norms, modules, out)
        out['n0'].zero_()
        with self.assertRaises(ValueError):
            adapter.validate_block(norms, modules, out)

    def test_forced_steps_and_fresh_cache(self):
        torch = self.torch
        histories = []
        def decoder(input_ids, past_key_values, use_cache, return_dict):
            if past_key_values is None:
                histories.append([])
            histories[-1].extend(input_ids[0].tolist())
            count = len(histories[-1])
            kv = NS(is_cuda=True, shape=(1, 8, count, 128), dtype=torch.bfloat16)
            cache = NS(layers=[NS(keys=kv, values=kv)]*28, get_seq_length=lambda i: count)
            return NS(past_key_values=cache, last_hidden_state=input_ids[..., None])
        model = NS(model=NS(language_model=decoder),
                   lm_head=lambda x: x.expand(1, 1, 151936).to(torch.bfloat16))
        ids = a.tokens(2048)
        with mock.patch.object(torch.cuda, 'synchronize'), mock.patch.object(torch.cuda, 'reset_peak_memory_stats'), \
                mock.patch.object(torch.cuda, 'max_memory_allocated', return_value=1), \
                mock.patch.object(torch.cuda, 'max_memory_reserved', return_value=2):
            for _ in range(2):
                result = q3_worker.request(model, '2B', torch.tensor([ids]), 2048, Counter())
                self.assertEqual(result['cache'], 2080)
        self.assertEqual(histories, [ids, ids])
