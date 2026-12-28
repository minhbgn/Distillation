"""Synthetic timing/trace fixtures and CPU replay. No CUDA or private assets."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

from . import projection as cli, projection_analysis as a
from .projection_worker import paths


def events():
    out = []
    for i, path in enumerate(a.PATHS):
        start = i * 200
        out.append(dict(name='projection/'+path, cat='user_annotation', ph='X', ts=start, dur=150))
        for j in range(11 if path == 'inclusive' else 7):
            stamp = start + 10*j
            out.extend([dict(ph='X', cat='cuda_runtime', name='cudaLaunchKernel',
                             ts=stamp+1, dur=1, args=dict(correlation=j)),
                        dict(ph='X', cat='kernel', ts=stamp+3, dur=5, args=dict(stream=7, correlation=j))])
        out.append(dict(ph='X', cat='gpu_memcpy', ts=start+95, dur=2))
    return out


def fixture(spec):
    timing = [dict(order=order, ms={p: [.4]*7 for p in order}) for order in a.ORDERS]
    data = dict(trace=a.trace_rows(events()), samples={k: deepcopy(timing) for k in a.CASES},
                allocated=10, reserved=15, launches=spec['symbols'], exact=True, pack=spec['packed'],
                witness=spec['probe']['identity'], trace_sha256='a'*64)
    return dict(spec=spec, reviewed=cli.digest(spec), commits=dict(spec['pins'], Distillation='a'*40),
                exit=dict(status=0, host_peak=10, device_peak_sampled=11, compute_samples=1, elapsed=20),
                device=dict(spec['device'], gpu_uuid_hash='a'*64), data=data)


class Projection(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = cli.plan()

    def test_saved_samples_and_work(self):
        self.assertEqual(a.operations('seven'), 51_539_607_552)
        self.assertEqual(a.operations('2048x1024'), 2**31)
        screen = cli.lc.read(a.ABC/'stage-001.json')['data']
        bf16 = a.metrics('seven', 'bf16', screen['controls']['bf16'][0]['ms'])
        self.assertAlmostEqual(bf16[1], 117.61105, places=5)
        for row, ratio in zip(screen['rows'][:2], [1.02502, 1.02925], strict=True):
            enc = a.metrics('seven', 'encoded', row['ms']['cutlass_dot'])
            self.assertAlmostEqual(bf16[0]/enc[0], ratio, places=5)
            self.assertAlmostEqual(2*enc[2]/bf16[2], bf16[0]/enc[0])
        self.assertEqual(len(set(self.spec['symbols'])), 1)

    def test_conversion_sharing(self):
        for case, indices in a.CASES.items():
            conversions = []
            def encode(x):
                conversions.append(x)
                return x, 1
            xs = [0,0,0,3,4,4,6]
            calls = paths(indices, [lambda x: x]*7, list(range(7)), xs, [(x,1) for x in xs],
                          [None]*7, None, SimpleNamespace(scaled=lambda x, r, w: x), encode)
            self.assertEqual(calls['encoded'](), calls['bf16']())
            self.assertEqual(conversions, [])
            self.assertEqual(calls['inclusive'](), calls['encoded']())
            self.assertEqual(conversions, [0,3,4,6] if case == 'seven' else [xs[indices[0]]])

    def test_trace(self):
        raw = events()
        trace = a.trace_rows(raw)
        self.assertEqual(trace['encoded']['gap_us'], [5]*6)
        self.assertEqual(trace['encoded']['host_gap_us'], [9]*6)
        self.assertEqual(trace['encoded']['before_launch_us'], [3]*6)
        self.assertEqual(trace['encoded']['copy_us'], [2])
        self.assertIn('35.00 | 20.00', '\n'.join(a.trace_table(trace)))
        raw.pop(1)
        self.assertIsNone(a.trace_rows(raw)['bf16']['host_gap_us'])
        raw.pop(1)
        with self.assertRaises(ValueError):
            a.trace_rows(raw)

    def test_same_name_on_gpu_does_not_select_device_interval(self):
        raw = events()
        mirrors = [dict(e, cat='gpu_user_annotation', ts=e['ts']+3, dur=65)
                   for e in raw if e['cat'] == 'user_annotation']
        expected = a.trace_rows(raw)
        self.assertEqual(a.trace_rows(mirrors + raw), expected)
        self.assertEqual(a.trace_rows(raw + mirrors), expected)
        for bad in [mirrors + raw[1:], [raw[0]] + raw, [dict(raw[0], dur=210)] + raw[1:]]:
            with self.assertRaisesRegex(ValueError, 'bf16|encoded'):
                a.trace_rows(bad)

    def test_recover_read_only(self):
        state = fixture(self.spec)
        original = deepcopy(self.spec)
        original['diagnostic'].update({
            'projection.py': 'a2654a7e6b4caa07390b9da4f7586fbd702c7dbd1ce1b5aedf93f1263c789536',
            'projection_analysis.py': 'ea89bb5f4c696383bd5e81b5f6fb99fabac453e5aba265bac7ce1429e1c77b2d',
        })
        self.assertEqual(cli.digest(original), cli.FAILED_PLAN)
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name, value in [('plan', original), ('device', state['device']),
                                ('exit', dict(state['exit'], status=1)),
                                ('timings', state['data']['samples'])]:
                cli.lc.write(folder/(name+'.json'), value)
            output = StringIO()
            with redirect_stdout(output), self.assertRaises(FileNotFoundError):
                cli.recover(folder)
            self.assertIn('## seven', output.getvalue())
            raw = events()
            cli.lc.write(folder/'private-trace.json', dict(traceEvents=raw+[
                dict(raw[0], cat='gpu_user_annotation')]))
            before = {f.name: cli.sha(f) for f in folder.iterdir()}
            output = StringIO()
            with redirect_stdout(output):
                cli.recover(folder)
            self.assertIn('PARTIAL Q1', output.getvalue())
            self.assertIn('Kernel ratio', output.getvalue())
            self.assertEqual(before, {f.name: cli.sha(f) for f in folder.iterdir()})
            cli.lc.write(folder/'data.json', {})
            with self.assertRaises(ValueError):
                cli.recover(folder)

    def test_reject_invalid_evidence(self):
        for change in [
            lambda s: s['data']['samples']['seven'][1].update(order=a.PATHS),
            lambda s: s['data']['samples']['seven'][1]['ms']['bf16'].pop(),
            lambda s: s['data']['samples']['seven'][0]['ms']['encoded'].append(0),
            lambda s: s['data']['trace']['encoded']['kernel_us'].pop(),
            lambda s: s['data'].update(launches=[]),
            lambda s: s['data'].update(exact=False),
            lambda s: s['exit'].update(elapsed=601),
            lambda s: s['device'].update(packages={}),
        ]:
            state = fixture(self.spec)
            change(state)
            with self.assertRaises(ValueError):
                cli.validate(state, self.spec)

    def test_bundle(self):
        state = fixture(self.spec)
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            cli.lc.write(folder/'result.json', state)
            (folder/'summary.md').write_text(cli.validate(state, self.spec))
            cli.lc.write(folder/'complete.json', {k: cli.sha(folder/k) for k in ('result.json','summary.md')})
            self.assertIn('Illustrative ×28', cli.verify(folder, self.spec))
            (folder/'summary.md').write_text('changed')
            with self.assertRaises(ValueError):
                cli.verify(folder, self.spec)

    def test_direct_output_buffers(self):
        try:
            import torch
        except ImportError:
            self.skipTest('CPU Torch unavailable')
        from experiments.native_ptq.arithmetic import codes, reference
        from reproduction.LLMC.experiments.exp025v.cutlass_probe import oracle

        def scaled(a8, r, w):
            return oracle(a8, w.qweight, r[:, None], w.scales[:, None], None, torch.bfloat16)

        def stub(out, a8, wt, r, s, bias):
            out.copy_(oracle(a8, wt.T, r, s, bias, torch.bfloat16))

        api = SimpleNamespace(mm=torch.mm, empty_like=torch.empty_like,
                              ops=SimpleNamespace(_C=SimpleNamespace(cutlass_scaled_mm=stub)))
        with torch.no_grad():
            x = torch.arange(32).reshape(4,8).bfloat16() - 8
            xs = [x, x, x, x+2, x-1, x-1, x+5]
            weights = [torch.arange(24).reshape(3,8).bfloat16() - i for i in range(7)]
            dense = [torch.nn.Linear(8, 3, bias=False, dtype=torch.bfloat16) for _ in weights]
            for layer, weight in zip(dense, weights, strict=True):
                layer.weight.copy_(weight)
            packed = [SimpleNamespace(qweight=q, scales=s) for q,s in map(codes, weights)]
            outputs = [x.new_empty((4,3)) for _ in xs]
            calls = paths(range(7), dense, packed, xs, list(map(codes, xs)), outputs, api,
                          SimpleNamespace(scaled=scaled), codes)
            for name in a.PATHS:
                for i, y in enumerate(calls[name]()):
                    w = packed[i]
                    ref = dense[i](xs[i]) if name.startswith('bf16') else reference(xs[i], w.qweight, w.scales)
                    self.assertTrue(torch.equal(y, ref))
                    self.assertEqual(y is outputs[i], name.endswith('_out'))
