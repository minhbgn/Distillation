"""Offline checks. Synthetic adaptations of old receipts never leave these tests."""
from collections import Counter
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase, mock

from . import video_size as video, video_size_analysis as a, video_size_worker as worker
from .v3_contract import digest, lc, sha


def fixture(spec):
    rows = []
    for order, size, arm in video.decoder.SCHEDULE:
        quant = arm == 'w8a8'
        windows = []
        for names, fixed in a.WINDOWS:
            items = []
            for name in names:
                prompt = a.study.base.prompt(name)
                steps = fixed or 2
                depth = video.decoder.MODELS[size][0]
                items.append(dict(case=name, steps=steps, prompt=prompt, identity=digest([size,arm,name,fixed]),
                                  kv_bytes=(prompt+steps-1)*depth*4096,
                                  calls=a.dispatch(size,prompt,steps) if quant else {},
                                  peak=12, reserved=13, request=.8, ttft=.6, vision=.1, staging=.01,
                                  prefill=.2, decode=.1, model=.41, cpu=.5, wait=.3))
            seconds = (8 if size == '2B' else 12) if quant else (10 if order == 0 else 20)
            windows.append(dict(rows=items, fixed=fixed, seconds=seconds))
        rows.append(dict(size=size, arm=arm, order=order, pack=spec['packs'][size] if quant else None,
                         inputs=spec['inputs'], load_s=1., launches=spec['launches'][size] if quant else {},
                         oracle=quant, windows=windows))
    return rows


def trace(size):
    depth = video.decoder.MODELS[size][0]
    case = a.adaptive.controls()['tempcompass-0']
    n, text = case['original_input_visual_tokens'], case['input_text_tokens']
    last = n+text+1
    return dict(trial_execution=a.adaptive.split(a.adaptive.BY_NAME['B+C2+D'])[1].receipt(),
                prefill_chunk_tokens=512, input_visual_tokens=n, original_input_visual_tokens=n,
                input_text_tokens=text, output_text_tokens=2, decoder_layer_visual_tokens=[n]*depth,
                final_kv_tokens=last, final_kv_tokens_by_layer=[last]*depth,
                final_kv_bytes_by_layer=[last*4096]*depth, final_kv_bytes=last*4096*depth,
                cache_lengths_by_step=[[last-1]*depth,[last]*depth], model_seconds=.5, prefill_seconds=.2,
                decode_seconds=.1, vision_and_embedding_seconds=.1, staging_seconds_before_decoder=.01)


class Video(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous, cls.history = video.reference()
        cls.spec = video.contract(60, cls.previous)

    def test_history_and_contract(self):
        self.assertIn('1.01660×', self.history)
        self.assertIn('0.98252×', self.history)
        self.assertIn('0.8349×', self.history)
        self.assertIn('1.4188×', self.history)
        self.assertEqual([len(names) for names, _ in self.spec['windows']], [6,3,1,1])
        self.assertEqual(len(self.spec['inputs']), 9)
        self.assertNotIn('videommmu_comprehension-172', self.spec['inputs'])
        with self.assertRaises(ValueError):
            video.contract(61, self.previous)

    def test_changed_pack_stops_at_plan(self):
        args = NS(minutes=60, models=Path('models'), binary=Path('ext'), packs=Path('private'))
        binary = self.spec['device']['operators']['binary']
        with mock.patch.object(video, 'check_live_plan'), mock.patch.object(video.q3, 'check_models'), \
                mock.patch.object(video, 'reference', return_value=(self.previous, self.history)), \
                mock.patch.object(video, 'sha', side_effect=lambda path: binary if path == args.binary else 'a'*64):
            with self.assertRaisesRegex(ValueError, 'Wrong retained 2B'):
                video.proposal(args)

    def test_archived_q2_window_compatibility(self):
        rows = fixture(self.spec)
        for index, stage in [(0,8), (1,12), (6,13), (7,17)]:
            old = lc.read(video.q3.DE/f'stage-{stage:03}.json')['data']
            windows = []
            for window in old['windows']:
                if window['rows'][0]['case'] not in a.CASES:
                    continue
                for r in window['rows']:
                    calls = a.dispatch('2B', r['prompt'], r['steps']) if old['arm'] != 'bf16' else {}
                    self.assertEqual(r.pop('packed'), sum(calls.get(k,0) for k in ('full','tail','decode')))
                    self.assertEqual(r.pop('fast'), 0)
                    r['calls'] = calls
                windows.append({k:window[k] for k in ('seconds','fixed','rows')})
            rows[index]['windows'] = windows
        a.validate(rows, self.spec)
        self.assertAlmostEqual(list(a.comparisons(rows))[2][2]['2B'], 1.01660, places=5)

    def test_pooled_ratio_uses_wall_sums_and_separate_probes(self):
        rows = fixture(self.spec)
        rows[0]['windows'][2]['seconds'] = 80
        rows[1]['windows'][0]['seconds'] = 12
        a.validate(rows, self.spec)
        comparisons = list(a.comparisons(rows))
        self.assertEqual(comparisons[0][2]['2B'], 20/20)
        self.assertEqual(comparisons[2][2]['2B'], 60/36)
        self.assertAlmostEqual(comparisons[2][3], (60/48)/(60/36))
        self.assertEqual(comparisons[3][2]['2B'], 90/16)
        self.assertEqual(a.totals(rows[0]['windows'], None)['requests_h'], 9*3600/20)

    def test_different_output_lengths(self):
        rows = fixture(self.spec)
        for i in (3,4):
            r = rows[i]['windows'][0]['rows'][0]
            r.update(steps=3, kv_bytes=r['kv_bytes']+36*4096, calls=a.dispatch('8B',r['prompt'],3))
        self.assertIn('length mismatch', a.render(rows, self.spec))
        self.assertIsNone(list(a.comparisons(rows))[2][2]['8B'])
        for i in (2,5):
            r = rows[i]['windows'][0]['rows'][0]
            r.update(steps=3, kv_bytes=r['kv_bytes']+36*4096)
        a.validate(rows, self.spec)
        _, _, ratios, relative = list(a.comparisons(rows))[2]
        self.assertTrue(ratios['8B'])
        self.assertIsNone(relative)
        self.assertIsNotNone(list(a.comparisons(rows))[-1][3])

    def test_reject_bad_receipts(self):
        for change in (lambda r: r.update(inputs={}), lambda r: r.update(pack='a'*64),
                       lambda r: r.update(launches={}), lambda r: r['windows'].reverse(),
                       lambda r: r['windows'][3].update(fixed=None),
                       lambda r: r['windows'][0].update(seconds=.1),
                       lambda r: r['windows'][0]['rows'][0].update(calls={}),
                       lambda r: r['windows'][0]['rows'][0].update(identity='a'*64),
                       lambda r: r['windows'][0]['rows'][0].update(kv_bytes=1),
                       lambda r: r['windows'][0]['rows'][0].update(prefill=float('nan'))):
            rows = fixture(self.spec)
            change(rows[3])
            with self.assertRaises(ValueError):
                a.validate(rows, self.spec)

    def test_generated_ids_include_first_token(self):
        self.assertEqual(a.dispatch('8B', 512, 32)['decode'], 31*252)
        self.assertEqual(a.dispatch('2B', 513, 1)['decode'], 196)
        self.assertEqual(a.dispatch('8B', 514, 1)['encode_tail'], 144)
        for size in ('2B','8B'):
            tr = trace(size)
            def check(tokens, fixed):
                return a.trace_id(size,'tempcompass-0',tr,tokens,tr['trial_execution'],fixed)
            self.assertTrue(lc.identity(check([77,151645], None)))
            self.assertTrue(lc.identity(check([151645,77], 2)))
            for tokens, fixed in [([77,78], None), ([151645,151645], None), ([77,78], 32)]:
                with self.assertRaises(ValueError):
                    check(tokens, fixed)
            tr['cache_lengths_by_step'][-1].pop()
            with self.assertRaises(ValueError):
                check([77,151645], None)

    def test_bundle_replay_and_corruption(self):
        spec = self.spec
        state = dict(spec=spec, reviewed=digest(spec), commits=dict(spec['pins'], Distillation='a'*40),
                     exit=dict(status=0, host_peak=10, device_peak_sampled=11, compute_samples=1, elapsed=800),
                     device=dict(spec['device'], gpu_uuid_hash='b'*64), rows=fixture(spec))
        with TemporaryDirectory() as tmp, mock.patch.object(video,'reference',return_value=(self.previous,self.history)):
            folder = Path(tmp)
            lc.write(folder/'result.json', state)
            (folder/'summary.md').write_text(video.summary(state))
            lc.write(folder/'complete.json', {f.name:sha(f) for f in folder.iterdir()})
            self.assertIn('S₈B / S₂B', video.verify(folder))
            (folder/'summary.md').write_text('wrong')
            with self.assertRaises(ValueError):
                video.verify(folder)
            state['exit']['elapsed'] = 1
            with self.assertRaises(ValueError):
                video.summary(state)

    def test_clock_includes_preparation_generation_decode_and_fence(self):
        import torch
        events = []
        def event(name):
            events.append(name)
            return float(len(events))

        def build(*args):
            event('prepare')
            return NS(to=lambda device:event('transfer')), None, {'total':1}

        head = torch.nn.Identity()
        def generate(*args, **kwargs):
            event('generate')
            head(torch.ones(2))
            return torch.tensor([[9,151645]]), trace('8B')

        trial = NS(worker=(NS(lm_head=head), Counter(), NS(tokenizer=NS(decode=lambda *a,**k:event('decode'))),None),
                   build=build, policy={'feature_reduction':{}}, limit=100)
        pipeline = NS(name='B+C2+D', execution=a.adaptive.BY_NAME['B+C2+D'])
        with mock.patch.dict(sys.modules, {'evaluation.protocols.video_trial_runtime':NS(generate=generate)}), \
                mock.patch.object(worker,'perf_counter',side_effect=lambda:event('clock')), \
                mock.patch.object(torch.cuda,'synchronize',side_effect=lambda:event('sync')), \
                mock.patch.object(torch.cuda,'empty_cache'), mock.patch.object(torch.cuda,'reset_peak_memory_stats'), \
                mock.patch.object(torch.cuda,'max_memory_allocated',return_value=1), \
                mock.patch.object(torch.cuda,'max_memory_reserved',return_value=2):
            result = worker.window(trial, '8B', 'bf16', pipeline, ['tempcompass-0'], None)
        self.assertEqual(events[:5], ['sync','clock','prepare','transfer','generate'])
        self.assertEqual(events[-2:], ['sync','clock'])
        self.assertGreater(events.index('decode'), events.index('generate'))
        self.assertEqual(result['seconds'], len(events)-2)
