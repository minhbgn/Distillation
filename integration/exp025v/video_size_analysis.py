"""Q3 companion. Replay complete Q2-style suite clocks for the common video workload."""
from statistics import median

from . import q3_analysis as decoder
from .v3_contract import lc, numeric, p, positive, require, study, t
from experiments.video_inference_optimization import adaptive

# Keep whole suite windows. Case 172 alone exceeds the BF16 8B allocation budget.
NATURAL = [[adaptive.key(s, i) for i in ids] for s, ids in adaptive.QUEUES.items()]
WINDOWS = [(names, None) for names in NATURAL] + [([name], 32) for name in study.base.PROBES]
CASES = [name for group in NATURAL for name in group]
WORK = ('Natural', 'Fixed-32')


def dispatch(size, prompt, steps):
    chunks, tail = divmod(prompt, 512)
    repeats = dict(full=chunks, tail=int(tail > 1), decode=steps-1+int(tail == 1))
    depth = decoder.MODELS[size][0]
    return {prefix+category: depth*factor*n for prefix, factor in (('', 7), ('encode_', 4))
            for category, n in repeats.items() if n}


def trace_id(size, name, trace, tokens, execution, fixed):
    """The original GRACE static validator assumes 28 layers. Check every actual layer."""
    depth = decoder.MODELS[size][0]
    case = adaptive.controls()[name]
    n, text = case['original_input_visual_tokens'], case['input_text_tokens']
    steps = len(tokens)
    last = n+text+steps-1
    require(1 <= steps <= 256 and (fixed == steps if fixed else
            (steps == 256 or tokens[-1] == 151645) and 151645 not in tokens[:-1]),
            'Wrong generated length or EOS')
    require(trace['trial_execution'] == execution and trace['prefill_chunk_tokens'] == 512
            and trace['output_text_tokens'] == steps and n+text+256 <= 131072 and n % case['groups'] == 0
            and trace['original_input_visual_tokens'] == trace['input_visual_tokens'] == n
            and trace['input_text_tokens'] == text and trace['decoder_layer_visual_tokens'] == [n]*depth
            and trace['cache_lengths_by_step'] == [[n+text+i]*depth for i in range(steps)]
            and trace['final_kv_tokens'] == last and trace['final_kv_tokens_by_layer'] == [last]*depth
            and trace['final_kv_bytes_by_layer'] == [last*4096]*depth
            and trace['final_kv_bytes'] == last*4096*depth, 'Video geometry or cache drift')
    return p.digest([[tokens], {k: trace[k] for k in ('decoder_layer_visual_tokens', 'cache_lengths_by_step')}])


def validate(rows, spec):
    outputs = {}
    limit = spec['device']['limit']
    for row, (order, size, arm) in zip(rows, decoder.SCHEDULE, strict=True):
        quant = arm == 'w8a8'
        require(set(row) == {'order','size','arm','pack','inputs','load_s','launches','oracle','windows'}
                and (row['order'], row['size'], row['arm']) == (order, size, arm)
                and row['pack'] == (spec['packs'][size] if quant else None)
                and row['oracle'] is quant and positive(row['load_s'])
                and row['launches'] == (spec['launches'][size] if quant else {})
                and row['inputs'] == spec['inputs'], 'Order, input, pack or dispatch gate drift')
        for window, (names, fixed) in zip(row['windows'], WINDOWS, strict=True):
            require(set(window) == {'seconds','fixed','rows'} and window['fixed'] == fixed
                    and positive(window['seconds']), 'Invalid suite clock')
            for r, name in zip(window['rows'], names, strict=True):
                steps, prompt = r['steps'], study.base.prompt(name)
                require(set(r) == {'case','steps','prompt','identity','kv_bytes','calls','peak','reserved',
                                   'request','ttft','vision','staging','prefill','decode','model','cpu','wait'}
                        and r['case'] == name and r['prompt'] == prompt and type(steps) is int
                        and 1 <= steps <= 256 and (fixed is None or steps == fixed)
                        and r['kv_bytes'] == (prompt+steps-1)*decoder.MODELS[size][0]*4096
                        and r['calls'] == (dispatch(size, prompt, steps) if quant else {})
                        and lc.identity(r['identity']), 'Unmatched request, cache or products')
                key = size, arm, name, fixed
                observed = steps, r['identity']
                require(outputs.setdefault(key, observed) == observed, 'Output drift between orders')
                require(numeric(v for k,v in r.items() if k not in ('case','identity','calls'))
                        and 0 < r['peak'] <= r['reserved'] <= limit
                        and 0 < r['ttft'] <= r['request'] and (steps == 1 or r['decode'] > 0)
                        and 0 < r['prefill'] <= r['model'] <= r['request']+.001
                        and r['vision']+r['staging']+r['prefill']+r['decode'] <= r['model']+.001,
                        'Invalid memory or stage timing')
            require(sum(r['request'] for r in window['rows']) <= window['seconds']+.001,
                    'Overlapping request clocks')


def totals(windows, fixed):
    selected = [w for w in windows if w['fixed'] == fixed]
    rows = [r for w in selected for r in w['rows']]
    expected = [name for group, cap in WINDOWS if cap == fixed for name in group]
    require([r['case'] for r in rows] == expected, 'Unexpected comparison cases')
    seconds = sum(w['seconds'] for w in selected)
    return dict(seconds=seconds, requests_h=len(rows)*3600/seconds, steps=[r['steps'] for r in rows],
                peak=max(r['peak'] for r in rows)/t.GIB, reserved=max(r['reserved'] for r in rows)/t.GIB)


def comparisons(rows):
    """Each speedup uses the same model's BF16. Pool by total work over total wall."""
    for label, fixed in zip(WORK, (None, 32), strict=True):
        for order, title in ((0, 'Forward'), (1, 'Reverse'), (None, 'Pooled')):
            arms = {}
            for size, arm in decoder.FORWARD:
                group = [totals(r['windows'], fixed) for r in rows if (r['size'],r['arm']) == (size,arm)
                         and order in (None, r['order'])]
                arms[size,arm] = dict(seconds=sum(g['seconds'] for g in group),
                                      steps=[n for g in group for n in g['steps']])
            ratios = {}
            for size in decoder.MODELS:
                b, q = (arms[size,arm] for arm in decoder.ARMS)
                ratios[size] = b['seconds']/q['seconds'] if b['steps'] == q['steps'] else None
            matched = len({tuple(r['steps']) for r in arms.values()}) == 1
            yield label, title, ratios, ratios['8B']/ratios['2B'] if matched else None


def historical(q3_data, records):
    lines = ['## Earlier sessions', '',
             'The complete 2B SFT video references below '
             'use the same nine natural cases and two fixed probes as this comparison. '
             'Each uses its own session’s BF16. Checkpoints and sessions differ from raw Q3.', '',
             '| Historical 2B SFT candidate | Work | Mean BF16 s | Mean candidate s | Forward | Reverse | Pooled |',
             '|---|---|---:|---:|---:|---:|---:|']
    for name, rounds, arm in records:
        for label, fixed in zip(WORK, (None, 32), strict=True):
            def pair(key):
                return [totals(rounds[i,key], fixed) for i in (1,2)]
            b, q = pair('bf16'), pair(arm)
            require([x['steps'] for x in b] == [x['steps'] for x in q], 'Historical answer lengths differ')
            x, y = sum(r['seconds'] for r in b), sum(r['seconds'] for r in q)
            lines.append(f'| {name} | {label} | {x/2:.3f} | {y/2:.3f} | '
                         f"{b[0]['seconds']/q[0]['seconds']:.5f}× | "
                         f"{b[1]['seconds']/q[1]['seconds']:.5f}× | {x/y:.5f}× |")
    lines += ['', 'Original Q3 used deterministic text IDs. These ratios use pooled median times. '
              'Each combined sample includes prefill and 32 additional cached forwards.', '',
              '| Prompt | 2B prefill | 8B prefill | 2B combined | 8B combined |', '|---:|---:|---:|---:|---:|']
    for i, length in enumerate(decoder.LENGTHS):
        def value(size, arm, combined):
            return median(s['prefill_ms'] + (s['decode_ms'] if combined else 0)
                          for r in q3_data['rows'] if (r['size'], r['arm']) == (size, arm)
                          for s in r['cells'][i]['samples'])
        ratios = [value(size,'bf16',both)/value(size,'w8a8',both)
                  for both in (False, True) for size in decoder.MODELS]
        lines.append(f'| {length} | ' + ' | '.join(f'{x:.4f}×' for x in ratios)+' |')
    lines += ['', 'Q1 measured seven projections at 512 rows only. Compare the Q1 review with '
              'the corresponding original Q3 projection speeds below. Neither measures video latency.', '',
              '| Original Q3 projection path | 2B pooled | 8B pooled |', '|---|---:|---:|']
    for phase in ('encoded', 'inclusive'):
        ratios = []
        for size in decoder.MODELS:
            def samples(arm, key):
                return [ms for r in q3_data['rows'] if (r['size'], r['arm']) == (size, arm)
                        for ms in r['projection_ms'][key]]
            ratios.append(median(samples('bf16', 'bf16')) / median(samples('w8a8', phase)))
        lines.append(f'| {phase} | {ratios[0]:.4f}× | {ratios[1]:.4f}× |')
    return '\n'.join(lines)+'\n'


def render(rows, spec):
    validate(rows, spec)
    lines = ['# Q3 · End-to-end raw Qwen3-VL Instruct video timing', '',
             'S = BF16 wall / LightCompress W8A8 wall. Above 1 favors W8A8. '
             'S₈B / S₂B compares relative gains. Pooled ratios use summed wall times. '
             'A length mismatch suppresses the affected ratio. Accuracy is unscored.', '',
             'Natural covers six TempCompass and three VideoMME questions. Video-MMMU 172 '
             'is excluded for 8B BF16 capacity. Fixed-32 covers two separate probes with '
             '31 cached steps each. Both include Q2-style instrumentation and answer decoding.', '',
             '| Work | Order | S₂B | S₈B | S₈B / S₂B |', '|---|---|---:|---:|---:|']
    for label, order, ratios, relative in comparisons(rows):
        values = [*ratios.values(), relative]
        lines.append(f'| {label} | {order} | ' + ' | '.join(
            'length mismatch' if x is None else f'{x:.5f}×' for x in values)+' |')
    lines += ['', '| Work | Order | Size | Arm | Wall s | Requests/h | Generated IDs per request | '
              'Peak allocated / reserved GiB |', '|---|---|---|---|---:|---:|---|---:|']
    for r in rows:
        for label, fixed in zip(WORK, (None, 32), strict=True):
            m = totals(r['windows'], fixed)
            lines.append(f"| {label} | {r['order']+1} | {r['size']} | {r['arm']} | {m['seconds']:.3f} | "
                         f"{m['requests_h']:.2f} | {', '.join(map(str,m['steps']))} | "
                         f"{m['peak']:.3f} / {m['reserved']:.3f} |")
    return '\n'.join(lines)+'\n'
