"""EXP-025V4. Fixed work and CPU replay of the two-size decoder comparison."""
import random
from statistics import median

from .v3_contract import digest, lc, numeric, positive, require, t

MODELS = {'2B': (28, 2048), '8B': (36, 4096)}
LENGTHS = (512, 2048, 8192)
ARMS = ('bf16', 'w8a8')
FORWARD = [(size, arm) for size in MODELS for arm in ARMS]
SCHEDULE = [(order, size, arm) for order, pairs in enumerate((FORWARD, FORWARD[::-1]))
            for size, arm in pairs]
STEPS = 32
WARMUPS = 3
SAMPLES = 5
CALLS = 20
CAP = 900


def tokens(length):
    require(length in LENGTHS, 'Unexpected prompt length')
    rng = random.Random(42)
    ids = [rng.randrange(1000, 150000) for _ in range(max(LENGTHS) + STEPS)]
    return ids[:length] + ids[-STEPS:]


def shapes(size):
    _, d = MODELS[size]
    return [(d, d), (d, 1024), (d, 1024), (d, d), (d, 3*d), (d, 3*d), (3*d, d)]


def counts(size, length, steps=STEPS):
    depth, _ = MODELS[size]
    return {prefix + phase: depth * factor * repeats
            for prefix, factor in [('', 7), ('encode_', 4)]
            for phase, repeats in [('full', length//512), ('decode', steps)]}


def ratio(base, candidate):
    """Observed range envelope. Does not assume independent replicates."""
    return median(base)/median(candidate), min(base)/max(candidate), max(base)/min(candidate)


def fmt(values):
    mid, low, high = values
    return f'{mid:.4f} [{low:.4f}, {high:.4f}]'


def compare(series):
    b, q = series['2B']
    big, quant = series['8B']
    small = ratio(b, q)
    large = ratio(big, quant)
    return small, large, (large[0]/small[0], large[1]/small[2], large[2]/small[1])


def validate(data, limit):
    require(set(data['exports']) == set(MODELS) and positive(data['timing_s'])
            and data['timing_s'] <= CAP, 'Missing exports or timing overrun')
    exports = data['exports']
    for size, (depth, _) in MODELS.items():
        info = exports[size]
        require(info['folds'] == 2*depth and info['products'] == 7*depth
                and numeric([info['fold_error']]) and info['inputs'] == exports['2B']['inputs']
                and all(lc.identity(info[k]) for k in ('inputs', 'statistics', 'pack'))
                and all(positive(info[k]) for k in ('load_s', 'calibration_s', 'export_s')),
                'Unverified calibration or export')
    require(all(exports['2B'][k] != exports['8B'][k] for k in ('statistics', 'pack')),
            'Reused statistics or weights')
    traces, symbols = {}, {}
    for (order, size, arm), row in zip(SCHEDULE, data['rows'], strict=True):
        quant = arm == 'w8a8'
        require((row['order'], row['size'], row['arm']) == (order, size, arm)
                and positive(row['load_s']) and positive(row['pilot_s'])
                and row['pack'] == (exports[size]['pack'] if quant else None),
                'Wrong arm, order, pack or pilot')
        launches = row['launches']
        expected = {f'{m}-{k}x{n}' for m in (1, 512) for k, n in shapes(size)} if quant else set()
        require(set(launches) == expected and all(map(lc.identity, launches.values()))
                and symbols.setdefault((size, arm), launches) == launches
                and row['oracle'] is quant, 'Missing signed kernel or oracle check')
        proj = row['projection_ms']
        require(set(proj) == ({'encoded', 'inclusive'} if quant else {'bf16'})
                and all(len(values) == SAMPLES and all(map(positive, values))
                        for values in proj.values()), 'Projection samples missing')
        for length, cell in zip(LENGTHS, row['cells'], strict=True):
            require(cell['length'] == length and cell['ids'] == digest(tokens(length))
                    and len(cell['samples']) == SAMPLES, 'Unmatched decoder work')
            for s in cell['samples']:
                key = (size, arm, length)
                require(positive(s['prefill_ms']) and positive(s['decode_ms'])
                        and s['cache'] == length+STEPS and 0 < s['allocated'] <= s['reserved'] <= limit
                        and s['calls'] == (counts(size, length) if quant else {})
                        and lc.identity(s['output']) and traces.setdefault(key, s['output']) == s['output'],
                        'Invalid samples, outputs, dispatch or cache')


def render(data, limit):
    validate(data, limit)
    rows = data['rows']
    lines = ['# EXP-025V4 · Raw Qwen3-VL Instruct · LightCompress W8A8 / BF16', '',
             'Primary comparison is 512-position prefill. Brackets bound observed variation using '
             'sample extrema. These are repeated measurements on one device, without confidence intervals.', '',
             '| Order | Phase | S₂B | S₈B | S₈B / S₂B |', '|---|---|---|---|---|']
    primary = []
    for order, name in [(0, 'Forward'), (1, 'Reverse'), (None, 'Pooled')]:
        def values(size, arm, phase, index):
            result = []
            for r in rows:
                if (r['size'], r['arm']) != (size, arm) or order not in (None, r['order']):
                    continue
                if index is None:
                    result.extend(r['projection_ms']['bf16' if arm == 'bf16' else phase])
                else:
                    result.extend(s[phase+'_ms'] for s in r['cells'][index]['samples'])
            return result

        phases = [(i, phase) for i in range(len(LENGTHS)) for phase in ('prefill', 'decode')]
        for index, phase in phases + [(None, 'encoded'), (None, 'inclusive')]:
            series = {size: [values(size, arm, phase, index) for arm in ARMS] for size in MODELS}
            ratios = compare(series)
            label = f'{LENGTHS[index]} {phase}' if index is not None else '512 projections '+phase
            lines.append(f'| {name} | {label} | ' + ' | '.join(map(fmt, ratios)) + ' |')
            if (index, phase) == (0, 'prefill'):
                primary.append(ratios[2])
    direction = ('larger at 8B' if all(x[1] > 1 for x in primary) else
                 'smaller at 8B' if all(x[2] < 1 for x in primary) else 'unresolved')
    lines += ['', f'Primary relative benefit is **{direction}** under the observed ranges. '
              'Parity for a given model is S = 1. This comparison cannot isolate width or establish video speed or quality.',
              '', '| Order | Size | Arm | Prompt | Prefill ms | 32 steps ms | tok/s | Peak allocated / reserved GiB |',
              '|---|---|---|---:|---|---|---:|---|']
    for row in rows:
        for cell in row['cells']:
            samples = cell['samples']
            def stats(key):
                xs = [s[key] for s in samples]
                return median(xs), min(xs), max(xs)
            pre, dec = stats('prefill_ms'), stats('decode_ms')
            mem = ' / '.join(f'{stats(key)[2]/t.GIB:.3f}' for key in ('allocated', 'reserved'))
            lines.append(f"| {row['order']+1} | {row['size']} | {row['arm']} | {cell['length']} | "
                         f"{fmt(pre)} | {fmt(dec)} | {1000*STEPS/dec[0]:.2f} | {mem} |")
    lines += ['', '| Order | Size | Arm | Load and install s | Seven projections ms per group |',
              '|---|---|---|---:|---|']
    for row in rows:
        entries = [key+' '+fmt((median(xs), min(xs), max(xs))) for key, xs in sorted(row['projection_ms'].items())]
        lines.append(f"| {row['order']+1} | {row['size']} | {row['arm']} | {row['load_s']:.2f} | "
                     + ' · '.join(entries) + ' |')
    lines.append('')
    for size, info in sorted(data['exports'].items()):
        lines.append(f"- {size} preparation took {info['load_s']:.2f} s loading, "
                     f"{info['calibration_s']:.2f} s calibrating and {info['export_s']:.2f} s exporting.")
    lines.append(f"- Timing windows including warmups took {data['timing_s']:.2f} s.\n")
    return '\n'.join(lines)

