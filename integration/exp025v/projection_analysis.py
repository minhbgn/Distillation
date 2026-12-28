"""CPU replay and trace reduction for the 512-row EXP-025V projection diagnostic."""
from statistics import median

from .v3_contract import HERE, lc, numeric, positive, require, sha
from . import v3_evidence

ABC = HERE/'reports/v3_abc_20261227T161140_111392Z'
MANIFEST = '8059762f65b5c5a42050221553ef5f9bfb94b790f96b61d2b2b716fcf243f02a'
SHAPES = [(2048, 2048), (2048, 1024), (2048, 1024), (2048, 2048),
          (2048, 6144), (2048, 6144), (6144, 2048)]
GROUP = 'seven'
CASES = {'2048x1024': [1], '2048x2048': [0], '2048x6144': [4], '6144x2048': [6]}
CASES[GROUP] = list(range(7))
PATHS = ['bf16', 'encoded', 'inclusive', 'bf16_direct', 'int8_direct', 'bf16_out', 'int8_out']
ORDERS = [PATHS, PATHS[::-1]]


def prior():
    require(sha(ABC/'manifest.json') == MANIFEST, 'Wrong V3-A–C bundle')
    return v3_evidence.verify(ABC)


def operations(case):
    return sum(2 * 512 * SHAPES[i][0] * SHAPES[i][1] for i in CASES[case])


def metrics(case, path, ms):
    require(len(ms) == 7 and all(map(positive, ms)), 'Expected seven positive event samples')
    us = 1000 * median(ms)
    peak = 312 if path.startswith('bf16') else 624
    rate = operations(case) / us / 1e6
    return us, rate, 100 * rate / peak


def table(case, values):
    lines = ['| Path | Median µs | Min–max µs | Tera-ops/s | % own peak | vs BF16 |',
             '|---|---:|---:|---:|---:|---:|']
    baseline = metrics(case, 'bf16', values['bf16'])[0]
    for path, ms in values.items():
        us, rate, fraction = metrics(case, path, ms)
        lines.append(f'| {path} | {us:.3f} | {1000*min(ms):.3f}–{1000*max(ms):.3f} | '
                     f'{rate:.2f} | {fraction:.2f} | {baseline/us:.4f}× |')
    return lines


def historical():
    prior()
    data = lc.read(ABC/'stage-001.json')['data']
    values = {'bf16': data['controls']['bf16'][0]['ms']}
    for row in data['rows']:
        if row['m'] == 512:
            for label, key in [('encoded', 'cutlass_dot'), ('inclusive', 'cutlass')]:
                values[f"{label} {row['order']+1}"] = row['ms'][key]
    symbols = {k: v for k, v in data['launches'].items() if k.startswith('512-')}
    return '\n'.join(['V3-A–C · seven projections per call · one shared BF16 control', '',
                      *table(GROUP, values), '', f'{len(symbols)} shapes, {len(set(symbols.values()))} '
                      'distinct signed kernel symbols. No per-shape durations.'])


def trace_rows(events):
    """Each region starts drained and synchronizes before closing. Times are in µs."""
    rows = {}
    previous_end = None
    for path in PATHS:
        # Kineto can mirror a record_function label onto the GPU timeline.
        # Only the CPU range encloses both the launches and the final synchronize.
        named = [e for e in events if e.get('name') == 'projection/' + path and e.get('ph') == 'X']
        regions = [e for e in named if e.get('cat') == 'user_annotation']
        require(len(regions) == 1, f'{path}: expected one CPU user_annotation, '
                f'found {len(regions)} among {len(named)} complete events')
        region = regions[0]
        start = region['ts']
        require(positive(region['dur']) and (previous_end is None or start >= previous_end),
                f'{path}: overlapping or out-of-order CPU regions')
        previous_end = start + region['dur']
        inside = sorted((e for e in events if e.get('ph') == 'X'
                         and start <= e['ts'] < previous_end), key=lambda e: e['ts'])
        gpu = [e for e in inside if e.get('cat') in ('kernel', 'gpu_memcpy', 'gpu_memset')]
        kernels = [e for e in gpu if e['cat'] == 'kernel']
        expected = 11 if path == 'inclusive' else 7
        require(len(kernels) == expected and len({e['args']['stream'] for e in kernels}) == 1,
                f'{path}: expected {expected} kernels on one stream, found {len(kernels)} kernels')
        launches = [e for e in inside if e.get('cat') in ('cuda_runtime', 'cuda_driver')
                    and 'LaunchKernel' in e['name']]
        gaps, late, host = [], [], []
        for i, event in enumerate(kernels):
            key = event['args'].get('correlation')
            matches = [e for e in launches if key is not None and e['args'].get('correlation') == key]
            launch = matches[0] if len(matches) == 1 else None
            if launch:
                host.append(launch)
            if i:
                end = kernels[i-1]['ts'] + kernels[i-1]['dur']
                gap = max(0., event['ts'] - end)
                gaps.append(gap)
                if launch:
                    late.append(min(gap, max(0., launch['ts'] - end)))
        copies = [e['dur'] for e in gpu if e['cat'] != 'kernel']
        # Only report intervals between host API calls if all launches correlate.
        matched = len(host) == len(kernels)
        rows[path] = dict(kernel_us=[e['dur'] for e in kernels], gap_us=gaps, copy_us=copies,
                          host_gap_us=[max(0., b['ts'] - a['ts'] - a['dur'])
                                       for a, b in zip(host, host[1:])] if matched else None,
                          before_launch_us=late if matched else None)
    return rows


def trace_table(trace):
    require(set(trace) == set(PATHS), 'Missing trace path')
    lines = ['## Untimed trace · one group per path, µs', '',
             '| Path | Product kernels | Encode kernels | Device gaps | Host gaps | Before launch | Copies / sets |',
             '|---|---:|---:|---:|---:|---:|---:|']
    def total(seq):
        return 'n/a' if seq is None else f'{sum(seq):.2f}'
    products = {}
    for path in PATHS:
        row = trace[path]
        encodes = {0, 4, 6, 9} if path == 'inclusive' else set()
        times = row['kernel_us']
        gaps = row['gap_us']
        host, late = row['host_gap_us'], row['before_launch_us']
        require(len(times) == 7 + len(encodes) and all(map(positive, times))
                and len(gaps) == len(times)-1 and numeric(gaps) and numeric(row['copy_us'])
                and ((host is None and late is None) or
                     (len(host) == len(late) == len(gaps) and numeric(host) and numeric(late)
                      and all(x <= y for x, y in zip(late, gaps)))), 'Invalid trace evidence')
        products[path] = [v for i, v in enumerate(times) if i not in encodes]
        lines.append(f'| {path} | {total(products[path])} | {total([times[i] for i in encodes])} | '
                     f'{total(gaps)} | {total(host)} | {total(late)} | {len(row["copy_us"])} / '
                     f'{total(row["copy_us"])} µs |')
    b, q = products['bf16'], products['encoded']
    lines += ['', 'Gaps span consecutive kernels or host launch APIs. Before launch is the part of '
              'each kernel gap preceding its next host launch. Intervals can overlap copies. '
              'Missing correlations are n/a. Profiling can perturb dispatch.', '',
              '| Projection | K×N | BF16 µs | Encoded µs | Kernel ratio |',
              '|---|---|---:|---:|---:|']
    for label, (k, n), x, y in zip(('Q','K','V','O','gate','up','down'), SHAPES, b, q, strict=True):
        lines.append(f'| {label} | {k}×{n} | {x:.2f} | {y:.2f} | {x/y:.3f}× |')
    return lines + [f'| Sum | seven | {sum(b):.2f} | {sum(q):.2f} | {sum(b)/sum(q):.3f}× |']


def timing_lines(samples):
    lines = ['# EXP-025V · 512-row projections', '',
             'Each sample averages 20 calls after five warmups. Effective rates count 2MKN per '
             'projection against dense 312 BF16 or 624 INT8. The rates include all event-window costs. '
             'Ratios use the normal BF16 control in the same order.', '']
    require(set(samples) == set(CASES), 'Wrong shape coverage')
    for case in CASES:
        work = operations(case)
        lines += [f'## {case} · {work:,} operations', '',
                  f'Peak-only times in µs · BF16 {work/312e6:.3f} · INT8 {work/624e6:.3f}', '']
        for i, (row, order) in enumerate(zip(samples[case], ORDERS, strict=True), 1):
            require(row['order'] == order and set(row['ms']) == set(PATHS), 'Invalid timing order')
            values = {path: row['ms'][path] for path in order}
            lines += [f'### Order {i}', '', *table(case, values), '']
            us = {k: metrics(case, k, ms)[0] for k, ms in values.items()}
            half = us['bf16']/2
            lines.append(f"- Equal peak fraction predicts {half:.2f} µs for INT8. "
                         f"Encoded minus prediction {us['encoded']-half:+.2f} µs. "
                         f"Preallocated BF16 / INT8 {us['bf16_out']/us['int8_out']:.3f}×.")
            for fmt, normal in [('bf16', 'bf16'), ('int8', 'encoded')]:
                direct = us[fmt+'_direct']
                lines.append(f"- {fmt} normal minus direct {us[normal]-direct:+.2f} µs, "
                             f"direct minus preallocated {direct-us[fmt+'_out']:+.2f} µs.")
            if case == GROUP:
                lines += ['', 'Illustrative ×28 only, ms · ' + ' · '.join(
                    f'{k} {us[k]*.028:.3f}' for k in ('bf16', 'encoded', 'inclusive'))]
            lines.append('')
    return lines


def report(data):
    lines = timing_lines(data['samples']) + trace_table(data['trace'])
    lines += ['', 'Use both orders and sample ranges. Path differences are sensitivity checks, '
              'with overlapping costs. The trace includes scaled epilogues. No hardware counters, '
              'video speedup or quality conclusion.', '']
    return '\n'.join(lines)
