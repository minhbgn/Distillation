"""Validate every timed request and derive the paired report from numeric evidence only."""
import math
import re

from .adapter import dispatch
from .contract import (CASES, GPUS, LAYERS, PROBES, RATIO, ROUNDS, SECONDS, SPECIAL,
                       SUITES, digest, lc, population, require, schedule)

GIB = 2**30
PHASES = ('wait', 'cpu', 'vision', 'staging', 'prefill', 'selector', 'decode', 'ttft', 'request')


def fields(obj, keys):
    require(set(obj) == set(keys.split()), 'Unexpected receipt fields')


def number(x):
    return type(x) in (float, int) and math.isfinite(x) and x >= 0


def check_row(r, name, fixed, arm, limit):
    fields(r, 'case input output steps stop peak reserved visual text raters stages layers visual_token_layers '
              'lineage kv kv_bytes cache calls ' + ' '.join(PHASES))
    case = population()[name]
    n, text = case['original_input_visual_tokens'], case['input_text_tokens']
    steps = r['steps']
    require(r['case'] == name and (r['visual'], r['text']) == (n, text)
            and all(lc.identity(r[k]) for k in ('lineage', 'input', 'output', 'cache'))
            and type(steps) is int and 1 <= steps <= 256
            and ((steps == fixed and r['stop'] == 'fixed') if fixed else
                 (r['stop'] == 'eos' or (steps == 256 and r['stop'] == 'cap'))), 'Input or stopping drift')
    require(all(number(r[k]) for k in PHASES) and 0 < r['ttft'] <= r['request']
            and 0 <= r['selector'] <= r['prefill'] and 0 < r['peak'] <= r['reserved'] <= limit,
            'Invalid request measurements')
    raters = r['raters']
    require(type(raters) is int and 0 < raters <= text, 'Invalid raters')
    layers = [n]*28
    for layer, stage in zip(LAYERS, r['stages'], strict=True):
        rank = stage['rank']
        require(type(rank) is int and 0 <= rank <= min(n, raters), 'Invalid priority rank')
        drop = min(n-1, math.floor((1-RATIO)*(n-rank)))
        recycle = min(drop, math.floor(.3*drop)+1)
        centers = min(recycle, math.floor(.1*recycle)+1)
        require(stage == dict(layer=layer, rank=rank, before=n, kept=n-drop, recycled=recycle,
                              merged=centers, after=n-drop+centers), 'r5 budget or merge drift')
        n = stage['after']
        layers[layer+1:] = [n]*(27-layer)
    lengths = [v+text for v in layers]
    kv = [x+steps-1 for x in lengths]
    require(r['layers'] == layers and r['visual_token_layers'] == sum(layers)
            and r['kv'] == kv and r['kv_bytes'] == sum(kv)*4096
            and r['cache'] == digest([[x+i for x in lengths] for i in range(steps)])
            and r['calls'] == dispatch(arm, lengths, raters, steps), 'KV, visual work or dispatch drift')


def check_header(h, gpu, arm, uuid, limit, witnesses):
    fields(h, 'gpu uuid arm load inputs checks warmup')
    require((h['gpu'], h['arm'], h['uuid']) == (gpu, arm, uuid)
            and number(h['load']) and h['load'] > 0 and number(h['warmup']) and h['warmup'] > 0
            and set(h['inputs']) == set(CASES) and all(map(lc.identity, h['inputs'].values()))
            and all(witnesses.setdefault(k, v) == v for k, v in h['inputs'].items()), 'Worker or witness drift')
    for c, name in zip(h['checks'], PROBES, strict=True):
        fields(c, 'case peak errors lineage calls cache')
        fields(c['calls'], 'selector selector_rows' + {'A': '', 'B': ' conversions full tail decode',
                                                     'C': ' optimized full tail decode'}[arm])
        require(c['case'] == name and 0 < c['peak'] <= limit and c['errors'] == [0]*4
                and lc.identity(c['cache']) and lc.identity(c['lineage']) and c['calls']['selector'] > 0
                and all(number(v) for v in c['calls'].values()), 'Parity gate failed')


def check_pair(pair, index, offset, limit, inputs):
    names, fixed = schedule(index//2)[offset]
    for w, arm in zip(pair, ROUNDS[index], strict=True):
        fields(w, 'start seconds cpu_seconds fixed rows')
        require(w['fixed'] == fixed and all(number(w[k]) and w[k] > 0
                for k in ('start','seconds','cpu_seconds')), 'Bad suite clock')
        for row, name in zip(w['rows'], names, strict=True):
            check_row(row, name, fixed, arm, limit)
            require(inputs.setdefault(name, row['input']) == row['input'], 'Unpaired processor tensors')
        require(sum(r['request'] for r in w['rows']) <= w['seconds']+.001, 'Inconsistent window duration')
    require(max(w['start'] for w in pair) < min(w['start']+w['seconds'] for w in pair),
            'Concurrent windows did not overlap')


def replay(state, spec, *, complete=True):
    fields(state, 'spec reviewed commits devices attempts')
    require(state['spec'] == spec and state['reviewed'] == digest(spec), 'Protocol or source drift')
    commits, devices = state['commits'], state['devices']
    fields(commits, 'Distillation GRACE LLMC')
    require(all(re.fullmatch('[0-9a-f]{40}', v) for v in commits.values())
            and all(commits[k] == v for k, v in spec['pins'].items())
            and set(devices) == set(GPUS) and len(set(devices.values())) == 2
            and all(map(lc.identity, devices.values())), 'Wrong checkout or GPU assignment')
    index, offset, elapsed = 0, 0, 0.
    passes = [[[], []] for _ in ROUNDS]
    inputs, witnesses = {}, {}
    limit = spec['device']['limit']
    for a in state['attempts']:
        fields(a, 'round offset elapsed outcome status host device samples headers pairs')
        require(index < 4 and (a['round'], a['offset']) == (index, offset)
                and a['outcome'] in ('ok','interrupt','timeout') and number(a['elapsed'])
                and a['elapsed'] > 0, 'Broken resume history')
        elapsed += a['elapsed']
        require(elapsed <= SECONDS, 'Budget exhausted')
        success = a['outcome'] == 'ok'
        for k in ('host', 'device', 'samples', 'status'):
            require(len(a[k]) == 2 and all(type(v) is int or v is None and k == 'status' for v in a[k]),
                    'Missing supervision')
        require(all(0 <= x <= 48*GIB for x in a['host']) and all(0 <= x < limit for x in a['device']),
                'Resource limit violation')
        if success or a['pairs']:
            require(min(a['host']+a['device']+a['samples']) > 0, 'No device or memory observation')
            for gpu, arm, h in zip(GPUS, ROUNDS[index], a['headers'], strict=True):
                check_header(h, gpu, arm, devices[gpu], limit, witnesses)
        else:
            require(a['headers'] == [], 'Unbound checks')
        end = 0
        for pair in a['pairs']:
            check_pair(pair, index, offset, limit, inputs)
            require(min(w['start'] for w in pair) >= end, 'Overlapping suite windows')
            end = max(w['start']+w['seconds'] for w in pair)
            for dest, window in zip(passes[index], pair, strict=True):
                dest.append(window)
            offset += 1
        if a['pairs']:
            require(end - min(w['start'] for w in a['pairs'][0]) <= a['elapsed'], 'Impossible elapsed time')
        require(success == (offset == len(schedule(index//2))), 'Partial pass or missing worker exit')
        if success:
            require(a['status'] == [0, 0], 'Failed worker')
            index, offset = index+1, 0
    if complete:
        require(index == 4 and len(inputs) == 850, 'Need both orders and both same-device controls')
    return passes, index, offset, elapsed


def rows(windows):
    return [r for w in windows for r in w['rows']]


def seconds(windows):
    return sum(w['seconds'] for w in windows)


def compare(control, candidate):
    left, right = rows(control), rows(candidate)
    require(left and [r['case'] for r in left] == [r['case'] for r in right], 'Unpaired workload')
    diff = lambda k: sum(x[k] != y[k] for x, y in zip(left, right, strict=True))
    different = sum(any(a[k] != b[k] for k in ('raters','layers','stages'))
                    for a, b in zip(left, right, strict=True))
    return dict(ratio=None if diff('steps') else seconds(control)/seconds(candidate),
                work=different, lengths=diff('steps'), selections=diff('lineage'))


def fmt(x):
    return 'withheld' if x is None else f'{x:.5f}×'


def peaks(windows):
    return ' / '.join(f'{max(r[k] for r in rows(windows))/GIB:.3f}' for k in ('peak','reserved'))


def summary(state, spec):
    passes, _, _, elapsed = replay(state, spec)
    lines = ['# EXP-029 · Does quantization help after adaptive r5 pruning?', '',
             'Qwen3-VL-2B, batch one, two concurrent A100-SXM4-40GB workers. Each candidate answered '
             'the same 850 EXP-019 development questions once. Each order used a different 425 questions. '
             'Order, device and question mix change together. Accuracy was not scored.', '',
             'A is released BF16 SFT. B uses the same source with Q2 LightCompress SmoothQuant W8A8. '
             'C uses trained QAT W8A16 with optimized packed projections. C changes both execution and weights.', '']
    detail = []
    for arm in 'BC':
        paired = []
        for order, (base, test) in enumerate(((0, 1), (3, 2))):
            slot = ROUNDS[test].index(arm)
            a, b = passes[base][slot], passes[test][slot]
            paired.append((a[:-2], b[:-2]))
            natural = compare(*paired[-1])
            fixed = compare(a[-2:], b[-2:])
            detail.append(f"| {arm} | {['Forward','Reverse'][order]} | {GPUS[slot]} | "
                          f"{seconds(a[:-2]):.2f} / {seconds(b[:-2]):.2f} | "
                          f"{425*3600/seconds(a[:-2]):.1f} / {425*3600/seconds(b[:-2]):.1f} | "
                          f"{fmt(natural['ratio'])} | {natural['work']} / {natural['lengths']} / "
                          f"{natural['selections']} | {fmt(fixed['ratio'])} |")
        total = compare(paired[0][0]+paired[1][0], paired[0][1]+paired[1][1])
        ratios = [compare(*pair)['ratio'] for pair in paired]
        if total['lengths']:
            verdict = 'Natural speedup withheld because generated lengths differed.'
        elif total['work']:
            verdict = 'Same-policy deployment comparison only. Realized budgets differed.'
        elif min(ratios) >= spec['margin']:
            verdict = ('Meets the 1.02× margin in both halves. Discuss quality.' if arm == 'B' else
                       'Trained deployment meets 1.02× in both halves. Discuss quality without isolating quantization.')
        else:
            verdict = 'No consistent speed case at 1.02×. Keep BF16 as the speed reference.'
        a850, b850 = (paired[0][k]+paired[1][k] for k in (0, 1))
        gap = (max(r['peak'] for r in rows(a850))-max(r['peak'] for r in rows(b850)))/GIB
        lines += [f"**{arm} versus A · {fmt(total['ratio'])} across 850.** {verdict} "
                  f"Paired A took {seconds(a850):,.1f} s and {arm} took {seconds(b850):,.1f} s "
                  f"({850*3600/seconds(a850):.1f} and {850*3600/seconds(b850):.1f} requests/h). "
                  f"Peak allocated savings {gap:+.3f} GiB. "
                  f"Work differed on {total['work']} questions and length on {total['lengths']}.", '']
    lines += ['| Candidate | Order | GPU | A / candidate s | A / candidate requests/h | Natural ratio | '
              'Work / length / lineage differences | Fixed ratio |',
              '|---|---|---:|---:|---:|---:|---:|---:|', *detail, '',
              'Ratios divide matched BF16 seconds by candidate seconds. The aggregate divides paired time sums. '
              'Different stage counts limit ratios to same-policy deployments. Equal counts can hide different '
              'selections. Fixed-32 probes cannot qualify a natural result.', '',
              '## Allocation and request timing', '',
              'Peaks show allocated / reserved GiB. Savings subtract candidate allocation from paired A. '
              'Seconds are sums except mean TTFT. Selector time is included in prefill. CPU preparation overlaps '
              'inference. The complete clock includes media preparation, greedy stopping, string decoding and drain.', '',
              '| Round | GPU | Arm | Natural peak | Saved GiB | 172 peak | 172 saved GiB | Wait | CPU prep | Vision | '
              'Prefill | Selector | Decode | Mean TTFT | Generated IDs | Caps | Final slots % |',
              '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    suite_lines = []
    for i, pair in enumerate(passes):
        for j, windows in enumerate(pair):
            arm, gpu = ROUNDS[i][j], GPUS[j]
            natural = windows[:-2]
            rs = rows(natural)
            control = passes[0 if i < 2 else 3][j][:-2]
            def saving(a, b):
                return f"{(max(r['peak'] for r in rows(a))-max(r['peak'] for r in rows(b)))/GIB:+.3f}"
            special = lambda ws: [w for w in ws if w['rows'][0]['case'] == SPECIAL]
            single = special(natural)
            timing = ' | '.join(f'{sum(r[k] for r in rs):.2f}' for k in
                                ('wait','cpu','vision','prefill','selector','decode'))
            lines.append(f"| {i+1} | {gpu} | {arm} | {peaks(natural)} | {saving(control,natural)} | "
                         f"{peaks(single) if single else '—'} | {saving(special(control),single) if single else '—'} | "
                         f"{timing} | {sum(r['ttft'] for r in rs)/len(rs):.3f} | {sum(r['steps'] for r in rs)} | "
                         f"{sum(r['stop']=='cap' for r in rs)} | "
                         f"{100*sum(r['layers'][-1] for r in rs)/sum(r['visual'] for r in rs):.4f} |")
            for suite in SUITES:
                ws = [w for w in natural if population()[w['rows'][0]['case']]['suite'] == suite]
                suite_lines.append(f'| {i+1} | {gpu} | {arm} | {suite} | {len(rows(ws))} | {seconds(ws):.3f} |')
            for w in single+windows[-2:]:
                r = w['rows'][0]
                suite_lines.append(f"| {i+1} | {gpu} | {arm} | {r['case']} | {r['steps']} IDs | {w['seconds']:.3f} |")
    lines += ['', '## Concurrent timing checks', '']
    for j, gpu in enumerate(GPUS):
        drift = seconds(passes[3][j][:-2])/seconds(passes[0][j][:-2])-1
        lines.append(f"- GPU {gpu} BF16 reverse versus forward wall change {drift:+.2%}"
                     + (' (at least 2%, interpret cautiously).' if abs(drift) >= .02 else '.'))
    skew = max(abs(a['start']-b['start']) for pair in passes for a, b in zip(*pair, strict=True))
    if len(state['attempts']) > 4:
        lines += ['', 'At least one window sequence resumed with fresh loading and warmup. '
                  'Changes in host conditions between sessions may affect comparisons.']
    lines += ['', f'Maximum synchronized start skew {1000*skew:.2f} ms. Host contention and sample differences '
              'can affect elapsed time. These observations cannot identify a kernel effect.', '',
              '## Suite wall times', '', 'Comprehension includes 172. Its separate row is a diagnostic. '
              'TempCompass 0 and VideoMME 14 fixed probes are excluded from natural totals.', '',
              '| Round | GPU | Arm | Suite or probe | Questions or IDs | Seconds |', '|---|---|---|---|---|---|',
              *suite_lines, '', 'Adaptive SparseVLM applies 0.05 at each of blocks 2, 6 and 15. '
              'B+C2+D, 2 fps, adaptive 576 cap, 512-position chunks, greedy EOS or 256 IDs. '
              'EXP-019 used different timing boundaries and retention. No historical times enter these ratios.', '',
              f"Supervised time per GPU {elapsed/3600:.3f} h across {len(state['attempts'])} paired launches. "
              f"Plan `{state['reviewed']}`. Exit 0 for all four completed rounds.", '']
    return '\n'.join(lines)
