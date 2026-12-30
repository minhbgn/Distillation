"""Replay frozen EXP-029 traces without generating or reading benchmark answers."""
from pathlib import Path

from integration.exp029 import analysis, contract as c
from integration.exp029.scored.protocol import ORIGINAL, ORIGINAL_SHA
from integration.exp029.contract import digest, lc, require, sha

HERE = Path(__file__).resolve().parent
MODES = {'base': (2, 1), 'parallel': (2, 2), 'shared': (1, 2)}
ORDERS = [list(MODES), list(reversed(MODES))]
LIMIT = 90*60


def load():
    require(sha(ORIGINAL) == ORIGINAL_SHA, 'EXP-029 trace changed')
    spec = c.plan()
    passes, *_ = analysis.replay(lc.read(ORIGINAL), spec)
    rounds = [[pair for pair in zip(*arms, strict=True) if pair[0]['fixed'] is None]
              for arms in passes]
    # First complete multi-question paired window in each suite of round 2.
    selected = {}
    for pair in rounds[1]:
        rows = pair[0]['rows']
        if len(rows) >= 2:
            selected.setdefault(c.population()[rows[0]['case']]['suite'], pair)
    require(list(selected) == list(c.SUITES), 'Missing suite')
    plan = dict(contract='exp030_cpu_pair_v1', trace=ORIGINAL_SHA, exp029=digest(spec),
                pins=spec['pins'], pipeline=spec['pipeline'], orders=ORDERS, seed=spec['seed'],
                modes={k: list(v) for k, v in MODES.items()}, seconds=LIMIT,
                windows={s: [r['case'] for r in pair[0]['rows']] for s, pair in selected.items()},
                sources={f.name: sha(f) for f in HERE.glob('*.py')})
    return plan, spec, selected, rounds


def service(row):
    seconds = row['request'] - row['wait']
    require(seconds > 0, 'Nonpositive consumer time')
    return seconds


def simulate(cpu, work, width):
    """Apply the same round-robin lane and release rule as pipeline.stream."""
    require(width in (1, 2) and len(cpu) == len(work) > 0, 'Invalid replay dimensions')
    free = [0.] * width
    elapsed = 0.
    ready = []

    def enqueue(i):
        if i < len(cpu):
            lane = i % width
            free[lane] = max(elapsed, free[lane]) + cpu[i]
            ready.append(free[lane])

    for i in range(width):
        enqueue(i)
    for i, duration in enumerate(work):
        elapsed = max(elapsed, ready[i])
        enqueue(i + width)
        elapsed += duration
    return elapsed


def estimate(pair, mode, penalty=1.):
    banks, width = MODES[mode]
    rows = [w['rows'] for w in pair]
    if banks == 1:
        # Conservative paired cost per item before applying sensitivity.
        items = list(zip(*rows, strict=True))
        return simulate([max(r['cpu'] for r in item)*penalty for item in items],
                        [max(map(service, item)) for item in items], width)
    return max(simulate([r['cpu']*penalty for r in stream], list(map(service, stream)), width)
               for stream in rows)


def replay(rounds):
    pairs = [pair for group in rounds for pair in group]
    rows = [r for pair in pairs for w in pair for r in w['rows']]
    wall = sum(w['seconds'] for pair in pairs for w in pair)
    observed = sum(max(w['seconds'] for w in pair) for pair in pairs)
    base = sum(estimate(pair, 'base') for pair in pairs)
    error = sum(abs(estimate(pair, 'base') - max(w['seconds'] for w in pair)) for pair in pairs)
    print(f'{len(rows)} timed requests, {len(pairs)} pairs. Visible wait {sum(r["wait"] for r in rows)/wall:.2%}')
    print(f'Paired seconds observed {observed:.2f}, modeled base {base:.2f}, absolute window error / observed {error/observed:.3%}')
    print('Sensitivity by suite at unchanged preparation costs (paired seconds)')
    for suite in c.SUITES:
        windows = [pair for pair in pairs if c.population()[pair[0]['rows'][0]['case']]['suite'] == suite]
        print(suite, {m: round(sum(estimate(pair, m) for pair in windows), 2) for m in MODES})
    for mode in ('parallel', 'shared'):
        for penalty in (1., 1.25, 1.50):
            seconds = sum(estimate(pair, mode, penalty) for pair in pairs)
            print(f'MODEL ONLY {mode} at {penalty:.2f}x prep cost: {seconds:.2f} s, {base/seconds:.3f}x')
