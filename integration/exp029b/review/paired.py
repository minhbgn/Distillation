"""Offline diagnostics for the verified EXP-029B+C and scored EXP-029 bundles."""
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
AUDITS = ROOT / 'reproduction/GRACE/reports/run_audits'
HISTORY = AUDITS / 'INTERIM_postquant_videos_bf16_w8_r010_videommmu50_20261220T035829_977840Z'
STATIC = AUDITS / 'postquant_static_004_20261213T050159_935831Z'
ARMS = ('A', 'B', 'C', 'D', 'E', 'F', 'A_B5', 'B5', 'C5')


def load(folder):
    path = ROOT / 'integration' / folder
    data = (path / 'result.json').read_bytes()
    assert hashlib.sha256(data).hexdigest() == json.loads((path / 'complete.json').read_text())['result.json']
    return json.loads(data)


def collect(data, previous=False):
    """Read only completed runs without retries. Preserve the two r5 controls."""
    scores, windows = {}, {}
    suffix = '5' if previous else ''
    for arm, cells in data['scores'].items():
        scores[arm+suffix] = {k: v for cell in cells.values() for k, v in cell['correct'].items()}
        windows[arm+suffix] = []
    for index, attempt in enumerate(data['timing']['attempts']):
        assert attempt['round'] == index and attempt['outcome'] == 'ok' and attempt['offset'] == 0
        for pair in attempt['pairs']:
            for gpu, (header, window) in enumerate(zip(attempt['headers'], pair, strict=True)):
                if window['fixed'] is not None:
                    continue
                arm = header['arm']
                if previous and arm == 'A':
                    arm = {0: ('A_B', 'A_C'), 3: ('A_C', 'A_B')}[index][gpu]
                windows[arm+suffix].append(window)
    return scores, windows


def history(videos, rows, scores):
    """Compare old and current flags only after matching identities and lengths."""
    items = {f"{s}-{x['index']}": x for s, suite in videos.items() for x in suite['selected']}
    for arm, parent, model, method in [('A', HISTORY, 'released_bf16', 'baseline_r100'),
                                       ('C', STATIC, 'qat_w8', 'baseline_r100'),
                                       ('F', HISTORY, 'qat_w8', 'sparsevlm_r010')]:
        flags = {}
        for suite in videos:
            for file in (parent / model / suite / method).glob('telemetry-*.jsonl.gz'):
                with gzip.open(file, 'rt') as stream:
                    for line in stream:
                        x = json.loads(line)
                        key = f"{suite}-{x['source_index']}"
                        if key in items:
                            assert key not in flags and items[key]['question_identity'] == x['question_identity']
                            assert rows[arm][key]['visual'] == x['original_input_visual_tokens']
                            assert rows[arm][key]['text'] == x['input_text_tokens']
                            flags[key] = x['correct']
        assert flags.keys() == scores[arm].keys()
        print(arm, 'historical correctness changes', sum(flags[k] != scores[arm][k] for k in flags))
    return {k: v['video_identity'] for k, v in items.items()}


def paired_intervals(scores, identities):
    videos = sorted(set(identities.values()))
    assert len(videos) == 571
    cases = list(identities)
    idx = np.array([videos.index(identities[k]) for k in cases])
    suites = np.array([k.split('-')[0] for k in cases])
    flags = np.array([[scores[a][k] for a in ARMS] for k in cases])
    rng = np.random.default_rng(42)
    draws = []
    for _ in range(50):
        counts = np.zeros((1000, len(videos)))
        np.add.at(counts, (np.arange(1000)[:, None], rng.integers(len(videos), size=counts.shape)), 1)
        weights = counts[:, idx]
        for suite in np.unique(suites):
            mask = suites == suite
            weights[:, mask] *= mask.sum() / weights[:, mask].sum(axis=1)[:, None]
        draws.append(weights @ flags * (100 / len(cases)))
    sample = np.vstack(draws)
    print('Candidate, reference, lost, gained, delta and percentile interval (pp)')
    for i, j in [(3, 0), (4, 1), (5, 2), (6, 0), (7, 1), (8, 2), (6, 3), (7, 4), (8, 5),
                 (1, 0), (2, 0), (4, 3), (5, 3), (5, 4), (4, 0), (5, 0), (7, 0), (8, 0)]:
        diff = flags[:, i] - flags[:, j]
        interval = np.percentile(sample[:, i] - sample[:, j], [2.5, 97.5])
        print(ARMS[i], ARMS[j], (diff < 0).sum(), (diff > 0).sum(), round(diff.mean()*100, 2), interval.round(2))
    penalties = sample[:, 3:6] - sample[:, :3]
    for i in (1, 2):
        print(ARMS[i], 'interaction vs BF16', np.percentile(penalties[:, i] - penalties[:, 0], [2.5, 97.5]).round(2))


def workload(r):
    if 'stages' in r:
        return r['visual_token_layers'], [s['recycled'] for s in r['stages']]
    if 'retained' not in r:
        return 28*r['visual'], []
    sizes = [r['visual'], *r['retained']]
    pools = []
    for n, rank in zip(sizes[:-1], r['ranks'], strict=True):
        dropped = min(n-1, math.floor(.9*(n-rank)))
        pools.append(min(dropped, math.floor(.3*dropped)+1))
    return sum(n*b for n, b in zip(sizes, (2, 4, 9, 13), strict=True)), pools


def compare_clocks(rows, windows):
    """Apply identical arithmetic to both sessions without reconstructing missing timestamps."""
    for arm in ('D', 'A_B5', 'A_C5', 'F', 'C5', 'E', 'B5'):
        cases = rows[arm].values()
        wall = sum(w['seconds'] for w in windows[arm])
        wait = sum(r['wait'] for r in cases)
        decoder = sum(r['prefill'] + r['decode'] for r in cases)
        phases = decoder + sum(r['vision'] + r['staging'] for r in cases)
        gap = None if arm.endswith('5') else round(sum(r['model'] for r in cases) - phases, 3)
        print(arm, 'wall minus wait, phase sum, decoder, continuous minus phase sum (s)',
              round(wall-wait, 3), round(phases, 3), round(decoder, 3), gap)


def diagnostics(rows, windows, scores):
    for arm, cases in rows.items():
        work, pools = zip(*(workload(r) for r in cases.values()))
        print(arm, 'visual token-layers', sum(work), 'first pool', sum(p[0] for p in pools if p),
              'sum of squared pool sizes', sum(n*n for p in pools for n in p))
        peak = max(cases.values(), key=lambda r: r['peak'])
        print('Peak case', peak['case'], 'GiB allocated and final KV', peak['peak']/2**30, peak['kv_bytes']/2**30)
        print('Wall', sum(w['seconds'] for w in windows[arm]), 'caps correct',
              sum(scores[arm][k] for k, r in cases.items() if r['stop'] == 'cap'))
        print({key: round(sum(r.get(key, 0) for r in cases.values()), 3)
               for key in ('wait', 'vision', 'staging', 'prefill', 'selector', 'decode', 'steps')})
    for a, b in zip('ABC', 'DEF', strict=True):
        short = {k for k in scores[a] if k.startswith('tempcompass-')}
        long = scores[a].keys() - short
        print(a, 'short max and long min', max(rows[a][k]['visual'] for k in short),
              min(rows[a][k]['visual'] for k in long))
        print('Exploratory sum of separate windows, no live routing',
              sum(scores[a][k] for k in short) + sum(scores[b][k] for k in long),
              sum(w['seconds'] for arm, keys in [(a, short), (b, long)] for w in windows[arm]
                  if all(r['case'] in keys for r in w['rows'])))
        for threshold in (4096, 8192, 16384):
            print('Visual slots <=', threshold, 'kept dense, correct',
                  sum(scores[a if r['visual'] <= threshold else b][k] for k, r in rows[a].items()))


def main():
    new = load('exp029b/reports/exp029bc_full_r10_850_01')
    old = load('exp029/reports/exp029_r5_scored_850_01')
    spec = new['timing']['spec']
    for key in ('device', 'pack', 'pipeline', 'population', 'harness', 'score_policy'):
        assert spec[key] == old['timing']['spec'][key]
    for suite, cell in new['scores']['A'].items():
        assert cell['sample'] == old['scores']['A_B'][suite]['sample']
    scores, windows = collect(new)
    other, previous = collect(old, previous=True)
    scores.update(other)
    windows.update(previous)
    rows = {a: {r['case']: r for w in ws for r in w['rows']} for a, ws in windows.items()}
    assert scores['A_B5'] == scores['A_C5']
    videos = json.loads((HISTORY / 'protocol.json').read_text())['videos']
    assert hashlib.sha256(json.dumps(videos, sort_keys=True).encode()).hexdigest() == spec['device']['identities']['videos']
    ids = history(videos, rows, scores)
    for a in scores:
        assert scores[a].keys() == rows[a].keys() == ids.keys()
        assert sum(len(w['rows']) for w in windows[a]) == len(ids) == 850
    paired_intervals(scores, ids)
    compare_clocks(rows, windows)
    diagnostics(rows, windows, scores)


if __name__ == '__main__':
    main()
