"""Read-only EXP-025V review. Recompute secondary decoder totals and r5 count bounds.

Run with python -m integration.exp025v.supervisor_analysis from the parent root.
The hypothetical r5 counts hold historical lengths, pivots and query raters fixed.
"""
from collections import Counter
import gzip
import json
from math import floor
from statistics import median

from . import q3
from .v3_contract import GRACE, HERE, lc, require, sha

RESULT = HERE/'reports/q3_20261229T094733_493221Z'
HISTORY = GRACE/'reports/run_audits/INTERIM_postquant_videos_bf16_w8_r010_videommmu50_20261220T035829_977840Z'


def decoder_totals():
    q3.verify(RESULT)
    rows = lc.read(RESULT/'result.json')['data']['rows']
    for size in ('2B', '8B'):
        for index, length in enumerate((512, 2048, 8192)):
            for order in (0, 1, None):
                samples = [[sample for row in rows if (row['size'], row['arm']) == (size, arm)
                            and order in (None, row['order']) for sample in row['cells'][index]['samples']]
                           for arm in ('bf16', 'w8a8')]
                totals = [[s['prefill_ms']+s['decode_ms'] for s in arm] for arm in samples]
                bf, w8 = map(median, totals)
                if order is None:
                    for key in ('prefill_ms', 'decode_ms', 'allocated', 'reserved'):
                        x, y = [median(s[key] for s in arm) if key.endswith('_ms') else
                                max(s[key] for s in arm)/2**30 for arm in samples]
                        print(size, length, key, f'BF16 {x:.4f}, W8A8 {y:.4f}, difference {y-x:+.4f}')
                print(size, length, 'pooled' if order is None else f'order {order+1}',
                      f'combined ms {bf:.3f} / {w8:.3f}, speedup {bf/w8:.4f}, '
                      f'upper observed bound {max(totals[0])/min(totals[1]):.4f}')


def adaptive_count(n, fraction, rank):
    # GRACE evaluation/protocols/video_reducers.py, sparse_selection
    drop = min(n-1, floor((1-fraction)*(n-rank)))
    recycle = min(drop, floor(.3*drop)+1)
    return n-drop+min(recycle, floor(.1*recycle)+1)


def counts(method, row, fraction, bound=None):
    n = row['original_input_visual_tokens']
    if method == 'fastv':
        return [n]*2 + [max(1, round(n*fraction))]*26
    events = row['selection_events']
    if method == 'dart':
        pivots = len(events[0]['pivot_positions'])
        images = len(events[0]['image_pivot_positions'])
        keep = min(n, max(1, images+pivots*floor(n*fraction/pivots)))
        return [n]*2 + [keep]*26
    require(method == 'sparsevlm', 'Unknown reducer')
    result = [n]*2
    require([e['score_layer'] for e in events] == [1, 5, 14], 'Unexpected schedule')
    raters = events[0]['rater_original_positions']
    for event, layers in zip(events, (4, 9, 13), strict=True):
        require(event['rater_original_positions'] == raters, 'Query raters changed')
        # The priority matrix has one row per frozen query rater. Its rank can
        # change after pruning. Propagate the extrema, never copy later r10 ranks.
        rank = {None: event['priority_rank'], 'low': 0, 'high': min(n, len(raters))}[bound]
        require(0 <= rank <= min(n, len(raters)), 'Invalid priority rank')
        n = adaptive_count(n, fraction, rank)
        result.extend([n]*layers)
    return result


def retention():
    require(sha(HISTORY/'manifest.json') == '2e17e80b3f248d860e96aeab89e3e8c033f3526c59f1a23385e1611b66fb56b8',
            'Wrong EXP-019 manifest')
    files = lc.read(HISTORY/'manifest.json')['files']
    population = None
    for method in ('fastv', 'dart', 'sparsevlm'):
        seen, totals = {}, Counter()
        for path in sorted(HISTORY.glob(f'qat_w8/*/{method}_r010/telemetry-*.jsonl.gz')):
            require(sha(path) == files[str(path.relative_to(HISTORY))]['sha256'], 'Changed telemetry')
            with gzip.open(path) as stream:
                for line in stream:
                    row = json.loads(line)
                    key = (path.parents[1].name, row['index'])
                    require(key not in seen, 'Duplicate row')
                    seen[key] = row['question_identity'], row['original_input_visual_tokens']
                    actual = counts(method, row, .1)
                    require(actual == row['decoder_layer_visual_tokens'], 'Cannot reconstruct r10')
                    for label, layers in [('r10', actual), ('low', counts(method, row, .05, 'low')),
                                          ('high', counts(method, row, .05, 'high'))]:
                        totals[label, 'slots'] += layers[-1]
                        totals[label, 'work'] += sum(layers)
        if population is None:
            population = seen
        n = sum(length for _, length in seen.values())
        require(seen == population and len(seen) == 850 and n == 26388977, 'Unmatched r10 population')
        for label in ('r10', 'low', 'high'):
            slots, work = totals[label, 'slots'], totals[label, 'work']
            print(method, label, f'final slots {slots} ({100*slots/n:.5f}%), visual token-layers '
                  f'{work} ({100*work/(28*n):.5f}%), change vs r10 {100*(work/totals["r10","work"]-1):+.3f}%')


if __name__ == '__main__':
    decoder_totals()
    retention()
