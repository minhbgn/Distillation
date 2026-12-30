"""Numeric handoff. Recompute scores and timings without transporting any answer text."""
import csv
from uuid import uuid4

from .protocol import (analysis, group_windows, lc, require, sha, plan, HISTORY, HISTORY_SHA,
                       LABELS, ORIGINAL, PAIRS, SUITES)
from .scoring import ordered_cases


def scores_by_case(cells):
    require(cells.keys() == PAIRS.keys(), 'Missing scored deployment')
    identities, scores = {}, {}
    for label, suites in cells.items():
        require(suites.keys() == SUITES.keys(), 'Missing scored suite')
        scores[label] = {}
        for suite, cell in suites.items():
            analysis.fields(cell, 'sample native_pct correct')
            flags = cell['correct']
            require(lc.identity(cell['sample']) and identities.setdefault(suite, cell['sample']) == cell['sample']
                    and set(flags) == set(ordered_cases(suite))
                    and all(type(v) is int and v in (0, 1) for v in flags.values())
                    and analysis.number(cell['native_pct']) and cell['native_pct'] <= 100
                    and abs(100*sum(flags.values())/len(flags)-cell['native_pct']) <= .00051,
                    'Invalid or incomplete correctness')
            scores[label].update(flags)
    return scores


def historical(scores):
    require(sha(HISTORY) == HISTORY_SHA, 'EXP-019 table drift')
    with HISTORY.open() as stream:
        rows = {r['arm']: int(r['correct']) for r in csv.DictReader(stream)
                if r['suite'] == 'all' and int(r['n']) == 850}
    full, r10 = rows['W8'], rows['W8_adaptive_SparseVLM_r010']
    r5 = sum(scores['C'].values())
    return ['## Historical context for the retention question', '',
            f'EXP-019 reported {full}/850 full W8 and {r10}/850 adaptive r10. '
            f'This QAT W8A16 r5 run scored {r5}/850, a change of {100*(r5-full)/850:+.2f} pp versus '
            f'historical full W8 and {100*(r5-r10)/850:+.2f} pp versus historical r10. '
            f'The r5 score is {100*r5/full:.2f}% of the historical full score. '
            'The pipeline and packed execution changed. These descriptive differences cannot establish '
            'a matched degradation threshold. No full or r10 inference ran in this comparison.', '']


def summary(data, spec):
    analysis.fields(data, 'timing scores')
    state = data['timing']
    passes, *_ = analysis.replay(state, spec)
    groups = group_windows(passes)
    scores = scores_by_case(data['scores'])
    old = lc.read(ORIGINAL)
    previous = group_windows(analysis.replay(old, old['spec'])[0])
    lines = ['## Accuracy and complete inference time', '',
             'Each row counts 850 natural questions once. A is shown separately for each paired control. '
             'The 16 fixed probes and all warmups are excluded. Caps remain in the denominator. '
             'Treat comparisons affected by caps as provisional. '
             'Timing ends before private writes and offline scoring.', '',
             '| Deployment | Correct | Accuracy | Seconds | Requests/h | Peak GiB | Caps | Final slots | Changed outputs vs v1 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for label, windows in groups.items():
        rows = analysis.rows(windows)
        prev = {r['case']: r for r in analysis.rows(previous[label])}
        require(len(rows) == 850 and {r['case'] for r in rows} == set(scores[label])
                and all(r['input'] == prev[r['case']]['input'] for r in rows), 'Original input mismatch')
        changed = sum(r['output'] != prev[r['case']]['output'] for r in rows)
        sec = analysis.seconds(windows)
        final = sum(r['layers'][-1] for r in rows)/sum(r['visual'] for r in rows)
        count = sum(scores[label].values())
        lines.append(f"| {LABELS[label]} | {count}/850 | {count/850:.2%} | {sec:.2f} | {850*3600/sec:.2f} | "
                     f"{max(r['peak'] for r in rows)/analysis.GIB:.3f} | {sum(r['stop']=='cap' for r in rows)} | "
                     f"{final:.4%} | {changed} |")
    lines += ['', '## Paired correctness at r5', '',
              'Lost and gained count changes relative to the BF16 control on the same GPU and questions.', '',
              '| Candidate | Suite | N | BF16 | Candidate | Change (pp) | Lost | Gained |',
              '|---|---|---:|---:|---:|---:|---:|---:|']
    for label in ('B', 'C'):
        a, b = scores['A_'+label], scores[label]
        for suite in [*SUITES, 'All']:
            names = ordered_cases(suite) if suite != 'All' else list(a)
            n = len(names)
            left, right = sum(a[k] for k in names), sum(b[k] for k in names)
            lost = sum(a[k] > b[k] for k in names)
            gained = sum(a[k] < b[k] for k in names)
            lines.append(f'| {label} | {suite} | {n} | {left/n:.2%} | {right/n:.2%} | '
                         f'{100*(right-left)/n:+.2f} | {lost} | {gained} |')
    repeat = sum(scores['A_B'][k] != scores['A_C'][k] for k in scores['A_B'])
    lines += ['', f'BF16 controls differed in correctness on {repeat}/850 questions.', '',
              *historical(scores), '## Timing decision', '']
    timing = analysis.summary(state, spec).replace(' Accuracy was not scored.', '')
    intro, table = timing.split('**B versus A', 1)
    return intro + '\n'.join(lines) + '\n**B versus A' + table


def verify(folder, spec=None):
    files = ('result.json', 'summary.md')
    require(not folder.is_symlink() and {f.name for f in folder.iterdir()} == {*files, 'complete.json'}
            and all(f.is_file() and not f.is_symlink() and f.stat().st_size <= 16*2**20 for f in folder.iterdir())
            and lc.read(folder/'complete.json') == {k: sha(folder/k) for k in files}, 'Bundle integrity failure')
    text = summary(lc.read(folder/'result.json'), plan() if spec is None else spec)
    require((folder/'summary.md').read_text() == text, 'Scored summary drift')
    return text


def export(root, dest, state, scores, spec):
    # Never serialize the private records or native lmms samples into the report.
    data = dict(timing=state, scores=scores)
    text = summary(data, spec)
    stage = root/('bundle-'+uuid4().hex)
    stage.mkdir()
    lc.write(stage/'result.json', data)
    (stage/'summary.md').write_text(text)
    lc.write(stage/'complete.json', {k: sha(stage/k) for k in ('result.json', 'summary.md')})
    verify(stage, spec)
    dest.parent.mkdir(exist_ok=True)
    require(not dest.exists(), 'Report already exists')
    stage.rename(dest)
    print(text)
    print('Verified scored bundle', dest)
