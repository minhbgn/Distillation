"""Rebuild the BF16-referenced report using only numeric, verified results."""
from uuid import uuid4

from integration.exp029.analysis import fields, fmt, rows, seconds, GIB
from integration.exp029.contract import GPUS, SUITES, lc, population, require, sha
from integration.exp029.scored.protocol import group_windows as r5_windows, LABELS as R5_LABELS
from integration.exp029.scored.report import scores_by_case as r5_scores
from integration.exp029.scored.scoring import ordered_cases
from . import analysis
from .protocol import history, plan, group_windows, LABELS, ARMS, R10


def total(windows, key='model'):
    return sum(r[key] for r in rows(windows))


def compare(control, candidate):
    left, right = rows(control), rows(candidate)
    require(left and [r['case'] for r in left] == [r['case'] for r in right], 'Unpaired requests')
    changed = sum(a['steps'] != b['steps'] for a, b in zip(left, right, strict=True))
    return changed, total(control)/total(candidate), None if changed else seconds(control)/seconds(candidate)


def natural(windows):
    return [w for w in windows if w['fixed'] is None]


def fixed(windows):
    return seconds([w for w in windows if w['fixed'] == 32])


def scores_by_case(cells, arms=ARMS):
    require(cells.keys() == set(arms), 'Missing scored deployment')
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


def summary(data, spec):
    fields(data, 'timing scores')
    state = data['timing']
    passes, _, _, elapsed = analysis.replay(state, spec)
    groups = group_windows(passes)
    scores = scores_by_case(data['scores'], spec['score_sets'])
    joint = spec.get('with_r10', False)
    prior = history()
    old_scores = r5_scores(prior['scores'])
    historical = [[[], []] for _ in range(4)]
    for attempt in prior['timing']['attempts']:
        for pair in attempt['pairs']:
            for stream, window in zip(historical[attempt['round']], pair, strict=True):
                stream.append(window)
    old = r5_windows(historical)
    for key in groups:
        require({r['case'] for r in rows(groups[key])} == scores[key].keys() == population().keys()
                and all(data['scores'][key][s]['sample'] == prior['scores']['A_B'][s]['sample'] for s in SUITES),
                'Sample mismatch vs scored r5')
    title = 'EXP-029B+C · Full and adaptive r10' if joint else 'EXP-029B · Full context'
    lines = [f'# {title} · Qwen3-VL-2B', '',
             'The primary reference is fresh unpruned BF16 on the same questions and GPU as each candidate. '
             'Each pass covers 850 natural answers. Percentages count questions equally. '
             'Capped answers remain in the denominator. Interpret affected scores cautiously.', '',
             '| Deployment | TempCompass | VideoMME | Perception | Comprehension | Adaptation | Correct | '
             'Overall | Δ vs BF16 (pp) | Model s | BF16 / model | Wall s | Requests/h | Peak GiB | Caps |',
             '|---|' + '---:|'*14]
    order_keys = ('A', 'D', 'C', 'F', 'B', 'E') if joint else ('A', 'C', 'B')
    for key in order_keys:
        ref = 'A'
        wins = groups[key]
        count = sum(scores[key].values())
        pct = [100*sum(scores[key][n] for n in ordered_cases(s))/size for s, size in SUITES.items()]
        cells = ' | '.join(f'{x:.2f}' for x in pct)
        delta = 100*(count-sum(scores[ref].values()))/850
        lines.append(f"| {LABELS[key]} | {cells} | {count}/850 | {count/850:.2%} | {delta:+.2f} | "
                     f"{total(wins):.2f} | {total(groups[ref])/total(wins):.4f}× | {seconds(wins):.2f} | "
                     f"{850*3600/seconds(wins):.2f} | {max(r['peak'] for r in rows(wins))/GIB:.3f} | "
                     f"{sum(r['stop']=='cap' for r in rows(wins))} |")
    lines += ['', 'A denotes the single BF16 reference. '
              'B denotes LightCompress W8A8 and C denotes optimized QAT W8A16. '
              + ('D, E and F are their respective adaptive r10 deployments. ' if joint else '') +
              'Model ratios describe observed totals including output-length changes. '
              'Model time runs from vision and embeddings through synchronized generation. '
              'Wall time also includes overlapped media preparation, text decoding and drain. '
              'Both clocks exclude persistence and scoring.', '',
              '## Paired timing decision', '',
              'The end-to-end ratio is withheld on any output-length mismatch. '
              'The 1.02× criterion applies to both GPU halves separately. Execution order reverses across devices.', '',
              '| Candidate | Order | GPU | Changed lengths | Model ratio | End-to-end ratio | Fixed-32 wall ratio | Natural criterion |',
              '|---|---|---|---:|---:|---:|---:|---|']
    for key in order_keys[1:]:
        passed = True
        for j, gpu in enumerate(GPUS):
            order = [pair[j] for pair in spec['rounds']]
            control, candidate = passes[order.index('A')][j], passes[order.index(key)][j]
            changed, model, wall = compare(natural(control), natural(candidate))
            passed &= wall is not None and wall >= spec['margin']
            lines.append(f"| {key} | {''.join(order)} | {gpu} | {changed}/425 | "
                         f"{fmt(model)} | {fmt(wall)} | {fixed(control)/fixed(candidate):.4f}× | — |")
        changed, model, wall = compare(groups['A'], groups[key])
        lines.append(f"| {key} | All | Both | {changed}/850 | {fmt(model)} | {fmt(wall)} | — | "
                     f"{'Meets' if passed else 'Misses'} natural criterion |")
    lines += ['', '## Suite breakdown', '',
              '| Arm | Suite | Correct | Lost vs BF16 | Gained | Caps | Model s | Wall s | IDs | Visual slots |',
              '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for key, wins in groups.items():
        ref = scores['A']
        for suite, size in SUITES.items():
            subset = [w for w in wins if population()[w['rows'][0]['case']]['suite'] == suite]
            names = ordered_cases(suite)
            result = scores[key]
            lines.append(f"| {key} | {suite} | {sum(result[n] for n in names)}/{size} | "
                         f"{sum(result[n]<ref[n] for n in names)} | {sum(result[n]>ref[n] for n in names)} | "
                         f"{sum(r['stop']=='cap' for r in rows(subset))} | {total(subset):.2f} | "
                         f"{seconds(subset):.2f} | {total(subset,'steps')} | {total(subset,'visual')} |")
    if joint:
        lines += ['', '## Adaptive r10 retention and pruning effect', '',
                  'The 10% setting applies at each selection. Final retention includes merged tokens. '
                  'Selection time is already included in prefill. This secondary table compares the same precision '
                  'with and without pruning. All full passes precede r10, so session drift can affect the comparison.',
                  '', '| r10 | Block 2 | Block 6 | Block 15 | Selector s | Δ vs own full (pp) | Own full / r10 model |',
                  '|---|---:|---:|---:|---:|---:|---:|']
        for key, base in R10.items():
            wins = groups[key]
            kept = [sum(r['retained'][i] for r in rows(wins))/total(wins, 'visual') for i in range(3)]
            delta = 100*(sum(scores[key].values())-sum(scores[base].values()))/850
            lines.append(f"| {LABELS[key]} | {kept[0]:.4%} | {kept[1]:.4%} | {kept[2]:.4%} | "
                         f"{total(wins,'selector'):.2f} | {delta:+.2f} | {total(groups[base])/total(wins):.4f}× |")
    lines += ['', '## Earlier EXP-029 r5 results relative to fresh full BF16', '',
              'Separate sessions. Estimated r5 model seconds sum vision, staging, prefill including selection, '
              'and decode. These ratios cannot establish a matched pruning speedup.', '',
              '| Pruned deployment | Correct | Accuracy | Δ vs full BF16 (pp) | Final slots | Est. BF16 / model |',
              '|---|---:|---:|---:|---:|---:|']
    for key, wins in old.items():
        ref = 'A'
        count = sum(old_scores[key].values())
        estimate = sum(total(wins, k) for k in analysis.PHASES)
        retained = sum(r['layers'][-1] for r in rows(wins))/total(wins, 'visual')
        lines.append(f"| {R5_LABELS[key]} | {count}/850 | {count/850:.2%} | "
                     f"{100*(count-sum(scores[ref].values()))/850:+.2f} | {retained:.4%} | "
                     f"≈{total(groups[ref])/estimate:.3f}× |")
    lines += ['', f"Full retention throughout EXP-029B. Supervised {elapsed/3600:.3f} h per GPU across "
              f"{len(state['attempts'])} launches. Plan `{state['reviewed']}`. All {len(passes)} rounds completed.", '']
    return '\n'.join(lines)


def verify(folder, spec=None):
    files = ('result.json', 'summary.md')
    require(not folder.is_symlink() and {f.name for f in folder.iterdir()} == {*files, 'complete.json'}
            and all(f.is_file() and not f.is_symlink() and f.stat().st_size <= 16*2**20 for f in folder.iterdir())
            and lc.read(folder/'complete.json') == {k: sha(folder/k) for k in files}, 'Bundle integrity failure')
    data = lc.read(folder/'result.json')
    if spec is None:
        saved = data['timing']['spec']
        spec = plan(saved['seconds_per_gpu']//3600, saved['with_r10'])
    text = summary(data, spec)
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
    require(not dest.exists() and not dest.is_symlink(), 'Report already exists')
    stage.rename(dest)
    print(text)
    print('Verified scored bundle', dest)
