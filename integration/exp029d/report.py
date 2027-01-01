"""EXP-029D. Derive the public comparison only from numeric results."""
from uuid import uuid4

from integration.exp029.analysis import fields, rows, seconds, GIB
from integration.exp029.contract import GPUS, SUITES, lc, require, sha
from integration.exp029b import analysis as historical
from integration.exp029b.report import total, scores_by_case
from . import analysis
from .protocol import reference, plan, bc, ARMS, ROUNDS, corresponding


def summary(data, spec):
    fields(data, 'timing scores')
    state = data['timing']
    passes, _, _, elapsed = analysis.replay(state, spec)
    scores = scores_by_case(data['scores'])
    prior = reference()
    require(all(data['scores']['A'][s]['sample'] == prior['scores']['A'][s]['sample'] for s in SUITES),
            'Scoring population differs from B+C')
    prev = prior['timing']
    baselines, *_ = historical.replay(prev, prev['spec'])
    old = bc.group_windows(baselines)
    new = bc.group_windows(passes)
    original = scores_by_case(prior['scores'], bc.ALL_ARMS)
    ratio = spec['selector']['retention']
    lines = [f'# EXP-029D · Adaptive SparseVLM at {ratio:.2%} per stage', '',
             'A = BF16 SFT, B = LightCompress W8A8, C = optimized QAT W8A16. '
             'Same GPU and question assignment as EXP-029C. Full and r10 are from the earlier session. '
             'Current BF16 is the same-session pruning control. '
             'All speed ratios are descriptive reference seconds divided by current seconds. '
             'Changed lengths preclude matched wall claims. Capped answers stay in the denominator.', '',
             '| Arm | Suite | Correct | Accuracy | Caps | Model s | Wall s | Req/h | Peak / reserved GiB | Mean TTFT s | Generated IDs |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    comparisons = ['', '## Comparisons on the same questions', '',
                   '| Arm | Suite | Reference | Reference correct | Lost / gained | Δ pp | Ref model / wall s | Model ratio | Observed wall ratio | Length changes | Peak saved GiB |',
                   '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    phases = ['', '## Time breakdown in seconds', '',
              'Preparation overlaps inference. Wait is the exposed portion. Probe includes frame sampling. '
              'Transfer covers the initial input move. Video group transfers are inside vision. '
              'Selection includes merging and is inside prefill. TTFT starts before visible wait.', '',
              '| Arm | Suite | Prep | Wait | Media | Probe | Geometry | Reopen | Frame decode | Resize | Stack | Processor | Transfer | Vision | Staging | Prefill | Selection | Token decode | Output text | Drain |',
              '|---|---|'+ '---:|'*18]
    work = ['', '## Retention and repeatability', '',
            'Retention divides summed surviving visual positions by the original count. '
            'Repeat differences compare natural predictions to the prior run at this retention, when available.', '',
            '| Arm | Suite | Original visual / text | Block 2 | Block 6 | Block 15 | Visual token-layers | Changed IDs / correctness / selection / KV |',
            '|---|---|---:|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        r10 = next(k for k, v in bc.R10.items() if v == arm)
        for suite in (*SUITES, 'All'):
            def select(ws):
                return [w for w in ws if suite == 'All' or w['rows'][0]['case'].split('-')[0] == suite]
            wins = select(new[arm])
            rr = rows(wins)
            keys = [r['case'] for r in rr]
            count = len(rr)
            correct = sum(scores[arm][k] for k in keys)
            peak = max(r['peak'] for r in rr)
            wall = seconds(wins)
            lines.append(f"| {arm} | {suite} | {correct}/{count} | {correct/count:.2%} | "
                         f"{sum(r['stop']=='cap' for r in rr)} | {total(wins):.3f} | {wall:.3f} | "
                         f"{3600*count/wall:.2f} | {peak/GIB:.3f} / {max(r['reserved'] for r in rr)/GIB:.3f} | "
                         f"{total(wins,'ttft')/count:.3f} | {total(wins,'steps')} |")
            refs = [('own full', old[arm], original[arm]), ('own r10', old[r10], original[r10])]
            if arm != 'A':
                refs.extend([('BF16 full', old['A'], original['A']), ('current BF16', new['A'], scores['A'])])
            for label, windows, reference_scores in refs:
                ctrl = select(windows)
                before = rows(ctrl)
                require([r['case'] for r in before] == keys, 'Unmatched historical order')
                losses = sum(reference_scores[k] > scores[arm][k] for k in keys)
                gains = sum(reference_scores[k] < scores[arm][k] for k in keys)
                changed = sum(x['steps'] != y['steps'] for x, y in zip(before, rr, strict=True))
                comparisons.append(f"| {arm} | {suite} | {label} | {correct+losses-gains}/{count} | "
                                   f"{losses} / {gains} | {100*(gains-losses)/count:+.2f} | "
                                   f"{total(ctrl):.3f} / {seconds(ctrl):.3f} | {total(ctrl)/total(wins):.5f}× | "
                                   f"{seconds(ctrl)/wall:.5f}× | {changed} | {(max(r['peak'] for r in before)-peak)/GIB:+.3f} |")
            values = [total(wins, 'cpu'), total(wins, 'wait')]
            values.extend(sum(r['prep'][k] for r in rr) for k in
                          ('media','probe','geometry','reopen','decode','resize','stack','processor'))
            values.extend(total(wins, k) for k in
                          ('transfer','vision','staging','prefill','selector','decode','output_text'))
            values.append(sum(w['drain'] for w in wins))
            phases.append(f"| {arm} | {suite} | " + ' | '.join(f'{v:.4f}' for v in values) + ' |')
            prior_rows = corresponding(arm, ratio)
            changes = 'n/a'
            if prior_rows:
                previous = (original[r10] if ratio == bc.RATIO else
                            bc.history()['scores']['A_B' if arm == 'A' else arm])
                if ratio != bc.RATIO:
                    previous = {k: v for cell in previous.values() for k, v in cell['correct'].items()}
                diffs = [sum(r[key] != prior_rows[r['case']][key] for r in rr)
                         for key in ('output', 'lineage', 'cache')]
                diffs.insert(1, sum(previous[k] != scores[arm][k] for k in keys))
                changes = ' / '.join(map(str, diffs))
            n = total(wins, 'visual')
            stages = [sum(r['retained'][i] for r in rr) for i in range(3)]
            layers = sum(nv*blocks for nv, blocks in zip([n, *stages], (2,4,9,13), strict=True))
            work.append(f"| {arm} | {suite} | {n} / {total(wins,'text')} | "
                        + ' | '.join(f'{v/n:.5%}' for v in stages) + f' | {layers} | {changes} |')
    extra = ['', '## Device halves and fixed probes', '',
             '| GPU | Arm | Natural model / wall s | r10 / current model | r10 / current wall (observed) | Length changes | Fixed-32 wall s (r10 / current) |',
             '|---|---|---:|---:|---:|---:|---:|']
    for i, pair in enumerate(ROUNDS):
        for j, arm in enumerate(pair):
            ref, cur = baselines[i+3][j], passes[i][j]
            x, y = [[w for w in stream if w['fixed'] is None] for stream in (ref, cur)]
            fixed = [seconds([w for w in stream if w['fixed']]) for stream in (ref, cur)]
            changed = sum(a['steps'] != b['steps'] for a, b in zip(rows(x), rows(y), strict=True))
            extra.append(f'| {GPUS[j]} | {arm} | {total(y):.2f} / {seconds(y):.2f} | {total(x)/total(y):.5f}× | '
                         f'{seconds(x)/seconds(y):.5f}× | {changed} | {fixed[0]:.2f} / {fixed[1]:.2f} |')
    extra += ['', '## BF16 two-token checks outside natural timing and accuracy', '',
              '| Case | Setting | Retained slots | Model s | Peak GiB | Final KV GiB |',
              '|---|---:|---|---:|---:|---:|']
    for attempt in state['attempts']:
        for h in attempt['headers']:
            for r in h['pilot']:
                extra.append(f"| {r['case']} | {r['retention']:.3%} | {r['retained']} | {r['model']:.4f} | "
                             f"{r['peak']/GIB:.4f} | {r['kv_bytes']/GIB:.4f} |")
    extra += ['', f"Supervised {elapsed/3600:.3f} h per GPU across {len(state['attempts'])} launches. "
              f"Scoring ran outside inference. Plan {state['reviewed']}.", '']
    return '\n'.join(lines + comparisons + phases + work + extra)


def verify(folder, spec=None):
    files = ('result.json', 'summary.md')
    require(not folder.is_symlink() and {f.name for f in folder.iterdir()} == {*files, 'complete.json'}
            and all(f.is_file() and not f.is_symlink() and f.stat().st_size <= 16*2**20 for f in folder.iterdir())
            and lc.read(folder/'complete.json') == {k: sha(folder/k) for k in files}, 'Bundle integrity failure')
    data = lc.read(folder/'result.json')
    if spec is None:
        saved = data['timing']['spec']
        spec = plan(saved['selector']['retention'])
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
