"""Scored successor to the source-bound r5 timing experiment."""
from functools import cache
from pathlib import Path

from .. import contract as c, analysis, adapter
from ..contract import digest, lc, p, require, sha, population, SUITES, GPUS, ROUNDS
from evaluation.protocols import postquant_videos as videos

HERE = Path(__file__).resolve().parent
ORIGINAL = c.HERE/'reports/exp029_r5_850_01/result.json'
ORIGINAL_SHA = '43912cefc5f1d4020416429ccd8011feadb3e5c1c2643b261e496a7f4fa8d3fd'
HISTORY = p.EXP/'video_r010_results_20261220.csv'
HISTORY_SHA = '5fd2068fd0b27fe9e433e73ccb283a0f036b3dfa841fcffadc4deba371fb9e4a'
# BF16 is measured twice. Keep the control paired with each candidate separate.
PAIRS = {'A_B': ((0, 0), (3, 1)), 'B': ((1, 0), (2, 1)),
         'A_C': ((0, 1), (3, 0)), 'C': ((1, 1), (2, 0))}
LABELS = {'A_B': 'BF16 for B', 'B': 'LightCompress W8A8',
          'A_C': 'BF16 for C', 'C': 'QAT W8A16'}


@cache
def sample():
    return videos.screen(p.read(p.STATIC/'protocol.json'))


def sources():
    return c.sources() | {str(f.relative_to(c.ROOT)): sha(f) for f in HERE.glob('*.py')}


def plan():
    from evaluation.runners.run_lmms_matrix import COMMIT
    require(sha(HISTORY) == HISTORY_SHA, 'EXP-019 table drift')
    base = c.plan()
    require(sha(ORIGINAL) == ORIGINAL_SHA and lc.read(ORIGINAL)['spec'] == base,
            'Original r5 protocol changed')
    require(p.digest(sample()['videos']) == base['device']['identities']['videos'], 'Sample drift')
    return dict(base, contract='exp029_matched_r5_scored_v2', sources=sources(), scoring=True,
                harness=COMMIT, original=ORIGINAL_SHA, exp019=HISTORY_SHA, score_sets=list(PAIRS),
                score_policy='all_natural_once_per_pass_no_fixed_no_warmup_v1')


def group_windows(passes):
    return {label: [w for i, j in slots for w in passes[i][j] if w['fixed'] is None]
            for label, slots in PAIRS.items()}


def private_record(window, predictions, reviewed, number, gpu, index):
    """Bind text and IDs to an exact natural window. This object never enters the report."""
    require(window['fixed'] is None, 'Fixed probes are unscored')
    for row, pred in zip(window['rows'], predictions, strict=True):
        analysis.fields(pred, 'case question raw tokens')
        ids = pred['tokens']
        require(pred['case'] == row['case'] and isinstance(pred['raw'], str)
                and pred['question'] == population()[row['case']]['question_identity']
                and isinstance(ids, list) and all(type(t) is int and t >= 0 for t in ids)
                and len(ids) == row['steps'] and digest(ids) == row['output']
                and adapter.stop_reason(ids, None) == row['stop'], 'Prediction / timing mismatch')
    data = dict(reviewed=reviewed, gpu=gpu, arm=ROUNDS[number][GPUS.index(gpu)], round=number,
                index=index, window=digest(window), predictions=predictions)
    return dict(data=data, sha256=digest(data))


def collect(root, state, *, complete):
    """Follow only journaled windows, including the original launch after a resume."""
    identities = {}
    answers = {label: {} for label in PAIRS}
    labels = {slot: key for key, slots in PAIRS.items() for slot in slots}
    for seq, attempt in enumerate(state['attempts']):
        number = attempt['round']
        if attempt['pairs']:
            for gpu in GPUS:
                stamps = lc.read(p.audit.safe(root, f'launch-{seq:04}/{gpu}/sample.json'))
                require(stamps.keys() == SUITES.keys() and all(lc.identity(v) for v in stamps.values())
                        and (not identities or identities == stamps), 'Inconsistent preflight identities')
                identities = stamps
        for i, pair in enumerate(attempt['pairs'], attempt['offset']):
            for j, window in enumerate(pair):
                if window['fixed'] is not None:
                    continue
                gpu = GPUS[j]
                path = p.audit.safe(root, f'launch-{seq:04}/{gpu}/answers-{i}.json')
                item = lc.read(path)
                preds = item['data']['predictions']
                expected = private_record(window, preds, state['reviewed'], number, gpu, i)
                require(digest(item) == digest(expected), 'Damaged or misplaced private predictions')
                group = answers[labels[number, j]]
                for pred in preds:
                    require(pred['case'] not in group, 'Duplicate prediction')
                    group[pred['case']] = pred
    if complete:
        require(all(group.keys() == population().keys() for group in answers.values()),
                'Missing natural answers')
    return answers, identities
