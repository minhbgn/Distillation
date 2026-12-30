"""EXP-029B full context, anchored to the frozen EXP-029 scored workload."""
from pathlib import Path
from functools import cache

from integration.exp029.scored import protocol as previous
from integration.exp029.contract import ROOT, GPUS, SUITES, p, require, sha, digest, lc, population, schedule

HERE = Path(__file__).resolve().parent
R5 = previous.c.HERE/'reports/exp029_r5_scored_850_01/result.json'
R5_SHA = 'b80f5c83d4a0ec19ab3259be49611c31a9f053a4c80859cd398d0fb379befab7'


def sources():
    return previous.sources() | {str(f.relative_to(ROOT)): sha(f) for f in HERE.glob('*.py')}


@cache
def history():
    require(sha(R5) == R5_SHA, 'Scored r5 evidence drift')
    return lc.read(R5)


@cache
def inputs():
    return {r['case']: r['input'] for a in history()['timing']['attempts'] for pair in a['pairs']
            for w in pair if w['fixed'] is None for r in w['rows']}


# Each question stays on one device through all three passes, in opposite model orders.
ROUNDS = ('AC', 'BB', 'CA')
ARMS = ('A', 'B', 'C')
LABELS = dict(A='BF16 SFT', B='LightCompress W8A8', C='QAT W8A16')


def plan(hours):
    require(type(hours) is int and 1 <= hours <= 24, 'Choose a cumulative limit of 1–24 hours per GPU')
    prior = previous.plan()
    require(history()['timing']['spec'] == prior and inputs().keys() == population().keys(),
            'Previous workload changed')
    require(len(schedule(0)) == len(schedule(1)) == 48, 'Unequal window counts')
    base = {k: v for k, v in prior.items() if k not in ('selector', 'design', 'original')}
    return dict(base, contract='exp029b_three_dense_v1', sources=sources(), scored_r5=R5_SHA,
                rounds=list(ROUNDS), score_sets=list(ARMS), half_by_gpu={'2': 0, '4': 1},
                r5_plan=digest(prior), seconds_per_gpu=hours*3600, method='baseline', retention=1.,
                model_clock='video_trial_runtime.generate/model_seconds',
                wall_clock='synchronized_window_through_decoded_text_and_drain')


def group_windows(passes):
    return {arm: [w for j in range(2) for i, pair in enumerate(ROUNDS) if pair[j] == arm
                  for w in passes[i][j] if w['fixed'] is None] for arm in ARMS}


def private_record(window, predictions, reviewed, number, gpu, index):
    """Bind text and IDs to an exact natural window. This object never enters the report."""
    require(window['fixed'] is None, 'Fixed probes are unscored')
    for row, pred in zip(window['rows'], predictions, strict=True):
        previous.analysis.fields(pred, 'case question raw tokens')
        ids = pred['tokens']
        require(pred['case'] == row['case'] and isinstance(pred['raw'], str)
                and pred['question'] == population()[row['case']]['question_identity']
                and isinstance(ids, list) and all(type(t) is int and t >= 0 for t in ids)
                and len(ids) == row['steps'] and digest(ids) == row['output']
                and previous.adapter.stop_reason(ids, None) == row['stop'], 'Prediction / timing mismatch')
    data = dict(reviewed=reviewed, gpu=gpu, arm=ROUNDS[number][GPUS.index(gpu)], round=number,
                index=index, window=digest(window), predictions=predictions)
    return dict(data=data, sha256=digest(data))


def collect(root, state, *, complete):
    """Follow only journaled windows, including the original launch after a resume."""
    identities = {}
    answers = {label: {} for label in ARMS}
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
                group = answers[ROUNDS[number][j]]
                for pred in preds:
                    require(pred['case'] not in group, 'Duplicate prediction')
                    group[pred['case']] = pred
    if complete:
        require(all(group.keys() == population().keys() for group in answers.values()),
                'Missing natural answers')
    return answers, identities
