"""EXP-029D. One configurable SparseVLM pass per deployment on the frozen EXP-029C schedule."""
from functools import cache
import math
from pathlib import Path

from integration.exp029.contract import ROOT, METHOD, require, sha, digest, lc
from integration.exp029b import protocol as bc
from integration.exp029b.protocol import ARMS, ROUNDS

HERE = Path(__file__).resolve().parent
REFERENCE = bc.HERE/'reports/exp029bc_full_r10_850_01/result.json'
REFERENCE_SHA = 'b4a56ab87b2c88ff39cf70a8309e10952eb4557c785842a9967d9b5726b5a8ef'
HOURS = 10
CHECKS = ('tempcompass-0', 'videommmu_comprehension-224')


def sources():
    return bc.sources() | {str(f.relative_to(ROOT)): sha(f) for f in HERE.glob('*.py')}


def retention(value):
    require(type(value) is float and math.isfinite(value) and 0 < value < 1,
            'Specify per-stage retention strictly between zero and one')
    return value


@cache
def reference():
    require(sha(REFERENCE) == REFERENCE_SHA, 'EXP-029B+C results changed')
    return lc.read(REFERENCE)


def plan(ratio):
    retention(ratio)
    base = bc.plan(24, True)
    prior = reference()['timing']
    require(base == prior['spec'] and digest(base) == prior['reviewed'], 'EXP-029B+C plan drift')
    require([''.join(bc.R10[a] for a in pair) for pair in base['rounds'][3:]] == list(ROUNDS),
            'EXP-029C schedule changed')
    selector = dict(base['methods']['r10'], retention=ratio)
    require(selector['method'] == METHOD, 'Wrong selector')
    for key in ('methods', 'with_r10', 'r10_backends'):
        del base[key]
    return dict(base, contract='exp029d_sparsevlm_v1', selector=selector, sources=sources(),
                model_clock='exp029d.runtime.generate/model_seconds',
                rounds=list(ROUNDS), score_sets=list(ARMS), seconds_per_gpu=HOURS*3600,
                budget_seconds=HOURS*3600, reference=REFERENCE_SHA, devices=prior['devices'],
                reference_plan=prior['reviewed'], checks=list(CHECKS))


@cache
def controls():
    """Bind every natural input to B+C and both previous retention controls."""
    result = {}
    for label, data in [('prior', bc.history()), ('bc', reference())]:
        for attempt in data['timing']['attempts']:
            for pair in attempt['pairs']:
                for j, win in enumerate(pair):
                    if win['fixed'] is not None:
                        continue
                    arm = attempt['headers'][j]['arm']
                    if label == 'prior' and arm == 'A':
                        # Use the A_B control. Both controls agreed on all 850 predictions.
                        if (attempt['round'], j) not in bc.previous.PAIRS['A_B']:
                            continue
                    group = result.setdefault((label, arm), {})
                    for row in win['rows']:
                        require(row['case'] not in group, 'Duplicate reference')
                        group[row['case']] = row
    require(len(result) == 9 and all(len(v) == 850 for v in result.values()), 'Reference coverage drift')
    return result


def corresponding(arm, ratio):
    if ratio == bc.previous.c.RATIO:
        return controls()['prior', arm]
    if ratio == bc.RATIO:
        return controls()['bc', next(a for a, backend in bc.R10.items() if backend == arm)]
    return None
