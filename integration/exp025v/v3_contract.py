"""Offline contracts for the two manually released Qwen runs."""
from functools import cache
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GRACE = ROOT/'reproduction/GRACE'
LLMC = ROOT/'reproduction/LLMC'
# GRACE uses absolute 'experiments' imports. Never add both children to sys.path.
sys.path.insert(0, str(GRACE))
from evaluation.protocols import postquant_images as p, video_trial as t
from evaluation.protocols.postquant_images import require
from experiments.native_ptq import evidence, study
from experiments.video_inference_optimization.adaptive_audit import identity, positive, numeric
from reproduction.LLMC.experiments.exp025v import contracts as lc

BUNDLE = GRACE/'reports/native_ptq/exp025_a8_20261226T031916Z_20261226T035404_737917Z'
ORIGINAL = 'b6131db4cb303c4074f9178d7a0206d5d831b22cf5be6aabf92ee67468583fa0'
# GRACE 86aa7a2 changed only publication of native PTQ attempts since A8.
# The archived receipt still verifies against its original hashes in reference().
PUBLICATION_SOURCES = {
    'experiments/native_ptq/run.py': '5653db562057e261cf48ccf8f00a38e9d0a17e79048e46a9cb01777a66bc5d32',
    'experiments/native_ptq/evidence.py': '8db37008da4962063550c24b05026f20771369b5aba44cba43c8db4b3267d0ff',
}
SUITES = dict(tempcompass=600, videomme=100, videommmu_perception=50,
              videommmu_comprehension=50, videommmu_adaptation=50)
ARMS = {'abc': ['bf16','fast','rtn_triton','rtn_cutlass'],
        'de': ['bf16','fast','sq_triton','sq_cutlass','llmc_cutlass']}
ROWS = (512, *lc.TAILS, 1)
sha, digest = lc.sha, lc.digest


@cache
def reference():
    require(sha(BUNDLE/'manifest.json') == ORIGINAL, 'EXP-025 receipt changed')
    state, stages = evidence.payloads(BUNDLE, False)
    require(state['decision']['outcome'] == 'reject' and state['plan']['tails'] == list(lc.TAILS)
            and state['plan']['contract'] == 'exp025_rtn_w8a8_v1', 'Wrong reference')
    return state, stages


def sources():
    files = sorted(HERE.glob('v3*.py')) + [HERE/'operator_comparison.py']
    return dict(parent={f.name: sha(f) for f in files}, grace=digest(study.sources()),
                llmc=digest(lc.sources()))


def check_live_plan():
    """Check the same live protocol during offline planning and worker admission."""
    from experiments.native_ptq.run import reviewed_plan
    archived = reference()[0]['plan']
    expected = dict(archived, sources=archived['sources'] | PUBLICATION_SOURCES)
    require(reviewed_plan() == expected, 'Live EXP-025 protocol or source drift')


def v0_receipt(folder):
    from reproduction.LLMC.experiments.exp025v import batch
    group = lc.read(folder/'group.json')
    require(group['phase'] == 'v0' and batch.process(folder, group), 'Need complete V0')
    require(group['source'] == digest(lc.sources()) and group['compare_source'] == digest(
        dict(lc.sources(), joint=sha(batch.JOINT), triton=sha(batch.KERNEL))), 'V0 source drift')
    return sha(folder/'complete.json')


def validate_review(review):
    require(set(review) == {'abc','calibration','export_python','quality','pooled_pp','priority_pp'}
            and all(identity(review[k]) for k in ('abc','calibration','export_python'))
            and review['quality'] in ('off','pilot','development'), 'Invalid phase two review')
    budgets = review['priority_pp']
    if review['quality'] == 'off':
        require(review['pooled_pp'] is None and budgets == {}, 'Unexpected scoring policy')
    else:
        require(budgets and set(budgets) <= set(SUITES)
                and all(numeric([x]) and x <= 100 for x in [review['pooled_pp'], *budgets.values()]),
                'Specify reviewed pooled and priority loss limits')


def contract(phase, binary, v0, minutes, review=None, eligible=None):
    state, records = reference()
    original = records[0]['data']
    require(phase in ARMS and identity(binary) and identity(v0) and type(minutes) is int
            and minutes > 0, 'Invalid phase, binary, V0 receipt or ceiling')
    if phase == 'abc':
        require(minutes <= 90 and review is None and eligible is None, 'First run is timing only')
    else:
        validate_review(review)
        require(eligible in ([], ['rtn_triton'], ['rtn_cutlass']), 'Invalid A8 selection')
    return dict(contract='exp025v3_qwen_v1', phase=phase, binary=binary, v0=v0, minutes=minutes,
                sources=sources(), exp025=ORIGINAL, packed=original['packed_sha256'],
                tiles=original['screen']['choices'], review=review, qualified_rtn=eligible,
                arms=ARMS[phase], seed=42, threshold=1.02, minimum_gib_saved=1,
                pipeline=state['plan']['init']['video_pipeline'],
                scoring=review is not None and review['quality'] != 'off', answer_import=False, training=False)


def winner(decision, prefix):
    """Score an equivalent backend once. Use the better worst-order throughput."""
    candidates = [a for a in decision['qualified'] if a.startswith(prefix+'_')]
    if not candidates:
        return []
    return [max(candidates, key=lambda a: min(r[a]['vs_bf16'] for r in decision['rounds']))]


def metrics(windows):
    natural = [w for w in windows if w['fixed'] is None]
    rows = [r for w in natural for r in w['rows']]
    fixed = [r for w in windows if w['fixed'] for r in w['rows']]
    long = next(r for r in rows if r['case'] == study.LONG)
    seconds = sum(w['seconds'] for w in natural)
    return dict(seconds=seconds, requests_h=36000/seconds, allocated=long['peak']/t.GIB,
                reserved=long['reserved']/t.GIB, steps=[r['steps'] for r in rows],
                fixed_tokens_s=sum(r['steps']-1 for r in fixed)/sum(r['decode'] for r in fixed),
                prefill={k:sum(r['prefill'] for r in w['rows'])
                         for k,w in zip(study.base.BLOCKS, natural, strict=True)},
                mean_ttft=sum(r['ttft'] for r in rows)/len(rows),
                **{k:sum(r[k] for r in rows) for k in ('cpu','wait','vision','staging','decode')})


def summarize(rounds, arms):
    require(len(rounds) == 2, 'Missing reverse order')
    for table in rounds:
        require(set(table) == set(arms), 'Incomplete order')
        b, f = table['bf16'], table['fast']
        for arm in arms:
            row = table[arm]
            row.update(vs_bf16=b['seconds']/row['seconds'], vs_fast=f['seconds']/row['seconds'],
                       saved=b['allocated']-row['allocated'],
                       prefill_vs_bf16={k:b['prefill'][k]/v for k,v in row['prefill'].items()},
                       matched=row['steps'] == b['steps'] == f['steps'])
            if arm.endswith('_cutlass') and arm != 'llmc_cutlass':
                row['vs_triton'] = table[arm.replace('_cutlass','_triton')]['seconds']/row['seconds']
            row['passed'] = row['matched'] and min(row['vs_bf16'],row['vs_fast']) >= 1.02 and row['saved'] >= 1
    qualified = [a for a in arms[2:] if all(table[a]['passed'] for table in rounds)]
    uncertain = [a for a in arms[2:] if not all(table[a]['matched'] for table in rounds)]
    return dict(qualified=qualified, length_confounded=uncertain, rounds=rounds)


def runtime(records, phase, limit):
    state, stages = reference()
    plan = state['plan']
    arms = ARMS[phase]
    expected = {r['case']: r['identity'] for r in stages[3]['data']['inputs']}
    histories, rounds = {}, [{},{}]
    orders = [(i,arm) for i,order in enumerate((arms,arms[::-1])) for arm in order]
    for (i,arm), data in zip(orders, records, strict=True):
        require(set(data) == {'number','arm','inputs','load_seconds','windows'}
                and (data['number'],data['arm']) == (i+1,arm) and positive(data['load_seconds']),
                'Wrong order or arm')
        for case, row in zip((n for b in study.base.BLOCKS for n in plan['init']['queues'][b]),
                             data['inputs'], strict=True):
            require(row == dict(case=case, identity=expected[case], seconds=row['seconds'])
                    and positive(row['seconds']), 'EXP-025 input mismatch')
        ptq = arm not in ('bf16','fast')
        route = 'ptq' if ptq else arm
        history = histories.setdefault(arm.split('_')[0], {})
        for w,(names,fixed) in zip(data['windows'],study.base.schedule(plan),strict=True):
            require(w['arm'] == route and set(w) == {'arm','fixed','seconds','rows','dispatch'},
                    'Incorrect timing window')
            mode = 'packed' if ptq else arm
            study.base.check_window(dict(w,arm=mode), mode, names, fixed, limit, history)
            calls = study.expected_counts(names,[r['steps'] for r in w['rows']]) if ptq else {}
            require(w['dispatch'] == calls, 'Missing products or conversions')
        rounds[i][arm] = metrics(data['windows'])
    return summarize(rounds, arms)


def dispatch_counts(tokens, steps):
    chunks, tail = divmod(tokens, 512)
    # A one-position final prefill uses the same route as one-position decode.
    return {prefix+k: factor*v for prefix,factor in (('',196),('encode_',112))
            for k,v in dict(full=chunks, tail=int(tail>1), decode=steps-1+int(tail==1)).items()}

