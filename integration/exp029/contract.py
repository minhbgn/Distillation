"""CPU-only EXP-029 plan and historical evidence bindings."""
from pathlib import Path
from functools import cache

from integration.exp025v import q3
from integration.exp025v.v3_contract import (GRACE, ROOT, check_live_plan, digest, lc, p,
                                            reference, require, sha, study)
from evaluation.protocols import postquant_videos as videos
from experiments.video_inference_optimization import adaptive
from evaluation.protocols import video_pipeline
from experiments.native_ptq import calibration

HERE = Path(__file__).resolve().parent
W8 = GRACE/'reports/packed_w8_speed/native_w8_20261224T084906Z_20261224T093106_139567Z'
MANIFEST = 'd8f6bf69215fb2a0783d5d55113cc8831feccf4947b3f7abd80d5b9a40255d6c'
PACK = 'ab66d23cdffaf532bea156d3be9606f486eb1c541ad7cc5d07bbc3a792958da6'
GPUS = ('2', '4')
ROUNDS = ('AA', 'BC', 'CB', 'AA')
SECONDS = 12*3600
RATIO = .05
METHOD = 'sparsevlm'
LAYERS = [1, 5, 14]
PROBES = ['tempcompass-0', 'videomme-14']
WINDOWS = [[[f'tempcompass-{i}' for i in (0, 1, 4, 10, 13, 15)], None],
           [[f'videomme-{i}' for i in (14, 23, 39)], None],
           [['videommmu_comprehension-172'], None], *[[[name], 32] for name in PROBES]]
CASES = [name for names, fixed in WINDOWS if not fixed for name in names]


def assets(binary, packs, spec):
    require(sha(binary) == spec['device']['operators']['binary'], 'Q2 CUDA extension mismatch')
    files = [packs/f'output-{i}.safetensors' for i in range(28)]
    require(all(f.is_file() for f in files), 'Missing retained Q2-D llmc blocks')
    require(digest([sha(f) for f in files]) == PACK, 'Q2-D pack mismatch')


def sources():
    files = [*HERE.glob('*.py'), HERE.parent/'exp025v/q3.py', HERE.parent/'exp025v/q3_calibration.py']
    return {str(f.relative_to(ROOT)): sha(f) for f in files}


def plan():
    q2 = q3.reviewed_q2(q3.DE)
    d = lc.read(q3.DE/'manifest.json')
    fit = lc.read(q3.DE/'stage-001.json')['data']
    calibration.validate(fit['receipt'], d['device']['identities']['bf16'])
    require(fit['llmc']['pack'] == PACK and fit['products'] == 196 and fit['folds'] == 56,
            'Unexpected Q2 calibration')
    base = reference()[0]['plan']
    require(sha(W8/'manifest.json') == MANIFEST, 'EXP-023 manifest drift')
    files = lc.read(W8/'manifest.json')['files']
    winners = {}
    for i in range(4, 8):
        path = W8/f'stage-{i:02}.json'
        require(sha(path) == files[path.name]['sha256'], 'Tuning stage drift')
        trial = lc.read(path)['data']
        winners[trial['shape']] = study.base.winner(trial)
    require(winners == base['winners'], 'EXP-023 and EXP-025 dispatch disagree')
    inputs = {r['case']: r['identity'] for r in lc.read(q3.DE/'stage-008.json')['data']['inputs']}
    require(list(inputs) == CASES and list(map(list, study.base.schedule(base))) == WINDOWS,
            'Q2 workload drift')
    check_live_plan()
    pipeline = video_pipeline.resolve().receipt()
    require(pipeline == d['spec']['pipeline'] and pipeline['preset'] == 'B+C2+D', 'Pipeline drift')
    selector = p.read(p.EXP/'feature_reduction.json')[METHOD]
    require(selector == dict(score_layers=LAYERS, recycle_fraction=.3, cluster_fraction=.1,
                             rank_rtol=1e-5, rank_atol=1e-8), 'Selector drift')
    return dict(contract='exp029_matched_r5_v1', clean_checkouts=True, sources=sources(), q2=q2, exp023=MANIFEST,
                design=sha(ROOT/'plans/exp029_matched_r5.md'), winners=winners,
                pins={k: d['checkouts'][k]['source_commit'] for k in ('GRACE', 'LLMC')},
                device={k: v for k, v in d['device'].items() if k != 'gpu_uuid_hash'},
                calibration=fit['receipt'], pack=PACK, inputs=inputs, pipeline=pipeline,
                selector=dict(selector, method=METHOD, retention=RATIO), population=digest(population()),
                windows=[schedule(order) for order in range(2)],
                rounds=list(ROUNDS), gpus=list(GPUS), seconds_per_gpu=SECONDS,
                batch=1, seed=42, fps=2, visual_cap=576, chunk=512, eos=151645, cap=256,
                warmup=[PROBES[0], 2], margin=1.02, training=False, scoring=False)


SUITES = dict(tempcompass=600, videomme=100, videommmu_perception=50,
              videommmu_comprehension=50, videommmu_adaptation=50)
SPECIAL = 'videommmu_comprehension-172'


@cache
def population():
    """The EXP-019 nested screen, including the Q2 prompts, in original source order."""
    sample = videos.screen(p.read(p.STATIC/'protocol.json'))
    result = {}
    for suite, count in SUITES.items():
        chosen = list(videos.job_controls(dict(suite=suite, video_manifest=sample['videos'][suite])))
        require(len(chosen) == count, 'Wrong suite count')
        for row in chosen:
            name = adaptive.key(suite, row['source_index'])
            require(name not in result, 'Duplicate question')
            result[name] = dict(row, suite=suite, prompt_sha256=sample['video_prompt_hashes'][suite][row['index']])
    require(len(result) == 850 and sum(r['original_input_visual_tokens'] for r in result.values()) == 26388977
            and all(result[n] == adaptive.controls()[n] for n in CASES), 'EXP-019 or Q2 sample changed')
    return result


def chunks(names):
    """Keep host processor outputs for post-clock hashing within a bounded memory footprint."""
    group, total = [], 0
    for name in names:
        n = population()[name]['original_input_visual_tokens']
        if group and (name == SPECIAL or len(group) == 64 or total+n > 360000):
            yield group
            group, total = [], 0
        if name == SPECIAL:
            yield [name]
        else:
            group.append(name)
            total += n
    if group:
        yield group


@cache
def schedule(order):
    """Split adjacent length pairs, greedily balancing visual totals within each suite."""
    require(order in (0, 1), 'Unknown order')
    windows = []
    for suite, count in SUITES.items():
        cases = [k for k, v in population().items() if v['suite'] == suite]
        sizes = {k: population()[k]['original_input_visual_tokens'] for k in cases}
        ranked = sorted(cases, key=lambda k: (-sizes[k], k))
        forward, balance = set(), 0
        for i in range(0, count, 2):
            a, b = ranked[i:i+2]
            if balance > 0:
                a, b = b, a
            forward.add(a)
            balance += sizes[a]-sizes[b]
        names = [n for n in cases if (n in forward) == (order == 0)]
        require(len(names)*2 == count, 'Unbalanced split')
        windows.extend([group, None] for group in chunks(names))
    return windows + [[[n], 32] for n in PROBES]
