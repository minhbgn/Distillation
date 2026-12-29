"""EXP-025V4. Inspect raw checkpoints, review a matched plan, run manually, or replay on CPU."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import time

from . import nextqa, projection_analysis as prior, q3_analysis as a, v3, v3_evidence
from .q3_worker import worker
from .v3_contract import GRACE, HERE, LLMC, ROOT, check_live_plan, digest, lc, p, require, sha, t

REV2 = '89644892e4d85e24eaac8bacfd4f463576704203'
# File SHA-256 from the Qwen pointer at REV2, distinct from the Xet object ID.
WEIGHT2 = '7de1838c87a5349b016c26a1c3f7d2bc400a3d485f95ef39a7059ffd734977a0'
DE = HERE/'reports/v3_de_20261228T145943_138930Z'
DE_MANIFEST = 'b797d4fb6a29aa6b1b885766211f0c1c4a000b254d7448ff3e6c92c9d6eb26bc'
TEACHER = GRACE/'experiments/released_bf16_init_32k_b128_p589824_t4096_seed42/provenance/vanilla_8b_teacher.json'


def inventory(weight2=WEIGHT2):
    require(weight2 == WEIGHT2, 'Wrong 2B weight SHA-256 for the reviewed Qwen revision')
    teacher = lc.read(TEACHER)
    result = {}
    for size, (depth, width) in a.MODELS.items():
        name = f'Qwen3-VL-{size}-Instruct'
        folder = GRACE/'models'/name
        files = {n: sha(folder/n) for n in ('config.json', 'chat_template.json', 'generation_config.json',
            'preprocessor_config.json', 'video_preprocessor_config.json', 'tokenizer.json', 'tokenizer_config.json',
            'merges.txt', 'vocab.json')}
        if size == '8B':
            require(teacher['repository'] == 'Qwen/'+name and teacher['revision'] ==
                    '0c351dd01ed87e9c1b53cbc748cba10e6187ff3b', 'Wrong teacher revision')
            for k, v in teacher['files_sha256'].items():
                if k != 'README.md':
                    require(files.get(k, v) == v, 'Teacher metadata drift')
                    files[k] = v
            revision = teacher['revision']
        else:
            files['model.safetensors'] = weight2
            revision = REV2
        result[size] = dict(name=name, revision=revision, files=files, blocks=depth, width=width)
    return result


def check_models(folder, models):
    for info in models.values():
        path = folder/info['name']
        files = info['files']
        relevant = {f.name for f in path.iterdir() if f.suffix in
                    ('.json', '.safetensors', '.bin', '.pt', '.jinja', '.txt', '.py', '.model')}
        require(relevant == set(files), f"Missing or extra loading assets for {info['name']}")
        for name, expected in files.items():
            require(sha(path/name) == expected, f"Wrong {info['name']} {name}")


def reviewed_q2(folder):
    """Reconstruct the reviewed D receipt from public payloads, including during CPU replay."""
    require(sha(folder/'manifest.json') == DE_MANIFEST, 'Wrong Q2 manifest')
    state = v3_evidence.verify(folder)
    spec = state['spec']
    require(spec['phase'] == 'de' and state['failure'] is None
            and len(state['decision']['rounds']) == 2 and spec['review']['abc'] == prior.MANIFEST
            and state['exit']['budget_source'] == sha(HERE/'q2_runtime.py'),
            'Need the reviewed V3-D run and supervisor')
    info = lc.read(folder/'stage-001.json')['data']
    return dict(manifest=DE_MANIFEST, calibration=spec['review']['calibration'],
                export_python=spec['review']['export_python'], packages=info['llmc']['environment'],
                exclusions=info['receipt']['excluded'])


def contract(minutes, de=DE, weight2=WEIGHT2):
    state = prior.prior()
    require(type(minutes) is int and minutes > 0, 'Invalid wall ceiling')
    q2 = reviewed_q2(de)
    files = [*HERE.glob('q3*.py'), HERE/'projection_worker.py', HERE/'projection_analysis.py']
    return dict(contract='exp025v4_llmc_size_v1', models=inventory(weight2), q2=q2,
                sources=dict(v3=state['spec']['sources'], preparation=nextqa.scripts(),
                             comparison={f.name: sha(f) for f in files}),
                pins={k: state['checkouts'][k]['source_commit'] for k in ('GRACE', 'LLMC')},
                device={k: v for k, v in state['device'].items() if k not in ('gpu_uuid_hash', 'identities')},
                pipeline=state['spec']['pipeline'], seed=42, batch=1, chunk=512, lengths=list(a.LENGTHS),
                input_hashes=[digest(a.tokens(n)) for n in a.LENGTHS], decode=a.STEPS, primary='prefill_512',
                schedule=list(map(list, a.SCHEDULE)), warmups=a.WARMUPS, per_order=a.SAMPLES, calls=a.CALLS,
                minutes=minutes, timing_seconds=a.CAP, scoring=False, training=False,
                recipe='LightCompress SmoothQuant alpha 0.5, 64+64, W8 per channel, native A8 shared per row, '
                       'CUTLASS, HF SDPA, BF16 KV and head')


def proposal(args):
    check_live_plan()
    spec = contract(args.minutes, args.de, args.weight2)
    require(sha(args.binary) == spec['device']['operators']['binary'], 'V3 binary drift')
    require(sha(args.export_python) == spec['q2']['export_python']
            and sha(args.sample/'calibration.json') == spec['q2']['calibration'],
            'Use the original Q2 export interpreter and calibration sample')
    nextqa.read_sample(args.sample)
    check_models(args.models, spec['models'])
    return spec


def validate(state, spec):
    dev, status = state['device'], state['exit']
    require(state['spec'] == spec and state['reviewed'] == digest(spec)
            and lc.identity(dev['gpu_uuid_hash']) and dev == dict(spec['device'], gpu_uuid_hash=dev['gpu_uuid_hash'])
            and status['status'] == 0 and status['compute_samples'] > 0
            and 0 < status['host_peak'] <= 48*t.GIB and 0 < status['device_peak_sampled'] < .9*dev['total']
            and 0 < state['data']['timing_s'] <= status['elapsed'] <= 60*spec['minutes'],
            'Wrong plan, device or supervision')
    require(set(state['commits']) == {'Distillation', 'GRACE', 'LLMC'}
            and all(state['commits'][name] == pin for name, pin in spec['pins'].items())
            and all(re.fullmatch('[0-9a-f]{40}', v) for v in state['commits'].values()), 'Checkout drift')
    return a.render(state['data'], dev['limit']) + (
        f"- Supervised worker time was {status['elapsed']/3600:.4f} GPU-hours. "
        f"Plan `{state['reviewed']}`.\n")


def verify(folder):
    names = {'result.json', 'summary.md'}
    require(not folder.is_symlink() and {f.name for f in folder.iterdir()} == names | {'complete.json'}
            and all(f.is_file() and not f.is_symlink() and f.stat().st_size <= 256*1024 for f in folder.iterdir())
            and lc.read(folder/'complete.json') == {k: sha(folder/k) for k in names}, 'Bundle integrity failure')
    state = lc.read(folder/'result.json')
    expected = contract(state['spec']['minutes'])
    summary = validate(state, expected)
    require((folder/'summary.md').read_text() == summary, 'Summary drift')
    return summary


def run(args, spec):
    require(args.gpu >= 0 and args.digest == digest(spec) and args.allow_calibration
            and os.getenv('TRITON_INTERPRET', '0') == os.getenv('CUDA_LAUNCH_BLOCKING', '0') == '0',
            'Check GPU, plan digest, calibration permission and environment')
    commits = {}
    for name, path in [('Distillation', ROOT), ('GRACE', GRACE), ('LLMC', LLMC)]:
        checkout = p.audit.checkout_identity(path)
        require(checkout['dirty'] is False and checkout['head'], 'Use reviewed clean checkouts')
        commits[name] = checkout['head']
    require(all(commits[k] == v for k, v in spec['pins'].items()), 'Child checkout drift')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    root = HERE/'outputs'/f'q3_{stamp}'
    root.mkdir(parents=True, mode=0o700)
    print('Private attempt', root, flush=True)
    lc.write(root/'plan.json', spec)
    status = dict(host_peak=0, device_peak_sampled=0, compute_samples=0, status=None)
    start = time.monotonic()
    # V3 fixes its spawn target. As in Q1, replace only that target in this foreground process.
    original = v3.worker
    try:
        v3.worker = worker
        v3.supervise(root, args, spec, start+60*args.minutes, status)
    finally:
        v3.worker = original
        status['elapsed'] = time.monotonic()-start
        lc.write(root/'exit.json', status)
    state = dict(spec=spec, reviewed=args.digest, commits=commits, exit=status,
                 device=lc.read(root/'device.json'), data=lc.read(root/'data.json'))
    summary = validate(state, proposal(args))
    stage = root/'bundle'
    stage.mkdir()
    lc.write(stage/'result.json', state)
    with (stage/'summary.md').open('x') as stream:
        stream.write(summary)
    lc.write(stage/'complete.json', {k: sha(stage/k) for k in ('result.json', 'summary.md')})
    verify(stage)
    dest = HERE/'reports'/root.name
    require(not dest.exists() and not dest.is_symlink(), 'Report already exists')
    stage.rename(dest)
    print('Verified bundle', dest)
    print(summary)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest='action', required=True)
    commands.add_parser('verify').add_argument('folder', type=Path)
    for name in ('inspect', 'plan', 'run'):
        cmd = commands.add_parser(name)
        cmd.add_argument('--weight2', default=WEIGHT2, help='Must match the pinned SHA-256 at '+REV2)
        cmd.add_argument('--models', type=Path, default=GRACE/'models')
        if name != 'inspect':
            cmd.add_argument('--de', type=Path, default=DE, help='Exact reviewed Q2 bundle')
            for arg in ('sample', 'binary', 'export-python'):
                cmd.add_argument('--'+arg, required=True, type=Path)
            cmd.add_argument('--minutes', type=int, required=True)
        if name == 'run':
            cmd.add_argument('--gpu', type=int, required=True)
            cmd.add_argument('--digest', required=True)
            cmd.add_argument('--allow-calibration', action='store_true')
    args = cli.parse_args()
    if args.action == 'verify':
        print(verify(args.folder))
    elif args.action == 'inspect':
        models = inventory(args.weight2)
        check_models(args.models, models)
        print(json.dumps(models, indent=2))
    else:
        spec = proposal(args)
        print(json.dumps(spec, indent=2))
        print('Plan digest', digest(spec), flush=True)
        if args.action == 'run':
            run(args, spec)


if __name__ == '__main__':
    main()
