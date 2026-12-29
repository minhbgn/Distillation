"""Q3 end-to-end video companion. Reuse only the exact packs of the completed Q3."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import time

from . import q3, q3_analysis as decoder, v3, video_size_analysis as analysis
from .v3_contract import GRACE, HERE, LLMC, ROOT, check_live_plan, digest, lc, p, require, sha, t
from .video_size_worker import worker

Q3 = HERE/'reports/q3_20261229T094733_493221Z'
COMPLETE = '03ac5ad69580cf695398e65dbddd37318560250e59c45cdc52af2b547c08ae37'


def reference():
    require(sha(Q3/'complete.json') == COMPLETE, 'Wrong Q3 bundle')
    q3.verify(Q3)  # Also verifies both V3 manifests, stages and source bindings.
    previous = lc.read(Q3/'result.json')
    records = []
    for folder, candidates in [(q3.prior.ABC, [('V3 A–C RTN W8A8', 'rtn_cutlass')]),
                               (q3.DE, [('Q2 optimized QAT W8A16', 'fast'),
                                        ('Q2 LightCompress W8A8', 'llmc_cutlass')])]:
        rounds = {}
        for name in lc.read(folder/'manifest.json')['files']:
            stage = lc.read(folder/name)
            if stage['stage'] == 'round':
                r = stage['data']
                rounds[r['number'],r['arm']] = [w for w in r['windows']
                                                if w['rows'][0]['case'] in analysis.CASES]
        records.extend((label, rounds, arm) for label, arm in candidates)
    return previous, analysis.historical(previous['data'], records)


def contract(minutes, previous):
    require(type(minutes) is int and 0 < minutes <= 60, 'Expected a reviewed ceiling of 1–60 minutes')
    old = previous['spec']
    inputs = lc.read(q3.DE/'stage-008.json')['data']['inputs']
    witnesses = {r['case']: r['identity'] for r in inputs if r['case'] in analysis.CASES}
    require(list(witnesses) == analysis.CASES, 'Q2 workload drift')
    return dict(contract='exp025v4_video_v1', q3_complete=COMPLETE, q2_manifest=q3.DE_MANIFEST,
                sources={f.name: sha(f) for f in HERE.glob('video_size*.py')},
                models=old['models'], recipe=old['recipe'], pins=old['pins'], device=old['device'],
                packs={k: v['pack'] for k, v in previous['data']['exports'].items()},
                launches={r['size']: r['launches'] for r in previous['data']['rows'] if r['arm'] == 'w8a8'},
                inputs=witnesses, pipeline=old['pipeline'],
                identities=lc.read(q3.DE/'manifest.json')['device']['identities'],
                schedule=list(map(list, decoder.SCHEDULE)), windows=list(map(list, analysis.WINDOWS)),
                seed=42, batch=1, retention=1., eos=151645, cap=256, chunk=512,
                warmup=['tempcompass-0', 2], minutes=minutes, scoring=False, training=False)


def proposal(args):
    check_live_plan()
    previous, _ = reference()
    spec = contract(args.minutes, previous)
    require(sha(args.binary) == spec['device']['operators']['binary'], 'Extension drift')
    q3.check_models(args.models, spec['models'])
    for size, (depth, _) in decoder.MODELS.items():
        hashes = [sha(args.packs/size/f'output-{i}.safetensors') for i in range(depth)]
        require(digest(hashes) == spec['packs'][size], f'Wrong retained {size} Q3 pack')
    return spec


def summary(state):
    previous, history = reference()
    spec = contract(state['spec']['minutes'], previous)
    dev, status, commits = state['device'], state['exit'], state['commits']
    require(set(state) == {'spec','reviewed','commits','device','exit','rows'}
            and spec == state['spec'] and state['reviewed'] == digest(spec)
            and set(commits) == {'Distillation','GRACE','LLMC'}
            and all(re.fullmatch('[0-9a-f]{40}', v) for v in commits.values())
            and all(commits[k] == pin for k,pin in spec['pins'].items()), 'Plan or checkout drift')
    require(set(status) == {'status', 'compute_samples', 'host_peak', 'device_peak_sampled', 'elapsed'}
            and lc.identity(dev['gpu_uuid_hash']) and dev == dict(spec['device'], gpu_uuid_hash=dev['gpu_uuid_hash'])
            and status['status'] == 0 and status['compute_samples'] > 0
            and 0 < status['host_peak'] <= 48*t.GIB and 0 < status['device_peak_sampled'] < dev['limit']
            and 0 < sum(r['load_s'] + sum(w['seconds'] for w in r['windows']) for r in state['rows'])
            <= status['elapsed'] <= 60*spec['minutes'], 'Device or supervision drift')
    return (analysis.render(state['rows'], spec) + '\n' + history +
            f"\nSupervised worker time was {status['elapsed']/3600:.4f} GPU-hours. Plan `{state['reviewed']}`.\n")


def verify(folder):
    names = {'result.json', 'summary.md'}
    require(not folder.is_symlink() and {f.name for f in folder.iterdir()} == names | {'complete.json'}
            and all(f.is_file() and not f.is_symlink() and f.stat().st_size <= 256*1024 for f in folder.iterdir())
            and lc.read(folder/'complete.json') == {k: sha(folder/k) for k in names}, 'Bundle integrity failure')
    expected = summary(lc.read(folder/'result.json'))
    require((folder/'summary.md').read_text() == expected, 'Summary drift')
    return expected


def run(args, spec):
    require(args.gpu >= 0 and args.digest == digest(spec) and args.allow_video
            and os.getenv('TRITON_INTERPRET', '0') == os.getenv('CUDA_LAUNCH_BLOCKING', '0') == '0',
            'Check GPU, digest, video approval and environment')
    commits = {}
    for name, path in [('Distillation', ROOT), ('GRACE', GRACE), ('LLMC', LLMC)]:
        checkout = p.audit.checkout_identity(path)
        require(checkout['dirty'] is False and checkout['head'], 'Use reviewed clean checkouts')
        commits[name] = checkout['head']
    require(all(commits[k] == v for k,v in spec['pins'].items()), 'Child checkout drift')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    root = HERE/'outputs'/f'video_size_{stamp}'
    root.mkdir(parents=True, mode=0o700)
    print('Private attempt', root, flush=True)
    lc.write(root/'plan.json', spec)
    status = dict(host_peak=0, device_peak_sampled=0, compute_samples=0, status=None)
    start = time.monotonic()
    # As in Q3, replace only the V3 supervisor's fixed spawn target.
    original = v3.worker
    try:
        v3.worker = worker
        v3.supervise(root, args, spec, start+60*args.minutes, status)
    finally:
        v3.worker = original
        status['elapsed'] = time.monotonic()-start
        lc.write(root/'exit.json', status)
    require(proposal(args) == spec, 'Assets or source changed during video run')
    state = dict(spec=spec, reviewed=args.digest, commits=commits, exit=status,
                 device=lc.read(root/'device.json'), rows=lc.read(root/'rows.json'))
    report = summary(state)
    stage = root/'bundle'
    stage.mkdir()
    lc.write(stage/'result.json', state)
    with (stage/'summary.md').open('x') as stream:
        stream.write(report)
    lc.write(stage/'complete.json', {k:sha(stage/k) for k in ('result.json','summary.md')})
    verify(stage)
    dest = HERE/'reports'/root.name
    require(not dest.exists() and not dest.is_symlink(), 'Report already exists')
    stage.rename(dest)
    print('Verified bundle', dest)
    print(report)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest='action', required=True)
    commands.add_parser('history')
    commands.add_parser('verify').add_argument('folder', type=Path)
    for name in ('plan', 'run'):
        cmd = commands.add_parser(name)
        cmd.add_argument('--models', type=Path, default=GRACE/'models')
        cmd.add_argument('--packs', type=Path, required=True, help='Private Q3 directory containing 2B/ and 8B/')
        cmd.add_argument('--binary', type=Path, required=True)
        cmd.add_argument('--minutes', type=int, required=True)
        if name == 'run':
            cmd.add_argument('--gpu', type=int, required=True)
            cmd.add_argument('--digest', required=True)
            cmd.add_argument('--allow-video', action='store_true')
    args = cli.parse_args()
    if args.action == 'history':
        print(reference()[1])
    elif args.action == 'verify':
        print(verify(args.folder))
    else:
        spec = proposal(args)
        print(json.dumps(spec, indent=2))
        print('Plan digest', digest(spec), flush=True)
        if args.action == 'run':
            run(args, spec)


if __name__ == '__main__':
    main()
