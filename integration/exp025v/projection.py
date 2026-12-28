"""EXP-025V question 1. CPU replay or one separately reviewed, supervised A100 diagnostic."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

from . import projection_analysis as analysis, v3
from .projection_worker import worker
from .v3_contract import (GRACE, HERE, LLMC, ROOT, check_live_plan, digest, identity, lc,
                          p, require, sha, study, t)

FAILED_PLAN = 'f616310233d7504fe8607acf7b24427369307e031cedaf0905c173838a297b5b'


def recover(root):
    """Read-only analysis of the original trace-parser failure. Never publish a success."""
    spec = lc.read(root/'plan.json')
    require(digest(spec) == FAILED_PLAN, 'Expected the original Q1 plan from ff80d1b')
    status = lc.read(root/'exit.json')
    device = lc.read(root/'device.json')
    require(status['status'] == 1 and status['compute_samples'] > 0
            and 0 < status['elapsed'] <= 60*spec['minutes']
            and 0 < status['host_peak'] <= 48*t.GIB
            and 0 < status['device_peak_sampled'] < .9*spec['device']['total']
            and identity(device['gpu_uuid_hash'])
            and device == dict(spec['device'], gpu_uuid_hash=device['gpu_uuid_hash'])
            and not (root/'data.json').exists(), 'Unexpected Q1 attempt or supervision record')
    timings = root/'timings.json'
    trace = root/'private-trace.json'
    lines = analysis.timing_lines(lc.read(timings))
    print('PARTIAL Q1 · failed worker, exit 1 · no completion or final memory receipt')
    print(f"Supervised {status['elapsed']:.2f} s · original plan {FAILED_PLAN}")
    print('Timing SHA-256', sha(timings))
    # Keep the measured distributions accessible even if the trace is incomplete.
    print('\n'.join(lines), flush=True)
    events = json.loads(trace.read_text())['traceEvents']
    rows = analysis.trace_rows(events)
    print('Trace SHA-256', sha(trace))
    print('\n'.join(analysis.trace_table(rows)))
    print('Partial analysis only. Source checks after timing and final GPU identity were not recorded.')


def plan():
    state = analysis.prior()
    spec = state['spec']
    launches = lc.read(analysis.ABC/'stage-001.json')['data']['launches']
    inputs = lc.read(analysis.ABC/'stage-006.json')['data']['inputs']
    probe, = [row for row in inputs if row['case'] == study.base.PROBES[0]]
    return dict(contract='exp025v_projection_v1', abc=analysis.MANIFEST, minutes=10,
                pins={k: state['checkouts'][k]['source_commit'] for k in ('GRACE', 'LLMC')},
                sources=spec['sources'], binary=spec['binary'], packed=spec['packed'],
                diagnostic={f.name: sha(f) for f in HERE.glob('projection*.py')},
                device={k: v for k, v in state['device'].items() if k != 'gpu_uuid_hash'},
                symbols=[launches[f'512-{k}x{n}-0'] for k, n in analysis.SHAPES],
                pipeline=spec['pipeline'], seed=42, probe=dict(case=probe['case'], identity=probe['identity']),
                rows=512, cases=analysis.CASES, orders=analysis.ORDERS, warmups=5, samples=7, calls=20,
                calibration=False, scoring=False, training=False)


def validate(state, spec):
    require(state['spec'] == spec and state['reviewed'] == digest(spec), 'Plan drift')
    device, status, data = state['device'], state['exit'], state['data']
    require(identity(device['gpu_uuid_hash']) and device == dict(spec['device'], gpu_uuid_hash=device['gpu_uuid_hash'])
            and status['status'] == 0 and status['compute_samples'] > 0
            and 0 < status['host_peak'] <= 48*t.GIB and 0 < status['device_peak_sampled'] < .9*device['total']
            and 0 < status['elapsed'] <= 60*spec['minutes'], 'Unverified device or supervision')
    require(set(state['commits']) == {'Distillation', 'GRACE', 'LLMC'}
            and all(state['commits'][name] == pin for name, pin in spec['pins'].items())
            and all(len(v) == 40 and all(c in '0123456789abcdef' for c in v) for v in state['commits'].values()),
            'Missing clean checkout identities')
    require(data['pack'] == spec['packed'] and data['witness'] == spec['probe']['identity']
            and data['launches'] == spec['symbols'] and data['exact'] is True and identity(data['trace_sha256'])
            and 0 < data['allocated'] <= data['reserved'] <= device['limit'], 'Invalid projection evidence')
    return analysis.report(data) + (f"\nSupervised {status['elapsed']:.2f} s on one A100. "
                                    f"Peak allocated / reserved since probe reset "
                                    f"{data['allocated']/t.GIB:.3f} / {data['reserved']/t.GIB:.3f} GiB.\n")


def verify(folder, spec):
    names = {'result.json', 'summary.md', 'complete.json'}
    files = list(folder.iterdir())
    require(not folder.is_symlink() and {f.name for f in files} == names
            and all(f.is_file() and not f.is_symlink() and f.stat().st_size <= 256*1024 for f in files),
            'Unexpected bundle')
    require(lc.read(folder/'complete.json') == {k: sha(folder/k) for k in names - {'complete.json'}},
            'Payload drift')
    summary = validate(lc.read(folder/'result.json'), spec)
    require((folder/'summary.md').read_text() == summary, 'Summary drift')
    return summary


def run(args, spec):
    require(args.gpu >= 0 and args.digest == digest(spec) and os.getenv('TRITON_INTERPRET', '0') == '0'
            and os.getenv('CUDA_LAUNCH_BLOCKING', '0') == '0', 'Check GPU, digest and execution environment')
    commits = {}
    for name, path in [('Distillation', ROOT), ('GRACE', GRACE), ('LLMC', LLMC)]:
        checkout = p.audit.checkout_identity(path)
        require(checkout['dirty'] is False and checkout['head'], 'Use reviewed clean checkouts')
        commits[name] = checkout['head']
    require(all(commits[name] == pin for name, pin in spec['pins'].items()), 'V3 child checkout drift')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    root = HERE/'outputs'/f'projection_{stamp}'
    root.mkdir(parents=True, mode=0o700)
    print('Private attempt', root, flush=True)
    lc.write(root/'plan.json', spec)
    status = dict(host_peak=0, device_peak_sampled=0, compute_samples=0, status=None)
    start = time.monotonic()
    # Frozen V3 has a fixed spawn target. Bind only that target in this single-threaded
    # CLI while retaining its locks, resource monitor, timeout and cancellation.
    original = v3.worker
    try:
        v3.worker = worker
        v3.supervise(root, args, spec, start + 60*spec['minutes'], status)
    finally:
        v3.worker = original
        status['elapsed'] = time.monotonic() - start
        lc.write(root/'exit.json', status)
    state = dict(spec=spec, reviewed=args.digest, commits=commits, exit=status,
                 device=lc.read(root/'device.json'), data=lc.read(root/'data.json'))
    stage = root/'bundle'
    stage.mkdir()
    summary = validate(state, plan())
    lc.write(stage/'result.json', state)
    with (stage/'summary.md').open('x') as stream:
        stream.write(summary)
    lc.write(stage/'complete.json', {k: sha(stage/k) for k in ('result.json', 'summary.md')})
    verify(stage, spec)
    dest = HERE/'reports'/root.name
    require(not dest.exists() and not dest.is_symlink(), 'Report already exists')
    stage.rename(dest)
    print('Verified bundle', dest)
    print(summary)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest='action', required=True)
    commands.add_parser('historical')
    commands.add_parser('recover', help='Print partial timings and trace from the failed ff80d1b attempt').add_argument(
        'folder', type=Path)
    commands.add_parser('verify').add_argument('folder', type=Path)
    for action in ('plan', 'run'):
        cmd = commands.add_parser(action)
        cmd.add_argument('--binary', type=Path, required=True)
        if action == 'run':
            cmd.add_argument('--gpu', type=int, required=True)
            cmd.add_argument('--digest', required=True)
    args = cli.parse_args()
    if args.action == 'historical':
        print(analysis.historical())
        return
    if args.action == 'recover':
        recover(args.folder)
        return
    spec = plan()
    if args.action == 'verify':
        print(verify(args.folder, spec))
        return
    check_live_plan()
    require(sha(args.binary) == spec['binary'], 'Use the reviewed V3 extension')
    print(json.dumps(spec, indent=2))
    print('Plan digest', digest(spec), flush=True)
    if args.action == 'run':
        run(args, spec)


if __name__ == '__main__':
    main()
