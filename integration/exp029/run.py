"""EXP-029 · preview, manually launch or resume on GPUs 2 and 4, or verify offline."""
import argparse
import errno
import json
import multiprocessing
import os
from pathlib import Path
import signal
import time
from uuid import uuid4

from . import analysis
from .contract import (GPUS, GRACE, HERE, ROOT, ROUNDS, q3, SECONDS, assets, digest, lc, p,
                       plan, require, schedule, sha, sources)
from .worker import worker
from experiments.video_inference_optimization import parallel_workers as guards

runner = guards.runner


def publish(path, value):
    """Immutable checkpoint. Ignore private partial writes after an interruption."""
    part = path.with_name(uuid4().hex+'.part')
    with part.open('xb') as stream:
        stream.write(lc.canonical(value))
        stream.flush()
        os.fsync(stream.fileno())
    os.link(part, path)


def checkouts(spec):
    commits = {}
    for name, repo, branch in [('Distillation', ROOT, 'main'), ('GRACE', GRACE, 'qat-int4-token-reduction'),
                               ('LLMC', ROOT/'reproduction/LLMC', 'fyp-integration')]:
        status = p.audit.checkout_identity(repo)
        require(status['dirty'] is False and status['branch'] == branch and status['head']
                and status['head'] == spec['pins'].get(name, status['head']), f'Check clean pinned {name} branch')
        commits[name] = status['head']
    return commits


def budget(elapsed, minutes):
    require(0 <= elapsed < SECONDS and 1 <= minutes <= 720, 'No approved GPU time remaining or invalid session cap')
    return min(SECONDS-elapsed, minutes*60)


def supervise(folder, args, spec, allocation, index, offset, deadline, info, target=worker, prior=None):
    devices, cpus, stopped = allocation
    ctx = multiprocessing.get_context('spawn')
    barrier = ctx.Barrier(2)
    procs = []
    previous = signal.signal(signal.SIGALRM, guards.expired)
    try:
        for gpu, arm in zip(GPUS, ROUNDS[index], strict=True):
            guards.check_stop(stopped, deadline)
            require(guards.device(gpu, runner.ensure_gpu_idle(gpu)) == devices[gpu], 'GPU changed')
            path = folder/gpu
            path.mkdir()
            proc = ctx.Process(target=target, args=(path, args, spec, gpu, arm, devices[gpu]['uuid'],
                               cpus[gpu], barrier, deadline, index, offset, os.getpid()))
            proc.start()
            procs.append(proc)
        signal.setitimer(signal.ITIMER_REAL, max(.001, deadline-time.monotonic()))
        seen = dict(prior or {})
        while True:
            guards.check_stop(stopped, deadline)
            require(runner.memory() > 4*analysis.GIB, 'Insufficient host headroom')
            alive = False
            for j, (gpu, proc) in enumerate(zip(GPUS, procs, strict=True)):
                if not proc.is_alive():
                    proc.join()
                    if (folder/gpu/'timeout').exists():
                        raise TimeoutError('Warmup projects an overrun')
                    require(proc.exitcode == 0, f'GPU {gpu} failed, inspect {folder/gpu/"worker.log"}')
                    continue
                alive = True
                try:
                    status = Path(f'/proc/{proc.pid}/status').read_text()
                except FileNotFoundError:
                    continue
                for line in status.splitlines():
                    if line.startswith('VmHWM:'):
                        info['host'][j] = max(info['host'][j], int(line.split()[1])*1024)
                require(info['host'][j] <= 48*analysis.GIB, 'Worker exceeded host cap')
                live = runner.gpu_state(gpu)
                require(guards.device(gpu, live) == devices[gpu], 'Device identity drift')
                used = runner.check_gpu(live, proc.pid)
                require(used < spec['device']['limit'], 'Device headroom exhausted')
                info['device'][j] = max(info['device'][j], used)
                info['samples'][j] += int(bool(live['processes']))
            while offset+len(info['pairs']) < len(schedule(index//2)):
                pos = offset+len(info['pairs'])
                paths = [folder/g/f'window-{pos}.json' for g in GPUS]
                if not all(f.exists() for f in paths):
                    break
                # The last window commits only with two clean process exits.
                if pos+1 == len(schedule(index//2)) and alive:
                    break
                pair = [lc.read(f) for f in paths]
                analysis.check_pair(pair, index, pos, spec['device']['limit'], seen)
                if pos+1 < len(schedule(index//2)):
                    # A terminal or scheduler may kill the parent before the exit receipt.
                    publish(folder/f'accepted-{pos:03}.json', dict(pair=digest(pair),
                            host=info['host'], device=info['device'], samples=info['samples']))
                info['pairs'].append(pair)
                print(f'Round {index+1}/4 window {pos+1}/{len(schedule(index//2))} '
                      f"GPU 2 / 4 seconds {pair[0]['seconds']:.2f} / {pair[1]['seconds']:.2f}", flush=True)
            if not alive:
                require(offset+len(info['pairs']) == len(schedule(index//2)), 'Missing worker output')
                guards.check_stop(stopped, deadline)
                return
            time.sleep(.5)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        guards.cancel(procs)
        for j, proc in enumerate(procs):
            info['status'][j] = proc.exitcode


def checkpoint(root, seq, record):
    publish(root/f'attempt-{seq:04}.json', dict(record=record, sha256=digest(record)))


def restore(root, metadata):
    if not (root/'run.json').exists():
        require(not list(root.glob('attempt-*')), 'Missing original run identity')
        publish(root/'run.json', metadata)
    require(lc.read(root/'run.json') == metadata, 'Resume requires identical plan, commits and GPUs')
    state = dict(metadata, attempts=[])
    for i, path in enumerate(sorted(root.glob('attempt-*.json'))):
        require(path.name == f'attempt-{i:04}.json' and not path.is_symlink(), 'Broken checkpoint sequence')
        item = lc.read(path)
        require(item['sha256'] == digest(item['record']), 'Corrupt checkpoint')
        state['attempts'].append(item['record'])
    seq = len(state['attempts'])
    folder = root/f'launch-{seq:04}'
    if folder.exists():
        # No worker is started before the durable begin marker. The allocation lock
        # and idle checks are held while recovering an unclosed launch.
        _, index, offset, _ = analysis.replay(state, metadata['spec'], complete=False)
        recovered = dict(round=index, offset=offset, outcome='interrupt', status=[None, None],
                         pairs=[], headers=[], host=[0, 0], device=[0, 0], samples=[0, 0], elapsed=.001)
        if (folder/'begin.json').exists():
            start = lc.read(folder/'begin.json')
            # Count downtime conservatively up to the reserved session allowance.
            age = time.time()-start['wall']
            require(age > 0, 'Clock moved backwards during interruption')
            recovered['elapsed'] = min(age, start['allowed']+10)
            for marker in sorted(folder.glob('accepted-*.json')):
                pos = offset+len(recovered['pairs'])
                require(marker.name == f'accepted-{pos:03}.json', 'Gap in paired journal')
                pair = [lc.read(folder/g/f'window-{pos}.json') for g in GPUS]
                saved = lc.read(marker)
                require(digest(pair) == saved.pop('pair'), 'Damaged paired journal')
                analysis.fields(saved, 'host device samples')
                recovered.update(saved)
                recovered['pairs'].append(pair)
            if recovered['pairs']:
                recovered['headers'] = [lc.read(folder/g/'header.json') for g in GPUS]
        checkpoint(root, seq, recovered)
        state['attempts'].append(recovered)
    return state


def run_round(root, args, state, allocation, index, offset, deadline):
    seq = len(state['attempts'])
    folder = root/f'launch-{seq:04}'
    folder.mkdir(mode=0o700)
    started = time.monotonic()
    publish(folder/'begin.json', dict(allowed=deadline-started, wall=time.time()))
    info = dict(round=index, offset=offset, outcome='failure', pairs=[], headers=[],
                host=[0, 0], device=[0, 0], samples=[0, 0], status=[None, None])
    print('Private launch', folder, 'round', index+1, 'first window', offset+1, flush=True)
    try:
        prior = {r['case']: r['input'] for previous in state['attempts'] for pair in previous['pairs']
                 for w in pair for r in w['rows']}
        supervise(folder, args, state['spec'], allocation, index, offset, deadline, info, prior=prior)
        info['outcome'] = 'ok'
    except (OSError, KeyboardInterrupt) as exc:
        if isinstance(exc, OSError) and not isinstance(exc, (InterruptedError, TimeoutError)) and (
                exc.errno not in (errno.EIO, errno.EPIPE)):
            raise
        info['outcome'] = 'timeout' if isinstance(exc, TimeoutError) else 'interrupt'
        if offset+len(info['pairs']) == len(schedule(index//2)):
            info['pairs'].pop()
        raise
    finally:
        info['elapsed'] = time.monotonic()-started
        if info['pairs']:
            info['headers'] = [lc.read(folder/g/'header.json') for g in GPUS]
        checkpoint(root, seq, info)
        state['attempts'].append(info)


def verify(folder, spec=None):
    files = ('result.json', 'summary.md')
    require(not folder.is_symlink() and {f.name for f in folder.iterdir()} == {*files, 'complete.json'}
            and all(f.is_file() and not f.is_symlink() and f.stat().st_size <= 16*2**20 for f in folder.iterdir())
            and lc.read(folder/'complete.json') == {k: sha(folder/k) for k in files}, 'Bundle integrity failure')
    expected = analysis.summary(lc.read(folder/'result.json'), plan() if spec is None else spec)
    require((folder/'summary.md').read_text() == expected, 'Summary drift')
    return expected


def export(root, dest, state, spec):
    report = analysis.summary(state, spec)
    stage = root/('bundle-'+uuid4().hex)
    stage.mkdir()
    lc.write(stage/'result.json', state)
    with (stage/'summary.md').open('x') as stream:
        stream.write(report)
    lc.write(stage/'complete.json', {k: sha(stage/k) for k in ('result.json','summary.md')})
    verify(stage, spec)
    dest.parent.mkdir(exist_ok=True)
    require(not dest.exists() and not dest.is_symlink(), 'Report already exists')
    stage.rename(dest)
    print(report)
    print('Verified bundle', dest)


def run(args, spec):
    require(args.allow_video and args.digest == digest(spec)
            and os.getenv('TRITON_INTERPRET', '0') == os.getenv('CUDA_LAUNCH_BLOCKING', '0') == '0',
            'Check digest, approval and execution environment')
    name = p.audit.component(args.name)
    root = p.audit.safe(HERE, Path('outputs')/name)
    dest = p.audit.safe(HERE, Path('reports')/name)
    require(not dest.exists(), 'Completed report exists. Use verify.')
    commits = checkouts(spec)
    with guards.allocation(GPUS, 48) as allocation:
        devices, cpus, stopped = allocation
        require(len(set(cpus['2']+cpus['4'])) == 12, 'Need six distinct assigned CPUs per worker')
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        metadata = dict(spec=spec, reviewed=args.digest, commits=commits,
                        devices={g: p.digest(devices[g]['uuid']) for g in GPUS})
        state = restore(root, metadata)
        _, index, offset, elapsed = analysis.replay(state, spec, complete=False)
        deadline = time.monotonic()+budget(elapsed, args.minutes)
        while index < 4:
            # Reserve time for cancellation before either ceiling.
            guards.check_stop(stopped, deadline-10)
            guards.admission(48)
            guards.check_stop(stopped, deadline-10)
            require(sources() == spec['sources'], 'Runner changed')
            run_round(root, args, state, allocation, index, offset, deadline-10)
            _, index, offset, elapsed = analysis.replay(state, spec, complete=False)
        assets(args.binary, args.packs, spec)
        require(checkouts(spec) == commits and sources() == spec['sources'], 'Source changed during execution')
        export(root, dest, state, spec)


def main():
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest='action', required=True)
    commands.add_parser('verify').add_argument('folder', type=Path)
    commands.add_parser('preview')
    for action in ('plan', 'run'):
        cmd = commands.add_parser(action)
        cmd.add_argument('--binary', type=Path, required=True)
        cmd.add_argument('--packs', type=Path, default=HERE.parent/'exp025v/outputs'/q3.DE.name/'llmc')
        if action == 'run':
            cmd.add_argument('--name', required=True, help='Stable private attempt name. Repeat to resume.')
            cmd.add_argument('--minutes', type=int, default=720, help='Optional shorter session timeout')
            cmd.add_argument('--digest', required=True)
            cmd.add_argument('--allow-video', action='store_true')
    args = cli.parse_args()
    if args.action == 'verify':
        print(verify(args.folder))
        return
    spec = plan()
    if args.action != 'preview':
        assets(args.binary, args.packs, spec)
    print(json.dumps({k: v for k, v in spec.items() if k != 'windows'}, indent=2))
    for order, windows in enumerate(spec['windows']):
        print(('Forward','Reverse')[order], len(windows), 'windows,',
              sum(len(n) for n, fixed in windows if not fixed), 'natural, two fixed-32, digest', digest(windows))
    print('Plan digest', digest(spec), flush=True)
    if args.action == 'run':
        try:
            run(args, spec)
        except (InterruptedError, KeyboardInterrupt, TimeoutError) as exc:
            print(f'Stopped ({type(exc).__name__}). Private run {args.name}. '
                  'Repeat the same command only with time remaining.', flush=True)
            raise SystemExit(124 if isinstance(exc, TimeoutError) else 130) from exc


if __name__ == '__main__':
    main()
