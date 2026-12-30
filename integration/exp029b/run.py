"""EXP-029B unpruned paired run. Version the r5 supervisor without modifying pinned sources."""
import argparse
import errno
import fcntl
import multiprocessing
import os
import signal
from pathlib import Path
import time

from integration.exp029.run import assets, checkpoint, checkouts, guards, publish, runner
from integration.exp029.contract import GPUS, schedule, digest, lc, p, require
from integration.exp029.scored.protocol import c
from .protocol import HERE, ROUNDS, sources, plan, collect
from .worker import worker
from . import analysis, report, scoring


def budget(elapsed, minutes, spec):
    remaining = spec['seconds_per_gpu'] - elapsed
    require(remaining > 10 and 1 <= minutes <= 1440, 'No time remaining or invalid session limit')
    return min(remaining, minutes*60)


def supervise(folder, args, spec, allocation, index, offset, deadline, info, target=worker, prior=None):
    require(0 <= index < len(ROUNDS), 'Unexpected launch outside the selected rounds')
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
            while offset+len(info['pairs']) < len(schedule(0)):
                pos = offset+len(info['pairs'])
                paths = [folder/g/f'window-{pos}.json' for g in GPUS]
                if not all(f.exists() for f in paths):
                    break
                # The last window commits only with two clean process exits.
                if pos+1 == len(schedule(0)) and alive:
                    break
                pair = [lc.read(f) for f in paths]
                analysis.check_pair(pair, index, pos, spec['device']['limit'], seen)
                if pos+1 < len(schedule(0)):
                    # A terminal or scheduler may kill the parent before the exit receipt.
                    publish(folder/f'accepted-{pos:03}.json', dict(pair=digest(pair),
                            host=info['host'], device=info['device'], samples=info['samples']))
                info['pairs'].append(pair)
                print(f'Round {index+1}/{len(ROUNDS)} window {pos+1}/{len(schedule(0))} '
                      f"GPU 2 / 4 seconds {pair[0]['seconds']:.2f} / {pair[1]['seconds']:.2f}", flush=True)
            if not alive:
                require(offset+len(info['pairs']) == len(schedule(0)), 'Missing worker output')
                guards.check_stop(stopped, deadline)
                return
            time.sleep(.5)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        guards.cancel(procs)
        for j, proc in enumerate(procs):
            info['status'][j] = proc.exitcode


def restore(root, metadata):
    if not (root/'run.json').exists():
        require(not list(root.glob('launch-*')), 'Missing run identity for existing launches')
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
        require(index < len(ROUNDS), 'Unexpected launch after completion')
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
    print('Private launch', folder, 'deployments', ROUNDS[index], 'first window', offset+1, flush=True)
    try:
        prior = {r['case']: r['input'] for previous in state['attempts'] for pair in previous['pairs']
                 for w in pair for r in w['rows']}
        supervise(folder, args, state['spec'], allocation, index, offset, deadline, info, target=worker, prior=prior)
        info['outcome'] = 'ok'
    except (OSError, KeyboardInterrupt) as exc:
        if isinstance(exc, OSError) and not isinstance(exc, (InterruptedError, TimeoutError)) and (
                exc.errno not in (errno.EIO, errno.EPIPE)):
            raise
        info['outcome'] = 'timeout' if isinstance(exc, TimeoutError) else 'interrupt'
        if offset+len(info['pairs']) == len(c.schedule(0)):
            info['pairs'].pop()
        raise
    finally:
        info['elapsed'] = time.monotonic()-started
        if info['pairs']:
            info['headers'] = [lc.read(folder/g/'header.json') for g in GPUS]
        checkpoint(root, seq, info)
        state['attempts'].append(info)


def run(args, spec, root):
    require(args.allow_video and args.digest == digest(spec)
            and os.getenv('TRITON_INTERPRET', '0') == os.getenv('CUDA_LAUNCH_BLOCKING', '0') == '0',
            'Check digest, approval and execution environment')
    commits = checkouts(spec)
    with guards.allocation(GPUS, 48) as allocation:
        devices, cpus, stopped = allocation
        require(len(set(cpus['2']+cpus['4'])) == 12, 'Need six distinct assigned CPUs per worker')
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        metadata = dict(spec=spec, reviewed=args.digest, commits=commits,
                        devices={g: p.digest(devices[g]['uuid']) for g in GPUS})
        state = restore(root, metadata)
        _, index, offset, elapsed = analysis.replay(state, spec, complete=False)
        deadline = time.monotonic()+budget(elapsed, args.minutes, spec)
        collect(root, state, complete=False)
        while index < len(ROUNDS):
            # Reserve time for cancellation before either ceiling.
            guards.check_stop(stopped, deadline-10)
            guards.admission(48)
            guards.check_stop(stopped, deadline-10)
            require(sources() == spec['sources'], 'Runner changed')
            run_round(root, args, state, allocation, index, offset, deadline-10)
            _, index, offset, elapsed = analysis.replay(state, spec, complete=False)
    assets(args.binary, args.packs, spec)
    require(checkouts(spec) == commits and sources() == spec['sources'], 'Source changed during execution')
    return state


def completed(root, spec):
    """Read the immutable journal without a GPU lock, inference, or new checkpoint."""
    meta = lc.read(p.audit.safe(root, 'run.json'))
    require(meta['reviewed'] == digest(spec) and meta['spec'] == spec, 'Wrong scored plan')
    attempts = []
    for i, path in enumerate(sorted(root.glob('attempt-*.json'))):
        require(not path.is_symlink() and path.name == f'attempt-{i:04}.json', 'Journal gap')
        record = lc.read(path)
        require(record['sha256'] == digest(record['record']), 'Corrupt attempt')
        attempts.append(record['record'])
    state = dict(meta, attempts=attempts)
    analysis.replay(state, spec)
    return state


def finalize(root, dest, state, spec):
    require(not dest.exists() and state['commits'] == checkouts(spec), 'Check report name and clean launch sources')
    analysis.replay(state, spec)
    answers, identities = collect(root, state, complete=True)
    scores = scoring.score(root, spec, answers, identities)
    require(sources() == spec['sources'] and checkouts(spec) == state['commits'], 'Scoring source drift')
    report.export(root, dest, state, scores, spec)


def main():
    os.umask(0o077)
    os.environ.update(CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1',
                      TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest='action', required=True)
    options = argparse.ArgumentParser(add_help=False)
    options.add_argument('--hours', type=int, required=True)
    commands.add_parser('preview', parents=[options])
    commands.add_parser('verify').add_argument('folder', type=Path)
    for action in ('plan', 'run', 'score'):
        cmd = commands.add_parser(action, parents=[options])
        if action != 'score':
            cmd.add_argument('--binary', type=Path, required=True)
            cmd.add_argument('--packs', type=Path, default=c.HERE.parent/'exp025v/outputs'/c.q3.DE.name/'llmc')
        if action != 'plan':
            cmd.add_argument('--name', required=True)
            cmd.add_argument('--digest', required=True)
        if action == 'run':
            cmd.add_argument('--allow-video', action='store_true', required=True)
            cmd.add_argument('--minutes', type=int, default=1440)
    args = cli.parse_args()
    if args.action == 'verify':
        print(report.verify(args.folder))
        return
    spec = plan(args.hours)
    if args.action in ('plan', 'run'):
        assets(args.binary, args.packs, spec)
    mode = 'one pass each for BF16, W8A16 and W8A8'
    print(f"EXP-029B unpruned, {mode}, GPUs 2 and 4, {850*len(spec['score_sets']):,} natural answers, "
          f"{4*len(spec['rounds'])} fixed probes excluded, {args.hours} h/GPU")
    print('Plan digest', digest(spec), flush=True)
    if args.action in ('plan', 'preview'):
        return
    require(args.digest == digest(spec), 'Review the scored plan digest')
    name = p.audit.component(args.name)
    require(name.startswith('exp029b_three_'), 'Use a new exp029b_three_ run name')
    root = p.audit.safe(HERE, Path('outputs')/name)
    dest = p.audit.safe(HERE, Path('reports')/name)
    require(not dest.exists(), 'Report already exists. Use verify.')
    if args.action == 'run':
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
    with p.audit.safe(root, 'scored.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == 'score':
            state = completed(root, spec)
        else:
            try:
                state = run(args, spec, root)
            except (InterruptedError, KeyboardInterrupt, TimeoutError) as exc:
                print('Stopped. Preserve the journal. Resume only within the remaining cumulative budget.')
                raise SystemExit(124 if isinstance(exc, TimeoutError) else 130) from exc
        print('Inference complete. GPU locks released. Use score with this name and digest to retry CPU scoring.')
        finalize(root, dest, state, spec)


if __name__ == '__main__':
    main()
