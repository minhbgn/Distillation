"""EXP-029 scored rerun. Two GPU workers, then independent CPU scoring."""
import argparse
import errno
import fcntl
import os
from pathlib import Path
import time

from ..run import (assets, budget, checkpoint, checkouts, guards, publish, restore, supervise)
from .protocol import (analysis, c, collect, digest, GPUS, lc, p, plan, require, sources)
from .worker import worker
from . import report, scoring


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
        supervise(folder, args, state['spec'], allocation, index, offset, deadline, info, target=worker, prior=prior)
        info['outcome'] = 'ok'
    except (OSError, KeyboardInterrupt) as exc:
        if isinstance(exc, OSError) and not isinstance(exc, (InterruptedError, TimeoutError)) and (
                exc.errno not in (errno.EIO, errno.EPIPE)):
            raise
        info['outcome'] = 'timeout' if isinstance(exc, TimeoutError) else 'interrupt'
        if offset+len(info['pairs']) == len(c.schedule(index//2)):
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
        deadline = time.monotonic()+budget(elapsed, args.minutes)
        collect(root, state, complete=False)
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
    commands.add_parser('preview')
    commands.add_parser('verify').add_argument('folder', type=Path)
    for action in ('plan', 'run', 'score'):
        cmd = commands.add_parser(action)
        if action != 'score':
            cmd.add_argument('--binary', type=Path, required=True)
            cmd.add_argument('--packs', type=Path, default=c.HERE.parent/'exp025v/outputs'/c.q3.DE.name/'llmc')
        if action != 'plan':
            cmd.add_argument('--name', required=True)
            cmd.add_argument('--digest', required=True)
        if action == 'run':
            cmd.add_argument('--allow-video', action='store_true', required=True)
            cmd.add_argument('--minutes', type=int, default=720)
    args = cli.parse_args()
    if args.action == 'verify':
        print(report.verify(args.folder))
        return
    spec = plan()
    if args.action in ('plan', 'run'):
        assets(args.binary, args.packs, spec)
    print('Scored r5, GPUs 2 and 4, 3,400 natural answers, 16 fixed probes excluded, 12 h/GPU')
    print('Plan digest', digest(spec), flush=True)
    if args.action in ('plan', 'preview'):
        return
    require(args.digest == digest(spec), 'Review the scored plan digest')
    name = p.audit.component(args.name)
    root = p.audit.safe(c.HERE, Path('outputs')/name)
    dest = p.audit.safe(c.HERE, Path('reports')/name)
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
                print('Stopped. Preserve the private journal and resume with the same name and digest.')
                raise SystemExit(124 if isinstance(exc, TimeoutError) else 130) from exc
        print('Inference complete. GPU locks released. Use score with this name and digest to retry CPU scoring.')
        finalize(root, dest, state, spec)


if __name__ == '__main__':
    main()
