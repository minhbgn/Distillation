#!/usr/bin/env python3
"""Observe the Linux joint evaluation controller. Never launch or signal GPU jobs."""
import argparse
import fcntl
from http.client import HTTPException
import json
import os
from pathlib import Path
import re
import signal
import sys
import time
import urllib.request

# Use the pinned child from any working directory. A standalone copy can
# also be launched from Distillation or GRACE without updating the checkout.
def grace_root():
    child = Path('reproduction/GRACE')
    for root in (Path(__file__).resolve().parents[1] / child, Path.cwd() / child, Path.cwd()):
        if (root / 'evaluation/runners/run_postquant_images.py').is_file():
            return root.resolve()
    raise SystemExit('Cannot find the GRACE runner. Run from Distillation or its GRACE checkout.')


sys.path.insert(0, str(grace_root()))

from evaluation.protocols import postquant_images as p, postquant_videos as v

DEFAULT = p.EXP / 'outputs/postquant_joint_002'
RUNNER = p.ROOT / 'evaluation/runners/run_postquant_images.py'
TOPIC = 'fyp-process-health'
SUCCESS = 'finished work with no errors'
CELLS = p.cells({'videos': v.COUNTS})


def controller(output, proc=Path('/proc')):
    """Identify a run by checkout, output, PID and start ticks, including after resume."""
    for base in proc.iterdir():
        if not base.name.isdigit():
            continue
        try:
            if base.stat().st_uid != os.getuid():
                continue
            argv = (base / 'cmdline').read_bytes().decode(errors='replace').rstrip('\0').split('\0')
            if not Path(argv[0]).name.startswith('python') or '--with-video' not in argv:
                continue
            cwd = (base / 'cwd').resolve(strict=True)
            if '-m' in argv:
                i = argv.index('-m') + 1
                if argv[i] != 'evaluation.runners.run_postquant_images' or cwd != p.ROOT:
                    continue
            else:
                i = next(j for j, a in enumerate(argv) if Path(a).name == RUNNER.name)
                if (cwd / argv[i]).resolve() != RUNNER:
                    continue
            args = argv[i+1:]
            if 'run' not in args:
                continue
            target = DEFAULT
            for j, arg in enumerate(args):
                if arg == '--output':
                    target = cwd / args[j+1]
                elif arg.startswith('--output='):
                    target = cwd / arg.partition('=')[2]
            if target.resolve() != output:
                continue
            fields = (base / 'stat').read_text().rsplit(')', 1)[1].split()
            if fields[0] in ('Z', 'X'):
                continue
            boot = next(int(line.split()[1]) for line in (proc / 'stat').read_text().splitlines()
                        if line.startswith('btime '))
            return dict(pid=int(base.name), ticks=int(fields[19]), boot=boot)
        except (OSError, StopIteration, IndexError, ValueError):
            continue
    return None


def optional(path):
    try:
        data = p.read(path)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def error_excerpt(path):
    """Extract traceback locations and known errors. Never forward unrestricted log lines."""
    try:
        with path.open('rb') as stream:
            stream.seek(max(0, stream.seek(0, 2) - 65536))
            text = stream.read(65536).decode(errors='replace')
    except OSError:
        return ''
    frames = re.findall(r'File "(?:[^"\n]*/)?([\w.-]{1,64}\.py)", line (\d{1,7})', text)
    errors = re.findall(r'(?m)^(?:[\w.]+\.)?([A-Za-z]{0,48}(?:Error|Exception)|KeyboardInterrupt):?', text)
    reasons = re.findall(r'CUDA out of memory(?:\. Tried to allocate [0-9.]+ [KMG]iB)?|'
                         r'CUDA error|out of memory|no space left on device|'
                         r'video control mismatch|invalid video KV or decoder work|'
                         r'peak video memory exceeds declared budget|checkpoint hash mismatch|'
                         r'wrong checkpoint identity|invalid global selection|incomplete queue|'
                         r'permission denied|segmentation fault|bus error|device-side assert triggered|'
                         r'protocol changed|hash mismatch|validation failed|input/output error|'
                         r'cannot allocate memory|killed by signal \d{1,2}', text, re.I)
    lines = [f'  {name} line {line}' for name, line in frames[-3:]]
    if errors or reasons:
        lines.append(' '.join(errors[-1:] + reasons[-1:]))
    return '\n'.join(lines)


def outcome(root, owner, controller_log=None):
    """A vanished controller or a zero worker exit alone never proves completion."""
    started = owner['boot'] + owner['ticks'] / os.sysconf('SC_CLK_TCK')
    completed = 0
    details = []
    owned = False
    for suite, method in CELLS:
        folder = root / p.cell(suite, method)
        marker = optional(folder / 'COMPLETE.json')
        if marker:
            completed += 1
        for attempt in sorted(folder.glob('attempt_*'), reverse=True):
            path = attempt / 'job.json'
            if not path.is_file() or path.stat().st_mtime < started - 1:
                continue
            job = optional(path)
            if job.get('controller_pid') != owner['pid']:
                continue
            owned = True
            if marker.get('attempt') == attempt.name:
                break
            result = optional(attempt / 'exit.json')
            status = optional(attempt / 'status.json')
            rc = result.get('returncode')
            code = f'exit {rc}' if type(rc) is int else 'no exit record'
            if type(rc) is int and rc < 0:
                try:
                    code += f' ({signal.Signals(-rc).name})'
                except ValueError:
                    pass  # Some Linux real-time signals have no Python enum name.
            gpu = str(job.get('gpu',''))
            gpu = gpu if gpu.isdecimal() and len(gpu) <= 3 else '?'
            line = f'{suite}/{method} GPU {gpu} {code}'
            if re.fullmatch(r'attempt_[0-9]{8}T[0-9]{6}_[0-9]{6}Z', attempt.name):
                line += f' {attempt.name}'
            if type(status.get('completed')) is int:
                line += f", progress {status['completed']}"
            excerpt = error_excerpt(attempt / 'run.log') or error_excerpt(attempt / 'progress.log')
            if excerpt:
                line += '\n' + excerpt
            # The controller cancels the other workers after the first failure.
            details.append((bool(result.get('interrupted')), line))
            break

    if owned and not details and completed == len(CELLS):
        try:
            frozen = p.read(root / 'protocol.json')
            if (frozen['kind'] == v.CONTRACT and p.cells(frozen) == CELLS
                    and not p.pending(root, frozen, retry_failed=True)):
                return SUCCESS
        except (ValueError, OSError, KeyError, TypeError, IndexError) as exc:
            print('Completion verification failed:', exc, flush=True)
        details.append((False, 'Completion verification failed. Inspect COMPLETE.json and exit records.'))

    lines = [f'Joint evaluation stopped. {completed}/{len(CELLS)} completion markers.']
    if controller_log and controller_log.is_file() and controller_log.stat().st_mtime >= started - 1:
        excerpt = error_excerpt(controller_log)
        if excerpt:
            lines.append(excerpt)
    lines.extend(line for _, line in sorted(details)[:4])
    if not details:
        lines.append('No current worker failure record. Check the controller terminal.')
    lines.append('See the latest attempt/run.log on the server. A budget or operator stop can interrupt workers.')
    return '\n'.join(lines).encode()[:3800].decode(errors='ignore')


def publish(body):
    success = body == SUCCESS
    headers = {'Title': 'FYP evaluation finished' if success else 'FYP evaluation stopped',
               'Priority': 'default' if success else 'high',
               'Tags': 'white_check_mark' if success else 'warning',
               'Content-Type': 'text/plain; charset=utf-8'}
    request = urllib.request.Request('https://ntfy.sh/' + TOPIC, data=body.encode(), headers=headers)
    if os.environ.get('NTFY_TOKEN'):
        request.add_unredirected_header('Authorization', 'Bearer ' + os.environ['NTFY_TOKEN'])
    with urllib.request.urlopen(request, timeout=15) as response:
        if not 200 <= response.status < 300:
            raise RuntimeError(f'ntfy returned HTTP {response.status}')


def save(path, state):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(state) + '\n')
    tmp.replace(path)


def poll(args, path, now, proc=Path('/proc'), send=publish):
    state = p.read(path) if path.exists() else {}
    live = controller(args.output, proc)
    if live:
        if state.get('owner') != live or 'missing' in state:
            print(f"Following controller {live['pid']}", flush=True)
            save(path, {'owner': live})
        return False
    if not state or state.get('sent'):
        return state.get('sent') == 'success'
    if 'missing' not in state:
        state['missing'] = now
        save(path, state)
        print('Controller ended. Waiting for a possible resume.', flush=True)
    if now - state['missing'] < args.grace_seconds:
        return False
    if 'body' not in state:
        state['body'] = outcome(args.output / 'full', state['owner'], args.controller_log)
        save(path, state)
    # A new controller may have started during final artifact verification.
    if controller(args.output, proc):
        return False
    body = state['body']
    if args.dry_run:
        print('DRY RUN', body, flush=True)
    else:
        send(body)
    state['sent'] = 'success' if body == SUCCESS else 'stopped'
    save(path, state)
    print('Recorded', state['sent'], flush=True)
    return body == SUCCESS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT, help='Joint output directory containing full/')
    parser.add_argument('--interval', type=int, default=5)
    parser.add_argument('--grace-seconds', type=int, default=120, help='Silence stops followed by a prompt resume')
    parser.add_argument('--controller-log', type=Path, help='Optional log dedicated to this controller invocation')
    parser.add_argument('--dry-run', action='store_true', help='Use separate state and print instead of posting')
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.interval < 1 or args.grace_seconds < 0 or not (args.output/'video_gate/report.json').is_file():
        parser.error('Use a gated joint output, positive interval and nonnegative grace period')
    directory = args.output / 'health_monitor'
    directory.mkdir(mode=0o700, exist_ok=True)
    path = directory / ('preview.json' if args.dry_run else 'watch.json')
    with path.with_suffix('.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('A watcher already owns this output')
        print(f"Watching {args.output} every {args.interval}s. Waiting for or following a run.", flush=True)
        while True:
            try:
                if poll(args, path, time.time()):
                    return
            except (OSError, RuntimeError, HTTPException) as exc:
                print(f'Monitor or delivery error ({type(exc).__name__}). Retrying.', flush=True)
                time.sleep(max(30, args.interval))
                continue
            time.sleep(args.interval)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
