#!/usr/bin/env python3
"""Poll one evaluation controller; publish failures only, with durable deduplication.

No GPU allocations or changes to evaluation files. Run outside PID-isolating
sandboxes so /proc exposes the real workers. Historical controller runs are ignored.
"""
import argparse
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.parse
import urllib.request

DEFAULT_ROOT = Path(__file__).resolve().parents[1] / (
    'reproduction/GRACE/experiments/qat_int4_token_reduction_576_seed42/'
    'results_video_retry_gpu1/full')


def log(message):
    print(f'{datetime.now(timezone.utc).isoformat()} {message}', flush=True)


def read_json(path):
    return json.loads(path.read_text())


def atomic_json(path, value):
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def process_info(pid, proc=Path('/proc')):
    try:
        base = proc / str(pid)
        fields = (base / 'stat').read_text().rsplit(')', 1)[1].split()
        if fields[0] in ('Z', 'X'):
            return None
        return dict(pid=int(pid), start=fields[19],
                    argv=(base / 'cmdline').read_bytes().decode(errors='replace').rstrip('\0').split('\0'))
    except (FileNotFoundError, ProcessLookupError):
        return None


def workers(root, proc=Path('/proc')):
    found = {}
    for base in proc.iterdir():
        if not base.name.isdigit():
            continue
        try:
            info = process_info(base.name, proc)
            if info is None:
                continue
            argv = info['argv']
            paths = []
            for index, arg in enumerate(argv[:-1]):
                if Path(arg).name == 'parallel_video_worker.py':
                    paths.append(argv[index + 1])
                elif arg == '--worker':
                    paths.append(argv[index + 1])
            for value in paths:
                job = Path(value)
                if job.is_absolute() and job.name == 'job.json' and root in job.parents:
                    found[str(job.parent)] = dict(pid=info['pid'], start=info['start'])
        except (OSError, ValueError, IndexError):
            # Unrelated processes can disappear or belong to another login.
            continue
    return found


def tail(path, limit=65536):
    try:
        with path.open('rb') as stream:
            size = stream.seek(0, 2)
            stream.seek(max(0, size - limit))
            return stream.read().decode(errors='replace')
    except FileNotFoundError:
        return ''


def progress(attempt):
    for name in ('answers.checkpoint.jsonl', 'telemetry.jsonl'):
        lines = tail(attempt / name, 1024 * 1024).splitlines()
        for line in reversed(lines[-3:]):
            try:
                return int(json.loads(line)['index']) + 1
            except (ValueError, KeyError, TypeError):
                pass
    return 0


def failure_reason(attempt, fallback):
    lines = tail(attempt / 'run.log').replace('\r', '\n').splitlines()
    relevant = []
    for line in lines:
        value = line.strip()
        if value and any(word in value.lower() for word in (
                'error:', 'exception:', 'outofmemoryerror', 'out of memory',
                'killed', 'segmentation fault', 'fatal', 'runtimeerror', 'assertionerror')):
            relevant.append(value)
    if relevant:
        # Preserve the terminating exception rather than thousands of progress lines.
        return '\n'.join(relevant[-3:])[-1200:]
    return fallback


def discover(root, controller_pid, entries, now):
    """Enroll the latest attempt per configuration for this controller only."""
    for directory in root.glob('*/*/*'):
        if not directory.is_dir():
            continue
        attempts = sorted(directory.glob('attempt_*'))
        if not attempts:
            continue
        attempt = attempts[-1]
        key = str(attempt)
        if key in entries or not (attempt / 'job.json').exists():
            continue
        try:
            job = read_json(attempt / 'job.json')
        except (OSError, ValueError):
            continue  # A writer can still be creating the file.
        if job.get('controller_pid') != controller_pid:
            continue
        entries[key] = dict(job=str(directory.relative_to(root)), gpu=job.get('gpu', '?'),
            first_seen=now, status='running', notified=False)


def inspect(root, state, grace, now, proc=Path('/proc')):
    entries = state['attempts']
    discover(root, state['controller']['pid'], entries, now)
    controller = process_info(state['controller']['pid'], proc)
    controller_alive = controller is not None and controller['start'] == state['controller']['start']
    live_workers = workers(root, proc)
    failures = []
    for value, entry in entries.items():
        if entry['status'] in ('complete', 'failed'):
            if entry['status'] == 'failed' and not entry['notified']:
                failures.append((value, entry))
            continue
        attempt = Path(value)
        try:
            marker = attempt.parent / 'COMPLETE.json'
            if marker.exists() and read_json(marker).get('attempt') == attempt.name:
                entry.update(status='complete', finished=now)
                continue
            exit_file = attempt / 'exit.json'
            result = read_json(exit_file) if exit_file.exists() else None
        except (OSError, ValueError):
            continue
        worker = live_workers.get(value)
        if worker:
            entry['worker'] = worker
        reason = None
        if result is not None and result.get('returncode') != 0:
            rc = result.get('returncode')
            suffix = ''
            if isinstance(rc, int) and rc < 0:
                try:
                    suffix = f' ({signal.Signals(-rc).name})'
                except ValueError:
                    pass
            reason = f'Worker exited with returncode={rc}{suffix}.'
        elif result is not None and not (attempt / 'validated.json').exists():
            reason = 'Worker exited without validated.json; evaluation did not pass validation.'
        else:
            missing = not worker or not controller_alive
            if not missing:
                entry.pop('missing_since', None)
            else:
                entry.setdefault('missing_since', now)
                if now - entry['missing_since'] >= grace:
                    if not controller_alive:
                        reason = 'Evaluation controller exited before this attempt committed completion.'
                    elif result is not None:
                        reason = 'Worker exited but COMPLETE.json was not committed.'
                    else:
                        reason = ('Worker disappeared without exit.json. Exit status is unavailable; '
                                  'a kill or host OOM is possible but unconfirmed.')
        if reason:
            entry.update(status='failed', failed=now, reason=failure_reason(attempt, reason),
                         evidence=reason, saved_questions=progress(attempt))
            failures.append((value, entry))
    return failures, controller_alive


def message(root, attempt, entry, controller):
    reason = entry['reason']
    if reason != entry['evidence']:
        reason = entry['evidence'] + '\n' + reason
    body = (f"Host: {socket.gethostname()}\nEvaluation: {entry['job']}\n"
            f"GPU: {entry['gpu']} | controller PID: {controller['pid']}\n"
            f"Attempt: {Path(attempt).name}\nSaved questions: {entry['saved_questions']}\n"
            f"Failure: {reason}\nLog: {attempt}/run.log\n"
            'The watcher did not stop or restart any evaluations.\n'
            'The controller may retry CUDA OOMs automatically; check the latest attempt.')
    # ntfy's message limit is byte-based. Keep room for multibyte exception text.
    return body.encode('utf-8')[:3900].decode('utf-8', errors='ignore')


def publish(url, topic, body):
    headers = {'Title': 'FYP evaluation failed', 'Priority': 'high', 'Tags': 'warning',
               'Content-Type': 'text/plain; charset=utf-8'}
    token = os.environ.get('NTFY_TOKEN')
    if token:
        headers['Authorization'] = f'Bearer {token}'
    request = urllib.request.Request(url.rstrip('/') + '/' + urllib.parse.quote(topic, safe=''),
        data=body.encode('utf-8'), headers=headers, method='POST')
    with urllib.request.urlopen(request, timeout=20) as response:
        if not 200 <= response.status < 300:
            raise RuntimeError(f'ntfy returned HTTP {response.status}')
        response.read()


def poll(args, state, sender=publish, now=None, proc=Path('/proc')):
    now = time.time() if now is None else now
    failures, controller_alive = inspect(args.root, state, args.grace_seconds, now, proc)
    # Persist pending failures before network I/O so notification errors are retryable.
    state['watcher_pid'] = os.getpid()
    state['last_checked'] = datetime.now(timezone.utc).isoformat()
    state['controller_alive'] = controller_alive
    atomic_json(args.state, state)
    for attempt, entry in failures:
        body = message(args.root, attempt, entry, state['controller'])
        if args.dry_run:
            log('DRY-RUN failure notification:\n' + body)
            continue
        try:
            sender(args.ntfy_url, args.topic, body)
        except (OSError, RuntimeError) as error:
            log(f'Notification failed for {entry["job"]}: {error}; retrying next poll')
            continue
        entry['notified'] = True
        entry['notified_at'] = time.time()
        atomic_json(args.state, state)
        log(f'Failure notification sent: {entry["job"]}, {Path(attempt).name}')
    counts = {status: sum(e['status'] == status for e in state['attempts'].values())
              for status in ('running', 'complete', 'failed')}
    log(f'Controller {state["controller"]["pid"]}: alive={controller_alive}; {counts}')
    pending = any(e['status'] == 'failed' and not e['notified'] for e in state['attempts'].values())
    return not controller_alive and counts['running'] == 0 and not pending


def run(args):
    args.root = args.root.resolve()
    directory = args.root / 'health_monitor'
    directory.mkdir(exist_ok=True)
    args.state = (args.state or directory / f'controller_{args.controller_pid}.json').resolve()
    args.state.parent.mkdir(parents=True, exist_ok=True)
    with args.state.with_suffix('.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f'A watcher already owns {args.state}')
        if args.state.exists():
            state = read_json(args.state)
            if state['root'] != str(args.root) or state['controller']['pid'] != args.controller_pid:
                raise RuntimeError('Watcher state targets another controller/output')
        else:
            controller = process_info(args.controller_pid)
            if controller is None or not any('run_parallel_video_evaluation.py' in arg or
                    'run_token_reduction_video_retry.py' in arg for arg in controller['argv']):
                raise RuntimeError('Controller is not visible/alive. Run on the host, outside the sandbox, '
                                   'with the correct --controller-pid.')
            state = dict(schema=1, root=str(args.root), controller=dict(pid=controller['pid'],
                start=controller['start']), attempts={}, started=datetime.now(timezone.utc).isoformat())
            # Startup does not send a ping. Only inspect() can produce failure alerts.
        directory.joinpath(f'watcher_{args.controller_pid}.pid').write_text(str(os.getpid()) + '\n')
        log(f'Watching controller {args.controller_pid}; interval={args.interval}s; '
            f'topic={args.topic}; grace={args.grace_seconds}s; root={args.root}')
        while True:
            try:
                done = poll(args, state)
                if args.once or done:
                    log('Watcher finished; no success/availability notification sent.')
                    return 0
            except (OSError, RuntimeError, ValueError) as error:
                log(f'Health scan error: {error}; retrying without sending an evaluation failure alert')
                if args.once:
                    return 1
            time.sleep(args.interval)


def launch_background(args):
    # This must run on the host: the sandbox cannot see host /proc or tmux.
    controller = process_info(args.controller_pid)
    if controller is None or not any('run_parallel_video_evaluation.py' in arg or
            'run_token_reduction_video_retry.py' in arg for arg in controller['argv']):
        raise RuntimeError(f'Controller PID {args.controller_pid} is not visible/alive on this host')
    directory = args.root.resolve() / 'health_monitor'
    directory.mkdir(exist_ok=True)
    log_file = (args.log_file or directory / f'controller_{args.controller_pid}.log').resolve()
    state_file = (args.state or directory / f'controller_{args.controller_pid}.json').resolve()
    child = [sys.executable, str(Path(__file__).resolve()), '--root', str(args.root.resolve()),
        '--controller-pid', str(args.controller_pid), '--topic', args.topic, '--ntfy-url', args.ntfy_url,
        '--interval', str(args.interval), '--grace-seconds', str(args.grace_seconds),
        '--state', str(state_file), '--log-file', str(log_file)]
    if args.dry_run:
        child.append('--dry-run')
    if args.once:
        raise RuntimeError('--once cannot be combined with --tmux-session')
    subprocess.run(['tmux', 'new-session', '-d', '-s', args.tmux_session,
        '-c', str(Path(__file__).resolve().parents[1]), *child], check=True)
    pane_pid = int(subprocess.check_output(['tmux', 'display-message', '-p', '-t',
        args.tmux_session, '#{pane_pid}'], text=True).strip())
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        try:
            state = read_json(state_file)
            if state.get('watcher_pid') == pane_pid and process_info(pane_pid):
                log(f'Started tmux session {args.tmux_session}; watcher PID={pane_pid}; '
                    f'controller PID={args.controller_pid}; monitored attempts={len(state["attempts"])}; '
                    f'topic={args.topic}; log={log_file}')
                return 0
        except (OSError, ValueError):
            pass
        time.sleep(.25)
    raise RuntimeError(f'Watcher did not initialize; inspect {log_file}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--controller-pid', type=int, required=True)
    parser.add_argument('--topic', default='fyp-process-health')
    parser.add_argument('--ntfy-url', default='https://ntfy.sh')
    parser.add_argument('--interval', type=int, default=60)
    parser.add_argument('--grace-seconds', type=int, default=120,
                        help='Grace for disappeared workers/controller; explicit failed exits alert immediately')
    parser.add_argument('--state', type=Path)
    parser.add_argument('--log-file', type=Path)
    parser.add_argument('--tmux-session', help='Launch detached on the host in this named tmux session')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    if args.interval <= 0 or args.grace_seconds < 0 or args.controller_pid <= 0 or not args.topic:
        parser.error('Invalid interval, grace period, controller PID or topic')
    def stop(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    try:
        if args.tmux_session:
            return launch_background(args)
        if args.log_file:
            args.log_file.parent.mkdir(parents=True, exist_ok=True)
            with args.log_file.open('a', buffering=1) as stream, redirect_stdout(stream), redirect_stderr(stream):
                return run(args)
        return run(args)
    except KeyboardInterrupt:
        log('Watcher stopped; evaluations are unaffected.')
        return 0
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        log(f'Watcher startup failed: {error}')
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
