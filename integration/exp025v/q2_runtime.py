"""Q2-only supervisor. Keep the source-bound V3 worker, contracts and replay intact."""
from contextlib import ExitStack
import fcntl
import math
import multiprocessing
import os
from pathlib import Path
import select
import signal
import sys
import tempfile
import time

from . import nextqa, v3, v3_quality
from .v3 import guards, publish, runner
from .v3_contract import SUITES, lc, p, require, sha, t


def scoring_deadline(started, at, now):
    require(started <= at <= now and at < started + 3*3600, 'Late or invalid E transition')
    return at + 48*3600


def fits(hours, seconds):
    return math.isfinite(hours) and 0 < hours*3600 < seconds


def worker(root, *args):
    # The original worker calls evaluate only after validating both orders and selecting winners.
    original = v3_quality.evaluate

    def timed_evaluate(*params):
        publish(root/'quality-start.json', dict(at=time.monotonic()))
        return original(*params)

    v3_quality.evaluate = timed_evaluate
    try:
        v3.worker(root, *args)
    finally:
        v3_quality.evaluate = original


# Adapted from v3.supervise. Retain its ownership locks, memory guards, process
# groups and cancellation. Rearm the parent alarm only on the worker's E marker.
def check_plan(spec):
    require(spec['phase']=='de' and spec['scoring'] and spec['minutes']==3060 and
            spec['review']['quality']=='development' and spec['review']['pooled_pp']==1 and
            spec['review']['priority_pp']==dict.fromkeys(SUITES,3), 'Unexpected Q2 plan')


def supervise(root,args,spec,deadline,status):
    check_plan(spec)
    started = deadline - 51*3600
    deadline = started + 3*3600
    status.update(d_minutes=180, e_minutes=2880, e_start_seconds=None,
                  budget_source=sha(Path(__file__)))
    gpu = str(args.gpu)
    with ExitStack() as stack:
        stopped = []
        for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
            previous = signal.signal(sig,lambda number,frame:stopped.append(number))
            stack.callback(signal.signal,sig,previous)
        lock = stack.enter_context(open(f'/tmp/grace-video-trial-{os.getuid()}.lock','a'))
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cpus = sorted(os.sched_getaffinity(0))[:6]
        require(len(cpus)==6 and runner.memory()>52*t.GIB,'Need six cores and >52 GiB available')
        stack.enter_context(runner.gpu_lock(gpu))
        device = guards.device(gpu,runner.ensure_gpu_idle(gpu))
        scratch = stack.enter_context(tempfile.TemporaryDirectory(prefix='qwen-v3-'))
        proc = multiprocessing.get_context('spawn').Process(
            target=worker,args=(root,args,spec,cpus,device['uuid'],scratch))
        guards.check_stop(stopped,deadline)
        previous = signal.signal(signal.SIGALRM,guards.expired)
        stack.callback(signal.signal,signal.SIGALRM,previous)
        proc.start()
        prompted = False
        try:
            signal.setitimer(signal.ITIMER_REAL,max(.001,deadline-time.monotonic()))
            while proc.is_alive():
                guards.check_stop(stopped,deadline)
                if status['e_start_seconds'] is None and (root/'quality-start.json').exists():
                    marker = lc.read(root/'quality-start.json')
                    deadline = scoring_deadline(started, marker['at'], time.monotonic())
                    status['e_start_seconds'] = marker['at'] - started
                    signal.setitimer(signal.ITIMER_REAL,max(.001,deadline-time.monotonic()))
                    print('Qualified. Starting 48-hour scoring budget including pilot and review.',flush=True)
                require(runner.memory()>4*t.GIB,'Host memory pressure')
                try:
                    lines = Path(f'/proc/{proc.pid}/status').read_text().splitlines()
                except FileNotFoundError:
                    proc.join(.5)
                    continue
                for line in lines:
                    if line.startswith('VmHWM:'):
                        status['host_peak'] = max(status['host_peak'],int(line.split()[1])*1024)
                require(status['host_peak']<=48*t.GIB,'Host cap exceeded')
                live = runner.gpu_state(gpu)
                require(guards.device(gpu,live)==device,'GPU changed')
                status['device_peak_sampled'] = max(status['device_peak_sampled'],runner.check_gpu(live,proc.pid))
                status['compute_samples'] += int(bool(live['processes']))
                if (root/'review.json').exists() and not (root/'continue.json').exists():
                    if not prompted:
                        require(status['e_start_seconds'] is not None, 'Pilot without scoring start')
                        forecast = lc.read(root/'review.json')['projected_hours']
                        print('Pilot projection in hours',round(forecast,2),
                              'Remaining hours',round((deadline-time.monotonic())/3600,2),flush=True)
                        print('Type DEVELOPMENT for the 850 questions, or STOP for the pilot.',flush=True)
                        prompted = True
                    if not fits(forecast,deadline-time.monotonic()):
                        print('Insufficient remaining time. Keeping the pilot.',flush=True)
                        publish(root/'continue.json',dict(approved=False))
                    elif select.select([sys.stdin],[],[],0)[0]:
                        confirm = sys.stdin.readline().strip()=='DEVELOPMENT'
                        publish(root/'continue.json',dict(approved=confirm and
                                                          fits(forecast,deadline-time.monotonic())))
                proc.join(.5)
            guards.check_stop(stopped,deadline)
            require(proc.exitcode==0 and status['compute_samples']>0,'Worker failed or GPU unseen')
            require(lc.read(root/'device.json')['gpu_uuid_hash']==p.digest(device['uuid']),'GPU mismatch')
        finally:
            signal.setitimer(signal.ITIMER_REAL,0)
            guards.cancel([proc])
            status['status'] = proc.exitcode


def main():
    # One foreground invocation, following the Q1 launcher pattern.
    original, base_plan = v3.supervise, v3.proposal

    def proposal(args):
        spec = base_plan(args)
        check_plan(spec)
        require(args.calibration.name == 'calibration.json', 'Expected the Q2 ledger')
        nextqa.read_sample(args.calibration.parent)
        print('D up to 180 min. Eligible E up to 2880 min including pilot and review.')
        return spec

    try:
        v3.proposal = proposal
        v3.supervise = supervise
        v3.main()
    finally:
        v3.proposal = base_plan
        v3.supervise = original


if __name__ == '__main__':
    main()
