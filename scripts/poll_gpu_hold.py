#!/usr/bin/env python3
"""Poll, reserve idle GPUs with dummy VRAM for ten minutes, then exit.

Run with a CUDA-enabled PyTorch Python, for example:
  /home/air/miniconda3/envs/grace/bin/python scripts/poll_gpu_hold.py
  /home/air/miniconda3/envs/grace/bin/python scripts/poll_gpu_hold.py --count 2

Only running this file starts polling. No daemon, restart, or training handoff.
GPU indices use nvidia-smi order; the display adapter (3) is excluded.
Memory reservation is best effort, not a scheduler lock against other programs.
"""

import argparse
from contextlib import ExitStack
import fcntl
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from watch_gpu_ntfy import log, query, scan

MIB = 1024**2


def positive(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be a finite positive number")
    return number


def parser():
    result = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    result.add_argument('--gpus', type=int, nargs='+', default=[0, 1, 2, 4])
    result.add_argument('--count', type=int, default=1, help='Number to hold together (default: 1)')
    result.add_argument('--interval', type=positive, default=10, help='Polling interval in seconds')
    result.add_argument('--hold-seconds', type=positive, default=600)
    result.add_argument('--max-used-mib', type=int, default=500)
    result.add_argument('--spare-mib', type=int, default=512,
                        help='VRAM left unallocated on each GPU (default: 512 MiB)')
    result.add_argument('--dry-run', action='store_true', help='Scan once; never allocate or wait')
    result.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    return result


def uuid_map(indices):
    devices = {int(row[0]): row[1].strip()
               for row in query(['--query-gpu=index,uuid']) if row}
    return [devices[index] for index in indices]


def worker(args):
    # Check again before CUDA creates our own compute processes. A busy GPU is
    # never accepted just because it has enough memory left for an allocation.
    if scan(args.gpus, args.max_used_mib) != args.gpus:
        log('A selected GPU became busy; returning to polling.')
        return 75
    import torch

    allocations = []
    try:
        if torch.cuda.device_count() != len(args.gpus):
            raise RuntimeError('CUDA visible device count does not match selected GPUs')
        for device in range(len(args.gpus)):
            with torch.cuda.device(device):
                free, _ = torch.cuda.mem_get_info()
                remaining = free - args.spare_mib * MIB
                if remaining <= 0:
                    raise RuntimeError('Insufficient free VRAM')
                while remaining:
                    size = min(remaining, 256 * MIB)
                    allocations.append(torch.empty(size, dtype=torch.uint8, device=device))
                    remaining -= size
                torch.cuda.synchronize(device)
        log(f'Holding GPUs {args.gpus} for {args.hold_seconds:g}s; PID={os.getpid()}. '
            'No compute loop. Ctrl-C releases early.')
        deadline = time.monotonic() + args.hold_seconds
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(remaining, 1))
        return 0
    except torch.cuda.OutOfMemoryError:
        log('Allocation lost a race for VRAM; releasing and returning to polling.')
        return 75
    finally:
        allocations.clear()
        # Worker exit destroys CUDA contexts and returns all memory to the driver.


def reserve(args, selected):
    uuids = uuid_map(selected)
    with ExitStack() as locks:
        for uuid in sorted(uuids):
            # Cooperating invocations by this login cannot reserve the same GPU.
            path = Path('/tmp') / f'poll-gpu-hold-{os.getuid()}-{uuid}.lock'
            handle = locks.enter_context(path.open('a'))
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return 75
        command = [sys.executable, str(Path(__file__).resolve()), '--worker',
                   '--gpus', *map(str, selected), '--hold-seconds', str(args.hold_seconds),
                   '--max-used-mib', str(args.max_used_mib), '--spare-mib', str(args.spare_mib)]
        env = dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID',
                   CUDA_VISIBLE_DEVICES=','.join(uuids))
        # Disable allocator pools that can expand reservations beyond our budget.
        env.pop('PYTORCH_CUDA_ALLOC_CONF', None)
        env.pop('PYTORCH_ALLOC_CONF', None)
        child = subprocess.Popen(command, env=env)
        try:
            return child.wait()
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    if (not args.gpus or len(set(args.gpus)) != len(args.gpus)
            or min(args.gpus) < 0 or 3 in args.gpus
            or not 1 <= args.count <= len(args.gpus)
            or args.max_used_mib < 0 or args.spare_mib < 1):
        cli.error('Invalid GPU list/count or memory setting; display GPU 3 is excluded')
    # Convert TERM into normal unwinding so the parent always reaps its worker.
    def stop(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    try:
        if args.worker:
            return worker(args)
        if not args.dry_run:
            # Fail immediately on a wrong Python environment instead of polling forever.
            import torch
            if torch.version.cuda is None:
                raise RuntimeError('This Python needs a CUDA-enabled PyTorch installation')
        log(f'Polling GPUs {args.gpus} every {args.interval:g}s for {args.count} free; '
            f'hold={args.hold_seconds:g}s, then exit.')
        while True:
            free = scan(args.gpus, args.max_used_mib)
            log(f'Free GPUs: {free}')
            if args.dry_run:
                return 0
            if len(free) >= args.count:
                result = reserve(args, free[:args.count])
                if result == 0:
                    log('Released GPUs. Finished; invoke this file again to restart polling.')
                    return 0
                if result != 75:
                    raise RuntimeError(f'GPU holder exited with status {result}')
            time.sleep(args.interval)
    except KeyboardInterrupt:
        log('Stopped; GPU allocations released on worker exit.')
        return 130
    except (RuntimeError, ValueError, KeyError, OSError, ImportError,
            subprocess.SubprocessError) as error:
        log(f'Error: {error}')
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
