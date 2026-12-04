#!/usr/bin/env python3
"""Watch this server's GPUs and publish availability transitions to ntfy.

Run in tmux: python3 scripts/watch_gpu_ntfy.py
Preview once without sending: python3 scripts/watch_gpu_ntfy.py --once --dry-run

Defaults: GPUs 0,1,2,4; at least two free; scan immediately then every 300s.
Free means no reported compute process and at most 500 MiB of used memory.
The first successful scan always sends the current status. Later scans send only when the
available/unavailable boolean changes, not when individual GPU IDs change.
Restarting the script begins a new monitoring session with a fresh initial scan.
Uses only Python's standard library and nvidia-smi; it does not reserve GPUs.
"""

import argparse
import csv
from datetime import datetime
import io
import os
import shutil
import socket
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request


def log(message):
    print(f"[{datetime.now().astimezone().isoformat(timespec='seconds')}] {message}",
          flush=True)


def query(arguments):
    result = subprocess.run(
        ["nvidia-smi", *arguments, "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=30,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip()
                           or f"nvidia-smi exited with {result.returncode}")
    return list(csv.reader(io.StringIO(result.stdout), skipinitialspace=True))


def scan(gpu_ids, max_used_mib):
    devices = query(["--query-gpu=index,uuid,memory.used"])
    processes = query(["--query-compute-apps=gpu_uuid"])
    busy = set()
    for row in processes:
        if not row:
            continue
        if len(row) != 1 or not row[0].strip().startswith("GPU-"):
            raise RuntimeError(f"Unrecognized compute-process row: {row!r}")
        busy.add(row[0].strip())

    selected = {}
    for row in devices:
        if not row:
            continue
        if len(row) != 3:
            raise RuntimeError(f"Unrecognized GPU row: {row!r}")
        index, uuid, memory = (field.strip() for field in row)
        index = int(index)
        if index in gpu_ids:
            used = int(memory)  # N/A and other invalid values fail the scan.
            if used < 0 or not uuid.startswith("GPU-") or index in selected:
                raise RuntimeError(f"Invalid GPU data: {row!r}")
            selected[index] = uuid not in busy and used <= max_used_mib
    missing = set(gpu_ids) - selected.keys()
    if missing:
        raise RuntimeError(f"Requested GPU indices missing: {sorted(missing)}")
    return [index for index in gpu_ids if selected[index]]


def publish(args, available, free):
    status = "AVAILABLE" if available else "UNAVAILABLE"
    message = (
        f"{socket.gethostname()}: {status}\n"
        f"{len(free)}/{len(args.gpus)} monitored GPUs free; "
        f"need at least {args.min_free}.\n"
        f"Free GPU indices: {', '.join(map(str, free)) or 'none'}\n"
        f"Checked: {datetime.now().astimezone().isoformat(timespec='seconds')}"
    )
    if args.dry_run:
        log(f"Would notify:\n{message}")
        return
    headers = {
        "Title": f"GPU server {status}",
        "Tags": "white_check_mark" if available else "no_entry",
        "Content-Type": "text/plain; charset=utf-8",
    }
    if os.environ.get("NTFY_TOKEN"):
        headers["Authorization"] = f"Bearer {os.environ['NTFY_TOKEN']}"
    url = args.ntfy_url.rstrip("/") + "/" + urllib.parse.quote(args.topic, safe="")
    request = urllib.request.Request(
        url, data=message.encode("utf-8"), headers=headers, method="POST",
    )
    with urllib.request.urlopen(request, timeout=20) as response:
        if not 200 <= response.status < 300:
            raise RuntimeError(f"ntfy returned HTTP {response.status}")
        response.read()
    log(f"Notification sent: {status}")


def check(args, previous):
    free = scan(args.gpus, args.max_used_mib)
    available = len(free) >= args.min_free
    log(f"{'AVAILABLE' if available else 'UNAVAILABLE'}: "
        f"{len(free)}/{len(args.gpus)} free; indices={free}")
    if previous is None or available != previous:
        publish(args, available, free)
    # Commit the state only after a required notification succeeds.
    return available


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--topic", default="fyp-gpu-free")
    parser.add_argument("--ntfy-url", default="https://ntfy.sh")
    parser.add_argument("--interval", type=int, default=300, help="Seconds between scans")
    parser.add_argument("--gpus", type=int, nargs="+", default=[0, 1, 2, 4])
    parser.add_argument("--min-free", type=int, default=2)
    parser.add_argument("--max-used-mib", type=int, default=500,
                        help="Maximum used memory for a GPU to count as free")
    parser.add_argument("--dry-run", action="store_true", help="Print alerts without sending")
    parser.add_argument("--once", action="store_true", help="Check once and exit")
    args = parser.parse_args()
    if (args.interval <= 0 or args.max_used_mib < 0
            or not 1 <= args.min_free <= len(args.gpus)
            or len(set(args.gpus)) != len(args.gpus) or min(args.gpus) < 0
            or not args.topic):
        parser.error("Invalid interval, memory threshold, GPU list, minimum count, or topic")
    if not shutil.which("nvidia-smi"):
        parser.error("nvidia-smi is missing; run this script on the GPU server")

    log(f"Watching GPUs {args.gpus}; available when >= {args.min_free} are free; "
        f"interval={args.interval}s; topic={args.topic}; dry_run={args.dry_run}")
    previous = None
    try:
        while True:
            try:
                previous = check(args, previous)
            except (RuntimeError, ValueError, OSError, subprocess.SubprocessError,
                    urllib.error.URLError) as error:
                log(f"Check or notification failed: {error}. "
                    "Keeping last known status; retrying next scan.")
                if args.once:
                    return 1
            if args.once:
                return 0
            time.sleep(args.interval)
    except KeyboardInterrupt:
        log("Watcher stopped.")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
