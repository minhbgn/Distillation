"""CPU input pilot for the paired LightCompress and GRACE video workload."""
import argparse
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import re
import resource
import threading
import time

from . import design as d
from .design import c, digest, lc, require, analysis
from .pipeline import paired


@contextmanager
def limits(guards, started):
    """Monitor the isolated CLI process even inside a slow decoder call."""
    done = threading.Event()

    def watch():
        while not done.wait(1):
            try:
                require(time.monotonic()-started < d.LIMIT, 'Time limit')
                require(peak() <= 96*analysis.GIB, 'Host limit')
                require(guards.runner.memory() > 4*analysis.GIB, 'Insufficient headroom')
            except Exception as exc:
                # The private directory remains incomplete. A blocked C decoder
                # cannot reliably unwind through Python signal handlers.
                os.write(2, f'CPU pilot stopped: {exc}\\n'.encode())
                os._exit(124)

    monitor = threading.Thread(target=watch, daemon=True)
    monitor.start()
    try:
        yield
    finally:
        done.set()
        monitor.join()


def inputs(spec, selected):
    import torch
    from integration.exp029 import adapter
    from evaluation.protocols import video_trial as trial, postquant_video_worker as video
    from experiments.video_inference_optimization.adaptive_worker import setup

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(spec['seed'])
    require(not torch.cuda.is_available(), 'CPU-only run required')
    frozen, _ = setup()
    identity = dict(policy=c.p.digest(frozen['policy']), videos=c.p.digest(frozen['videos']),
                    bf16=c.p.digest(frozen['bf16_identity']), w8=c.p.digest(frozen['model_identity']),
                    gate=frozen['policy']['w8_gate_sha256'])
    require(identity == spec['device']['identities'] and
            frozen['environment']['packages'] == spec['device']['packages'], 'Preflight mismatch')
    rows = {}
    for suite, pair in selected.items():
        subset, _ = video.resolved_rows(suite, frozen['videos'][suite])
        rendered, _ = video.rendered_rows(suite, subset, frozen['policy'])
        for r in pair[0]['rows']:
            name = r['case']
            item = c.population()[name]
            row = rendered[item['index']]
            require(c.p.digest(row['prompt']) == item['prompt_sha256'], 'Prompt drift')
            rows[name] = row
    policy = dict(frozen['policy'], retentions=[c.RATIO], methods=[c.METHOD])
    config = adapter.cpu.CANDIDATES['threads-2']

    def producer():
        processor = trial.processor(frozen['model_paths']['released_bf16'])

        def prepare(name, stop):
            value, seconds, _ = adapter.prepare(processor, rows[name], name, policy, config, stop)
            return value, seconds
        return prepare

    def fingerprint(value):
        return digest({k: adapter.cpu.tensor_receipt(v) if torch.is_tensor(v) else v
                       for k, v in value.items()})

    return [producer() for _ in range(4)], fingerprint


def measure(mode, pair, producers, fingerprint, pause=time.sleep):
    """Pause each consumer for its recorded service duration. No model calls."""
    count, width = d.MODES[mode]
    banks = [producers[i*width:(i+1)*width] for i in range(count)]
    held = [[], []]
    names = [r['case'] for r in pair[0]['rows']]

    def consumer(index):
        def consume(name, value, seconds, wait):
            items = held[index]
            r = pair[index]['rows'][len(items)]
            require(r['case'] == name, 'Out of order')
            items.append((value, seconds, wait))
            pause(d.service(r))
        return consume

    cpu = time.process_time()
    start = time.monotonic()
    paired(names, banks, [consumer(0), consumer(1)])
    elapsed = time.monotonic()-start
    cpu = time.process_time()-cpu
    # Hold exactly one bounded window. Hash each distinct output after both clocks stop.
    streams = []
    for j, items in enumerate(held):
        stream = []
        for i, ((value, seconds, wait), row) in enumerate(zip(items, pair[j]['rows'], strict=True)):
            if count == 1 and j == 1:
                require(value is held[0][i][0], 'Shared consumer received a different input')
                receipt = streams[0][i]['input']
            else:
                receipt = fingerprint(value)
            require(receipt == row['input'], f"Input drift on {row['case']}")
            stream.append(dict(case=row['case'], input=receipt, prep=seconds, wait=wait))
        streams.append(stream)
    return dict(mode=mode, seconds=elapsed, cpu=cpu, streams=streams)


def summary(plan, selected, result):
    analysis.fields(result, 'plan commits cpu_model slots peak elapsed windows')
    require(result['plan'] == digest(plan) and result['slots'] == 12
            and lc.identity(result['cpu_model']), 'Plan or CPU mismatch')
    commits = result['commits']
    analysis.fields(commits, 'Distillation GRACE LLMC')
    require(all(re.fullmatch('[0-9a-f]{40}', v) for v in commits.values()) and
            all(commits[k] == v for k, v in plan['pins'].items()), 'Wrong source pins')
    require(type(result['peak']) is int and 0 < result['peak'] <= 96*analysis.GIB and
            analysis.number(result['elapsed']) and 0 < result['elapsed'] <= d.LIMIT, 'Resource limit')
    reports = []
    total = 0.
    for order, passes in zip(d.ORDERS, result['windows'], strict=True):
        metrics = {}
        for mode, windows in zip(order, passes, strict=True):
            seconds = cpu = wait = 0.
            for pair, w in zip(selected.values(), windows, strict=True):
                analysis.fields(w, 'mode seconds cpu streams')
                require(w['mode'] == mode and all(analysis.number(w[k]) and w[k] > 0
                        for k in ('seconds', 'cpu')), 'Invalid mode or timing')
                seconds += w['seconds']
                cpu += w['cpu']
                for original, stream in zip(pair, w['streams'], strict=True):
                    duration = 0.
                    for r, row in zip(original['rows'], stream, strict=True):
                        analysis.fields(row, 'case input prep wait')
                        require((row['case'], row['input']) == (r['case'], r['input'])
                                and analysis.number(row['wait']) and analysis.number(row['prep'])
                                and 0 < row['prep'] <= w['seconds'], 'Input or preparation mismatch')
                        duration += row['wait'] + d.service(r)
                        wait += row['wait']
                    require(duration <= w['seconds']+.001, 'Impossible consumer duration')
                if mode == 'shared':
                    require(w['streams'][0] == w['streams'][1], 'Shared receipt mismatch')
            total += seconds
            metrics[mode] = dict(seconds=seconds, cpu=cpu, mean_stream_wait=wait/2)
        for m in metrics.values():
            m['ratio'] = metrics['base']['seconds']/m['seconds']
        reports.append(metrics)
    require(total <= result['elapsed'], 'Impossible total duration')
    return reports


def verify(path, plan, selected):
    record = lc.read(path)
    analysis.fields(record, 'result sha256')
    require(digest(record['result']) == record['sha256'], 'Damaged evidence')
    return summary(plan, selected, record['result'])


def pilot(args, plan, spec, selected):
    from integration.exp029.run import checkouts, guards
    require(args.digest == digest(plan), 'Review preview digest')
    os.umask(0o077)
    root = c.p.audit.safe(d.HERE, Path('outputs')/c.p.audit.component(args.name))
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    os.environ['TMPDIR'] = str(root)
    os.environ.setdefault('BASE_MODEL_DIR', str(c.GRACE/'models/Qwen3-VL-2B-GRACE-BF16'))
    os.environ.setdefault('QAT_W8_MODEL_DIR', str(c.GRACE/'models/Qwen3-VL-2B-LoRA-QAT-W8A16'))
    import tempfile
    tempfile.tempdir = str(root)
    started = time.monotonic()
    with open(f'/tmp/grace-video-trial-{os.getuid()}.lock', 'a') as lock, limits(guards, started):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cpus = sorted(os.sched_getaffinity(0))[:12]
        require(len(cpus) == 12, 'Need 12 assigned CPU slots')
        os.sched_setaffinity(0, cpus)
        model = next(line for line in Path('/proc/cpuinfo').read_text().splitlines()
                     if line.startswith('model name'))
        guards.admission(48)
        commits = checkouts(spec)
        producers, fingerprint = inputs(spec, selected)
        results = []
        for order in d.ORDERS:
            passes = []
            for mode in order:
                windows = []
                for suite, pair in selected.items():
                    print('CPU pilot', len(results)+1, mode, suite, flush=True)
                    window = measure(mode, pair, producers, fingerprint)
                    lc.write(root/f'{len(results)}-{mode}-{suite}.json', window)
                    windows.append(window)
                passes.append(windows)
            results.append(passes)
        require(commits == checkouts(spec), 'Source drift')
        data = dict(plan=digest(plan), commits=commits, cpu_model=digest(model), slots=len(cpus),
                    peak=peak(), elapsed=time.monotonic()-started, windows=results)
        summary(plan, selected, data)
        path = root/'result.json'
        lc.write(path, dict(result=data, sha256=digest(data)))
        print(path)
        return verify(path, plan, selected)


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def main():
    os.environ.update(CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1',
                      TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='1',
                      OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='action', required=True)
    sub.add_parser('preview')
    sub.add_parser('verify').add_argument('path', type=Path)
    cmd = sub.add_parser('pilot')
    cmd.add_argument('--name', required=True)
    cmd.add_argument('--digest', required=True)
    args = cli.parse_args()
    plan, spec, selected, rounds = d.load()
    print('CPU input pilot only. No inference or scoring.', flush=True)
    if args.action == 'preview':
        d.replay(rounds)
        print({s: len(names) for s, names in plan['windows'].items()})
        print('Plan digest', digest(plan))
        return
    reports = verify(args.path, plan, selected) if args.action == 'verify' else pilot(args, plan, spec, selected)
    for i, report in enumerate(reports, 1):
        for mode, m in report.items():
            print(f"Order {i} {mode}: {m['seconds']:.2f} s, {m['ratio']:.3f}x, "
                  f"process CPU {m['cpu']:.2f} s, mean stream wait {m['mean_stream_wait']:.2f} s")
        print(f"Shared vs parallel: {report['parallel']['seconds']/report['shared']['seconds']:.3f}x")


if __name__ == '__main__':
    main()
