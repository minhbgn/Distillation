"""One isolated process, one fresh deployment and synchronized suite windows."""
from contextlib import nullcontext
import os
from threading import Event
from time import monotonic, process_time

from . import adapter as r5
from .contract import (CASES, GRACE, METHOD, PACK, PROBES, RATIO, SUITES, population, digest,
                       lc, p, require, sha)
from evaluation.protocols import video_pipeline
from evaluation.protocols.video_trial_inputs import ordered, tensor_receipt
from experiments.video_inference_optimization import adaptive


def install(model, folder):
    """Verify signed codes, both norm folds and the exact ordered retained D pack."""
    from safetensors.torch import load_file
    from integration.exp025v import q3_calibration, v3_backend
    from experiments.native_ptq import calibration
    layers = v3_backend.projections(model)
    groups = list(calibration.groups(model))
    hashes, packed = [], []
    for i in range(28):
        path = folder/f'output-{i}.safetensors'
        hashes.append(sha(path))
        out = load_file(str(path))
        norms = [g[0] for g in groups[2*i:2*i+2]]
        modules = layers[7*i:7*i+7]
        q3_calibration.validate_block(norms, modules, out)
        for j, norm in enumerate(norms):
            norm.weight.copy_(out[f'n{j}'])
        for j, m in enumerate(modules):
            packed.append((out[f'q{j}'], out[f's{j}'], None if m.bias is None else m.bias.detach().cpu()))
    require(digest(hashes) == PACK and len(groups) == 56, 'Wrong D pack')
    return v3_backend.install_toolkit(model, packed)


def binding(model, audit, arm, spec, reference=None):
    from integration.exp025v import v3_backend
    from experiments.packed_w8_speed import backend
    if arm == 'B':
        return v3_backend.bind(model, {}, 'llmc_cutlass', reference or 'shared')
    if arm == 'C' and not reference:
        return backend.optimized(model, audit, spec['winners'], backend.PRECISION)
    return nullcontext()


def measured_decode(worker, arm, queries, features, policy, execution, limit, name, fixed):
    model, audit = worker[:2]
    queries.clear()
    if arm == 'B':
        audit.clear()
    before = {k: audit[k] for k in ('fused_calls', 'optimized_calls')} if arm == 'C' else {}
    ids, trace = r5.decode(model, features, policy, execution, limit, fixed)
    steps = ids.numel()
    receipt = r5.work(trace, name, steps)
    counts = dict(audit) if arm == 'B' else {k: audit[k]-v for k, v in before.items()}
    if arm == 'B':
        from experiments.packed_w8_speed.backend import projections
        require(all(m.inputs.index == 0 for m in projections(model)), 'Unfinished activation group')
    lengths = [v+receipt['text'] for v in receipt['layers']]
    receipt['calls'] = r5.dispatch(arm, lengths, receipt['raters'], steps, (queries, counts))
    return ids, trace, receipt


def gate(worker, arm, spec, policy, execution, name, inputs):
    """Compare host reference, optimized r5, and dense versus no-op on the same features."""
    import torch
    from evaluation.tests.check_video_fastv_w8 import capture_logits
    from evaluation.protocols.video_memory_runtime import host_features
    from evaluation.protocols.video_reducers import video_generate
    from evaluation.protocols.video_trial_runtime import dense
    model, audit = worker[:2]
    limit = spec['device']['limit']
    torch.cuda.reset_peak_memory_stats()
    features, _, _ = r5.encode(model, inputs, execution, 2)
    mode = 'oracle' if name == PROBES[0] else 'independent'
    with binding(model, audit, arm, spec, mode), capture_logits(model) as ref:
        expected, control = video_generate(model, host_features(features), METHOD, 2, set(), policy['feature_reduction'],
            fixed=True, retention=RATIO, groups=inputs['_video_adaptation']['temporal_groups'], memory_limit_bytes=limit)
    with binding(model, audit, arm, spec), r5.query_dispatch(model, arm) as queries:
        with capture_logits(model) as actual:
            ids, trace, receipt = measured_decode(worker, arm, queries, features, policy, execution, limit, name, 2)
        require(torch.equal(expected, ids) and control['selection_events'] == trace['selection_events']
                and control['cache_lengths_by_step'] == trace['cache_lengths_by_step'], 'r5 reference drift')
        with capture_logits(model) as full:
            baseline, dense_trace = dense(model, features, 2, set(), True, execution)
        with capture_logits(model) as noop:
            observed, plain = r5.decode(model, features, policy, execution, limit, 2, ratio=1.)
        require(torch.equal(baseline, observed) and plain['selection_calls'] == 0
                and plain['cache_lengths_by_step'] == dense_trace['cache_lengths_by_step'], 'No-op drift')
    require(len(ref) == len(actual) == len(full) == len(noop) == 2, 'Missing gate logits')
    errors = []
    for x, y in zip(ref+full, actual+noop, strict=True):
        torch.testing.assert_close(x, y, rtol=0., atol=0.)
        errors.append((x.float()-y.float()).abs().max().item())
    peak = torch.cuda.max_memory_allocated()
    require(peak <= limit, 'Gate memory exceeded')
    return dict(case=name, peak=peak, errors=errors, lineage=receipt['lineage'],
                calls=receipt['calls'], cache=receipt['cache'])


def window(worker, arm, queries, prepare, names, fixed, policy, execution, limit, barrier):
    import torch
    model, _, processor, _ = worker
    rows, first, pending = [], [], []
    require(len({population()[n]['suite'] for n in names}) == 1, 'Mixed lookahead queue')

    def ttft(module, args, output):
        require(torch.isfinite(output).all(), 'Nonfinite logits')
        if not first:
            output.argmax(-1).item()
            first.append(monotonic())

    def consume(i, name, mode, value, wait):
        nonlocal start
        inputs, cpu, _ = value
        pending.append(inputs)
        features, vision, staging = r5.encode(model, inputs.to('cuda:0'), execution, fixed or 256)
        ids, trace, row = measured_decode(worker, arm, queries, features, policy, execution, limit, name, fixed)
        tokens = ids[0].tolist()
        processor.tokenizer.decode(ids[0], skip_special_tokens=True)
        end = monotonic()
        peak = torch.cuda.max_memory_allocated()
        require(0 < peak <= limit, 'Request memory exceeded')
        rows.append(dict(row, case=name, output=digest(tokens), steps=len(tokens),
                         stop=r5.stop_reason(tokens, fixed), peak=peak, reserved=torch.cuda.max_memory_reserved(),
                         wait=wait, cpu=cpu, request=end-start, ttft=first.pop()-start,
                         vision=vision, staging=staging, prefill=trace['prefill_seconds'],
                         selector=trace['selector_seconds'], decode=trace['decode_seconds']))
        torch.cuda.reset_peak_memory_stats()
        start = monotonic()

    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    with model.lm_head.register_forward_hook(ttft):
        if barrier is not None:
            barrier.wait()
        cpu_start = process_time()
        begin = start = monotonic()
        ordered(names, prepare, consume, ahead=True)
        torch.cuda.synchronize()
        seconds = monotonic()-begin
    cpu_seconds = process_time()-cpu_start
    # Hold bounded CPU inputs until the suite clock stops. Never charge hashing to throughput.
    for row, inputs in zip(rows, pending, strict=True):
        row['input'] = digest({k: tensor_receipt(v) if torch.is_tensor(v) else v for k, v in inputs.items()})
    return dict(start=begin, seconds=seconds, cpu_seconds=cpu_seconds, fixed=fixed, rows=rows)


def measure(root, args, spec, gpu, arm, uuid, barrier, deadline, number, offset):
    import torch
    from integration.exp025v import v3_backend
    from evaluation.tests.check_fastv_w8 import environment
    from experiments.native_ptq.worker import Study
    from experiments.video_inference_optimization.adaptive_worker import setup

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_grad_enabled(False)
    torch.manual_seed(spec['seed'])
    device = spec['device']
    env = environment()
    env['capability'] = list(env['capability'])
    total, limit = device['total'], device['limit']
    require(torch.cuda.device_count() == 1 and torch.cuda.get_device_properties(0).total_memory == total
            and env == device['environment'], 'GPU or inference environment drift')
    torch.cuda.set_per_process_memory_fraction(limit/total, 0)
    op = device['operators']
    require(v3_backend.extension(args.binary, op['binary'])[1] == op, 'Native operator drift')
    pipeline = video_pipeline.restore(spec['pipeline'])
    cpu, execution, ahead = adaptive.split(pipeline.execution)
    require(ahead and execution.features_device and execution.chunk == 512, 'Pipeline drift')
    # Validate Q2's frozen preflight verbatim before deriving this separate run policy.
    from evaluation.protocols.postquant_video_worker import resolved_rows, rendered_rows
    frozen, _ = setup()
    requests = {}
    for suite, count in SUITES.items():
        selected, _ = resolved_rows(suite, frozen['videos'][suite])
        rendered, _ = rendered_rows(suite, selected, frozen['policy'])
        require(len(rendered) == count, 'Missing development inputs')
        for case, control in population().items():
            if control['suite'] == suite:
                row = rendered[control['index']]
                require(p.digest(row['prompt']) == control['prompt_sha256'], 'Prompt drift')
                requests[case] = row
    identities = dict(policy=p.digest(frozen['policy']), videos=p.digest(frozen['videos']),
                      bf16=p.digest(frozen['bf16_identity']), w8=p.digest(frozen['model_identity']),
                      gate=frozen['policy']['w8_gate_sha256'])
    require(identities == device['identities'] and frozen['environment']['packages'] == device['packages'],
            'Q2 control or package drift')
    policy = dict(frozen['policy'], retentions=[RATIO], methods=[METHOD])
    require(dict(policy['feature_reduction'][METHOD], method=METHOD, retention=RATIO) == spec['selector'],
            'Selector mismatch')
    study = Study(root, dict(frozen, policy=policy, retention=RATIO), requests, limit)
    start = monotonic()
    study.load('fast' if arm == 'C' else 'bf16')
    model, audit, proc, producer = study.worker
    require(model.generation_config.eos_token_id == spec['eos'], 'Wrong EOS')
    if arm == 'B':
        audit = install(model, args.packs)
    if arm == 'C':
        require(audit['integer_storage'] == 'int8' and audit['activation_dtype'] == 'BF16 only'
                and audit['exact_export_reconstruction'] and audit['converted_modules'] == 196,
                'Expected learned packed W8A16')
    worker = model, audit, proc, producer
    torch.cuda.synchronize()
    load = monotonic()-start

    def prepare(i, name, stop, witness=False):
        return r5.prepare(producer, requests[name], name, policy, cpu, stop,
                          spec['inputs'][name] if witness else None)

    witnesses, checks = {}, []
    for name in CASES:
        print('Checking', name, flush=True)
        inputs, _, witnesses[name] = prepare(0, name, Event(), True)
        if name in PROBES:
            checks.append(gate(worker, arm, spec, policy, execution, name, inputs.to('cuda:0')))
        del inputs
    windows = spec['windows'][number//2]
    with binding(model, audit, arm, spec), r5.query_dispatch(model, arm) as queries:
        def run(names, fixed, sync):
            return window(worker, arm, queries, prepare, names, fixed, policy, execution, limit, sync)
        warm = run([PROBES[0]], 2, None)
        remaining = sum(len(names) for names, _ in windows[offset:])
        if remaining*warm['seconds'] >= deadline-monotonic():
            raise TimeoutError('Insufficient time even at short warmup rate')
        header = dict(gpu=gpu, uuid=p.digest(uuid), arm=arm, load=load, inputs=witnesses,
                      checks=checks, warmup=warm['seconds'])
        lc.write(root/'header.json', header)
        for i in range(offset, len(windows)):
            names, fixed = windows[i]
            result = run(names, fixed, barrier)
            print(i, names[0], fixed, result['seconds'], flush=True)
            path = root/f'window-{i}.json'
            lc.write(path.with_suffix('.part'), result)
            os.link(path.with_suffix('.part'), path)


def worker(root, args, spec, gpu, arm, uuid, cpus, barrier, deadline, number, offset, parent):
    import ctypes
    import signal
    # Linux parent-death guard also covers a hard-killed supervisor.
    require(ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) == 0
            and os.getppid() == parent, 'Missing supervisor')
    os.setsid()
    os.umask(0o077)
    with (root/'worker.log').open('xb') as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
    os.sched_setaffinity(0, cpus)
    for key in ('RANK', 'WORLD_SIZE', 'LOCAL_RANK', 'PYTORCH_ALLOC_CONF'):
        os.environ.pop(key, None)
    os.environ.update(CUDA_VISIBLE_DEVICES=uuid, CUDA_DEVICE_ORDER='PCI_BUS_ID',
                      TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                      HF_DATASETS_OFFLINE='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                      TMPDIR=str(root), PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
                      TRITON_CACHE_DIR=str(root/'triton'), CUDA_CACHE_PATH=str(root/'cuda-cache'))
    os.environ.setdefault('BASE_MODEL_DIR', str(GRACE/'models/Qwen3-VL-2B-GRACE-BF16'))
    os.environ.setdefault('QAT_W8_MODEL_DIR', str(GRACE/'models/Qwen3-VL-2B-LoRA-QAT-W8A16'))
    try:
        measure(root, args, spec, gpu, arm, uuid, barrier, deadline, number, offset)
    except TimeoutError:
        (root/'timeout').touch()
        raise
