"""Configurable SparseVLM B+C2+D generation using the Q2 timer and the EXP-029 private answer journal."""
import os
from threading import Event
from time import monotonic, process_time

from integration.exp029.adapter import dispatch, stop_reason, query_dispatch
from integration.exp029.contract import (CASES, GRACE, METHOD, PROBES, RATIO as OLD_RATIO, SUITES, population,
                                         digest, lc, p, require)
from integration.exp029.worker import binding, install
from integration.exp029.run import publish
from evaluation.protocols import postquant_videos, video_pipeline, video_trial
from evaluation.protocols.video_trial_inputs import ordered, tensor_receipt
from experiments.video_inference_optimization import adaptive
from integration.exp029b.protocol import history, inputs as r5_inputs, private_record
from .protocol import CHECKS, bc
from .runtime import generate, prepare as prepare_inputs


def measured(worker, arm, inputs, policy, execution, limit, name, fixed, queries, ratio):
    model, audit = worker[:2]
    queries.clear()
    if arm == 'B':
        audit.clear()
    before = {k: audit[k] for k in ('fused_calls', 'optimized_calls')} if arm == 'C' else {}
    ids, trace = generate(model, inputs, policy, execution, limit, fixed, ratio)
    counts = dict(audit) if arm == 'B' else {k: audit[k]-v for k, v in before.items()}
    if arm == 'B':
        from experiments.packed_w8_speed.backend import projections
        require(all(m.inputs.index == 0 for m in projections(model)), 'Incomplete W8A8 conversion group')
    case = population()[name]
    n, text = case['original_input_visual_tokens'], case['input_text_tokens']
    layers = trace['decoder_layer_visual_tokens']
    postquant_videos.validate_generation(METHOD, trace, n, text, ids.numel(), case['groups'], retention=ratio)
    events = trace['selection_events']
    raters = len(events[0]['rater_original_positions'])
    extra = dict(raters=raters, ranks=[e['priority_rank'] for e in events],
                 retained=[e['output_visual_tokens'] for e in events],
                 lineage=digest([trace['selected_positions'], events]), selector=trace['selector_seconds'])
    calls = dispatch(arm, [v+text for v in layers], raters, ids.numel(), (queries, counts))
    row = dict(visual=n, text=text, calls=calls, cache=digest(trace['cache_lengths_by_step']),
               kv_bytes=trace['final_kv_bytes'], model=trace['model_seconds'],
               vision=trace['vision_and_embedding_seconds'], staging=trace['staging_seconds_before_decoder'],
               prefill=trace['prefill_seconds'], decode=trace['decode_seconds'], **extra)
    return ids, row


def gate(worker, arm, spec, policy, execution, name, inputs):
    """Compare two forced tokens within each precision, outside all reported clocks."""
    import torch
    from evaluation.tests.check_video_fastv_w8 import capture_logits
    model, audit = worker[:2]
    limit = spec['device']['limit']
    torch.cuda.reset_peak_memory_stats()
    mode = 'oracle' if name == PROBES[0] else 'independent'
    ratio = spec['selector']['retention']
    with binding(model, audit, arm, spec, mode), capture_logits(model) as ref:
        expected, trace = generate(model, inputs, policy, execution, limit, 2, ratio)
    selector = query_dispatch(model, arm)
    with binding(model, audit, arm, spec), selector as queries, capture_logits(model) as actual:
        ids, row = measured(worker, arm, inputs, policy, execution, limit, name, 2, queries, ratio)
    require(row['lineage'] == digest([trace['selected_positions'], trace['selection_events']]),
            'Selection parity failure')
    detail = {k: row[k] for k in ('raters', 'ranks', 'retained', 'lineage', 'kv_bytes')}
    require(torch.equal(ids, expected) and len(ref) == len(actual) == 2
            and row['cache'] == digest(trace['cache_lengths_by_step']), 'Deployment parity failure')
    for x, y in zip(ref, actual, strict=True):
        torch.testing.assert_close(x, y, rtol=0., atol=0.)
    peak = torch.cuda.max_memory_allocated()
    require(0 < peak <= limit, 'Gate memory exceeded')
    return dict(case=name, peak=peak, errors=[(x.float()-y.float()).abs().max().item()
                for x, y in zip(ref, actual, strict=True)], calls=row['calls'], cache=row['cache'], **detail)


def input_digest(name, receipt, ratio):
    # Only normalize the two policy fields in a copy for comparison to the r5 hashes.
    a = receipt['_video_adaptation']
    require((a['requested_method'], a['requested_retention']) == (METHOD, ratio),
            'Input retention drift')
    old = dict(receipt, _video_adaptation=dict(a, requested_method=METHOD, requested_retention=OLD_RATIO))
    require(digest(old) == r5_inputs()[name], 'Processor tensor drift vs scored r5')
    return digest(dict(receipt, _video_adaptation=dict(a, requested_method='baseline', requested_retention=1.)))


def normalized_witness(meta, receipt, ratio):
    a = meta['adaptation']
    require((a['requested_method'], a['requested_retention']) == (METHOD, ratio)
            and receipt['sampling'] == p.digest(meta)
            and receipt['tensors']['_video_adaptation'] == p.digest(a), 'Wrong processor policy')
    original = dict(a, requested_method='baseline', requested_retention=1.)
    return p.digest(dict(receipt, sampling=p.digest(dict(meta, adaptation=original)),
                         tensors=dict(receipt['tensors'], _video_adaptation=p.digest(original))))


def window(worker, arm, prepare, names, fixed, policy, execution, limit, barrier, queries, ratio):
    import torch
    model, _, processor, _ = worker
    rows, first, pending, predictions = [], [], [], []
    require(len({population()[n]['suite'] for n in names}) == 1, 'Mixed lookahead queue')

    def ttft(module, args, output):
        require(torch.isfinite(output).all(), 'Nonfinite logits')
        if not first:
            output.argmax(-1).item()
            first.append(monotonic())

    def consume(i, name, mode, value, wait):
        nonlocal start
        inputs, prep, _ = value
        pending.append(inputs)
        stamp = monotonic()
        device_inputs = inputs.to('cuda:0')
        transfer = monotonic()-stamp
        ids, row = measured(worker, arm, device_inputs, policy, execution, limit, name, fixed, queries, ratio)
        stamp = monotonic()
        tokens = ids[0].tolist()
        raw = processor.tokenizer.decode(ids[0], skip_special_tokens=True)
        end = monotonic()
        peak = torch.cuda.max_memory_allocated()
        require(0 < peak <= limit, 'Request memory exceeded')
        rows.append(dict(row, case=name, output=digest(tokens), steps=len(tokens),
                         stop=stop_reason(tokens, fixed), peak=peak, reserved=torch.cuda.max_memory_reserved(),
                         wait=wait, cpu=prep['total'], prep=prep, transfer=transfer, output_text=end-stamp,
                         request=end-start, ttft=first.pop()-start))
        if fixed is None:
            predictions.append(dict(case=name, question=population()[name]['question_identity'],
                                    raw=raw, tokens=tokens))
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
        draining = monotonic()
        torch.cuda.synchronize()
        end = monotonic()
        drain, seconds = end-draining, end-begin
    cpu_seconds = process_time()-cpu_start
    # Hold bounded CPU inputs until the suite clock stops. Never charge hashing to throughput.
    for row, inputs in zip(rows, pending, strict=True):
        receipt = {k: tensor_receipt(v) if torch.is_tensor(v) else v for k, v in inputs.items()}
        row['input'] = input_digest(row['case'], receipt, ratio)
    return dict(start=begin, seconds=seconds, drain=drain, cpu_seconds=cpu_seconds, fixed=fixed, rows=rows), predictions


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
    # Q2 preflight authenticates the assets before selecting the deployment.
    from evaluation.protocols.postquant_video_worker import resolved_rows, rendered_rows
    frozen, _ = setup()
    samples = {s: frozen['video_preflight'][s]['sample_identity'] for s in SUITES}
    require(samples == {s: cell['sample'] for s, cell in history()['scores']['A_B'].items()},
            'Sample or target drift vs scored EXP-029')
    publish(root/'sample.json', samples)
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
    # setup authenticates the historical Q2 policy. Keep that receipt unchanged.
    ratio = spec['selector']['retention']
    policy = dict(frozen['policy'], retentions=[1., ratio])
    require(dict(policy['feature_reduction'][METHOD], method=METHOD, retention=ratio)
            == spec['selector'], 'Selector drift')
    study = Study(root, frozen, requests, limit)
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

    def prepare(i, name, stop, witness=False, selected_ratio=ratio):
        batch, meta, times, receipt = prepare_inputs(
            producer, requests[name], policy, cpu, stop, selected_ratio, witness=witness)
        video_trial.check_case(population()[name], meta)
        identity = normalized_witness(meta, receipt, selected_ratio) if witness else None
        require(not witness or identity == spec['inputs'][name], 'Q2 input witness mismatch')
        return batch, times, identity

    witnesses, checks = {}, []
    for name in CASES:
        print('Checking', name, flush=True)
        inputs, _, witnesses[name] = prepare(0, name, Event(), True)
        if name in PROBES:
            checks.append(gate(worker, arm, spec, policy, execution, name, inputs.to('cuda:0')))
        del inputs
    # Two forced tokens on both sides, outside natural clocks and accuracy.
    # These cases returned exactly two IDs at both historical retentions.
    pilot = []
    if number == 0 and gpu == '2':
        with binding(model, audit, arm, spec), query_dispatch(model, arm) as queries:
            for name in CHECKS:
                for value in (bc.RATIO, ratio):
                    inputs, _, _ = prepare(0, name, Event(), selected_ratio=value)
                    receipt = {k: tensor_receipt(v) if torch.is_tensor(v) else v for k, v in inputs.items()}
                    identity = input_digest(name, receipt, value)
                    torch.cuda.reset_peak_memory_stats()
                    ids, row = measured(worker, arm, inputs.to('cuda:0'), policy, execution, limit,
                                        name, 2, queries, value)
                    check = dict(row, case=name, retention=value, input=identity,
                                 output=digest(ids[0].tolist()), peak=torch.cuda.max_memory_allocated())
                    from .analysis import check_probe
                    check_probe(check, name, value, limit)
                    pilot.append(check)
                    del inputs, ids
    windows = spec['windows'][spec['half_by_gpu'][gpu]]
    selector = query_dispatch(model, arm)
    with binding(model, audit, arm, spec), selector as queries:
        def run(names, fixed, sync):
            return window(worker, arm, prepare, names, fixed, policy, execution, limit, sync, queries, ratio)
        warm, _ = run([PROBES[0]], 2, None)
        remaining = sum(len(names) for names, _ in windows[offset:])
        if remaining*warm['seconds'] >= deadline-monotonic():
            raise TimeoutError('Insufficient time even at short warmup rate')
        header = dict(gpu=gpu, uuid=p.digest(uuid), arm=arm, load=load, inputs=witnesses,
                      checks=checks, pilot=pilot, warmup=warm['seconds'])
        lc.write(root/'header.json', header)
        for i in range(offset, len(windows)):
            names, fixed = windows[i]
            result, predictions = run(names, fixed, barrier)
            # The supervisor cannot accept a window until its answers are durable.
            if fixed is None:
                record = private_record(result, predictions, args.digest, number, gpu, i)
                publish(root/f'answers-{i}.json', record)
            print(i, names[0], fixed, result['seconds'], flush=True)
            publish(root/f'window-{i}.json', result)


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
