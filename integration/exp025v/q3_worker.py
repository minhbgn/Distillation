"""One V4 worker. Torch is imported only after the supervisor assigns a device."""
from collections import Counter
from contextlib import ExitStack
import gc
import hashlib
import os
from time import perf_counter

from . import q3_analysis as a, q3_calibration as adapter
from .v3_contract import digest, lc, p, require, sha


def request(model, size, ids, length, audit, steps=a.STEPS):
    """A fresh DynamicCache, one last-position head per prefill, then actual cached steps."""
    import torch
    decoder = model.model.language_model
    cache = None
    logits = []
    audit.clear()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    for offset in range(0, length, 512):
        out = decoder(input_ids=ids[:, offset:offset+512], past_key_values=cache,
                      use_cache=True, return_dict=True)
        cache = out.past_key_values
    logits.append(model.lm_head(out.last_hidden_state[:, -1:]))
    del out
    torch.cuda.synchronize()
    split = perf_counter()
    for offset in range(length, length+steps):
        out = decoder(input_ids=ids[:, offset:offset+1], past_key_values=cache,
                      use_cache=True, return_dict=True)
        cache = out.past_key_values
        logits.append(model.lm_head(out.last_hidden_state))
        del out
    torch.cuda.synchronize()
    end = perf_counter()
    allocated, reserved = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
    require(len(cache.layers) == a.MODELS[size][0]
            and all(cache.get_seq_length(i) == length+steps
                    and all(v.dtype == torch.bfloat16 and v.is_cuda
                            and v.shape == (1, 8, length+steps, 128) for v in (layer.keys, layer.values))
                    for i, layer in enumerate(cache.layers)), 'KV precision, geometry or length drift')
    scores = torch.cat(logits, dim=1)
    require(scores.dtype == torch.bfloat16 and scores.shape == (1, steps+1, 151936)
            and torch.isfinite(scores).all(), 'Invalid logits')
    output = hashlib.sha256(scores.contiguous().view(torch.uint8).cpu().numpy()).hexdigest()
    return dict(prefill_ms=(split-start)*1000, decode_ms=(end-split)*1000, allocated=allocated,
                reserved=reserved, cache=length+steps, calls=dict(audit), output=output)


def gate(model, size, layers, audit, ids, signed, folder, quant):
    """Run the short full graph against independent integer products. Capture real projection inputs."""
    import torch
    from . import v3_backend as backend
    expected = None
    if quant:
        for layer in layers:
            layer.mode = 'oracle'
        expected = request(model, size, ids, 512, audit, 1)['output']
        for layer in layers:
            layer.mode = 'shared'
    captures = []
    with ExitStack() as stack:
        def save(module, args):
            captures.append(args[0].reshape(-1, module.in_features).contiguous())
        for layer in layers[:7]:
            stack.enter_context(layer.register_forward_pre_hook(save))
        result = request(model, size, ids, 512, audit, 1)
    require(len(captures) == 14 and result['calls'] == (a.counts(size, 512, 1) if quant else {})
            and (not quant or expected == result['output']), 'Short oracle or coverage mismatch')
    launches = {}
    for i, x in enumerate(captures):
        layer = layers[i % 7]
        m = 512 if i < 7 else 1
        k, n = a.shapes(size)[i % 7]
        require(x.shape == (m, k) and x.dtype == torch.bfloat16 and torch.isfinite(x).all(),
                'Invalid first-layer input')
        if quant:
            codes, scales = backend.native_encode(x)
            require(torch.isfinite(scales).all() and (scales >= 0).all(), 'Invalid native scale')
            actual = backend.scaled(codes, scales, layer)
            require(torch.equal(actual, backend.native_reference(codes, scales, layer))
                    and torch.isfinite(actual).all(), 'Projection mismatch')
            key = f'{m}-{k}x{n}'
            if key not in launches:
                launches[key] = backend.ops.trace(lambda: backend.scaled(codes, scales, layer),
                                                  list(signed), folder/(key+'.json'))
    return launches, captures[:7]


def projection(layers, xs, order, quant):
    import torch
    from . import v3_backend as backend
    from .projection_worker import paths
    codes = [backend.native_encode(x) for x in xs] if quant else [None]*7
    calls = paths(range(7), layers, layers, xs, codes, [None]*7, torch, backend, backend.native_encode)
    names = ['encoded', 'inclusive'] if quant else ['bf16']
    if quant:
        require(all(torch.equal(x, y) for x, y in zip(calls['encoded'](), calls['inclusive'](), strict=True)),
                'Shared activation conversion mismatch')
    timings = {}
    for name in names if order == 0 else names[::-1]:
        fn = calls[name]
        for _ in range(a.WARMUPS):
            fn()
        torch.cuda.synchronize()
        timings[name] = []
        for _ in range(a.SAMPLES):
            start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(a.CALLS):
                fn()
            stop.record()
            stop.synchronize()
            timings[name].append(start.elapsed_time(stop)/a.CALLS)
    return timings


def measure(root, path, order, size, arm, export, signed, remaining, limit):
    import torch
    quant = arm == 'w8a8'
    folder = root/f'{order}-{size}-{arm}'
    folder.mkdir()
    start = perf_counter()
    model = adapter.load(path, size)
    pack = export['pack'] if quant else None
    audit = adapter.install(model, size, root/size, pack) if quant else Counter()
    torch.cuda.synchronize()
    load_s = perf_counter()-start
    layers = [block.get_submodule(name) for block in model.model.language_model.layers for name in lc.LINEARS]
    inputs = {n: torch.tensor([a.tokens(n)], dtype=torch.long, device='cuda') for n in a.LENGTHS}
    launches, xs = gate(model, size, layers, audit, inputs[512], signed, folder, quant)
    torch.cuda.empty_cache()
    start = perf_counter()
    proj = projection(layers[:7], xs, order, quant)
    del xs
    torch.cuda.empty_cache()
    cells = []
    pilot = 0.
    for length, ids in inputs.items():
        require(ids.tolist() == [a.tokens(length)], 'Input transfer drift')
        def run():
            result = request(model, size, ids, length, audit)
            require(result['calls'] == (a.counts(size, length) if quant else {})
                    and 0 < result['allocated'] <= result['reserved'] <= limit, 'Dispatch or memory drift')
            return result

        first = perf_counter()
        ref = run()['output']
        cost = perf_counter()-first
        pilot += cost
        print(size, arm, length, f'pilot {cost:.3f}s', flush=True)
        require(perf_counter()-start + cost*(a.WARMUPS-1+a.SAMPLES) <= remaining,
                'Pilot projects past timing ceiling')
        for _ in range(a.WARMUPS-1):
            require(run()['output'] == ref, 'Warmup output drift')
        samples = []
        for _ in range(a.SAMPLES):
            require(perf_counter()-start < remaining, 'Timing ceiling reached')
            s = run()
            require(s['output'] == ref, 'Repeated output drift')
            samples.append(s)
        cells.append(dict(length=length, ids=digest(a.tokens(length)), samples=samples))
    elapsed = perf_counter()-start
    require(elapsed <= remaining and (not quant or all(m.inputs.index == 0 for m in layers)),
            'Timing overrun or incomplete input group')
    return dict(size=size, arm=arm, order=order, pack=pack, load_s=load_s, pilot_s=pilot,
                launches=launches, oracle=quant, projection_ms=proj, cells=cells), elapsed


def worker(root, args, spec, cpus, uuid, scratch):
    os.setsid()
    os.umask(0o077)
    os.sched_setaffinity(0, cpus)
    for key in ('RANK', 'WORLD_SIZE', 'LOCAL_RANK', 'PYTORCH_ALLOC_CONF'):
        os.environ.pop(key, None)
    os.environ.update(CUDA_VISIBLE_DEVICES=uuid, CUDA_DEVICE_ORDER='PCI_BUS_ID',
                      TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                      OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', TMPDIR=scratch,
                      PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', TRITON_CACHE_DIR=str(root/'triton'))

    import torch
    from . import nextqa, v3_backend as backend
    from evaluation.tests.check_fastv_w8 import environment
    from evaluation.runners.run_lmms_matrix import environment as packages
    from evaluation.protocols.w8_parity_diagnostics import precision_settings
    from evaluation.protocols import video_pipeline

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_grad_enabled(False)  # V3 shared conversion checks tensor version counters.
    torch.manual_seed(42)
    pipeline = video_pipeline.resolve()
    device = spec['device']
    env = environment()
    env['capability'] = list(env['capability'])
    require(torch.cuda.device_count() == 1 and torch.cuda.get_device_properties(0).total_memory == device['total']
            and env == device['environment'] and packages()['packages'] == device['packages']
            and precision_settings() == p.read(p.SMOKE/'gate.json')['precision_settings']
            and pipeline.receipt() == spec['pipeline'], 'Runtime or pipeline mismatch')
    torch.cuda.set_per_process_memory_fraction(device['limit']/device['total'], 0)
    signed, op = backend.extension(args.binary, device['operators']['binary'])
    require(op == device['operators'], 'Operator mismatch')
    lc.write(root/'device.json', dict(device, gpu_uuid_hash=p.digest(uuid)))
    rows = nextqa.read_sample(args.sample)['rows']
    require(sha(args.sample/'calibration.json') == spec['q2']['calibration'], 'Calibration drift')
    data = dict(exports={}, rows=[], timing_s=0.)
    for size in a.MODELS:
        path = args.models/spec['models'][size]['name']
        receipt = adapter.calibrate(root/size, path, size, rows, pipeline, spec, args)
        data['exports'][size] = receipt
        lc.write(root/f'{size}-export.json', receipt)
        require(receipt['inputs'] == data['exports']['2B']['inputs'], 'Unmatched calibration tensors')
        gc.collect()
        torch.cuda.empty_cache()
    for order, size, arm in a.SCHEDULE:
        print('Order', order+1, size, arm, flush=True)
        path = args.models/spec['models'][size]['name']
        row, elapsed = measure(root, path, order, size, arm, data['exports'][size], signed,
                               a.CAP-data['timing_s'], device['limit'])
        data['timing_s'] += elapsed
        data['rows'].append(row)
        lc.write(root/f'{order}-{size}-{arm}.json', row)
        gc.collect()
        torch.cuda.empty_cache()
    a.validate(data, device['limit'])
    lc.write(root/'data.json', data)
