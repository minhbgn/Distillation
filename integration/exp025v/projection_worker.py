"""One supervised GPU worker. Only the first BF16 probe runs through Qwen."""
import json
import os
from types import SimpleNamespace

from .projection_analysis import CASES, GROUP, ORDERS, PATHS, SHAPES, trace_rows
from .v3_contract import GRACE, check_live_plan, lc, p, require, sha, sources, t


def paths(indices, layers, packed, xs, codes, outputs, torch, backend, encode):
    """Use normal V3 calls plus matched direct calls, varying only output reuse within each pair."""
    dense = [layers[i] for i in indices]
    inputs = [xs[i] for i in indices]
    weights = [packed[i] for i in indices]
    encoded = [codes[i] for i in indices]
    destinations = [outputs[i] for i in indices]

    def bf16():
        return [layer(x) for layer, x in zip(dense, inputs, strict=True)]

    def cutlass(convert):
        results = []
        for i, (x, layer) in enumerate(zip(inputs, weights, strict=True)):
            if not convert:
                a, r = encoded[i]
            elif i in (0, 3, 4, 6):
                a, r = encode(x)
            results.append(backend.scaled(a, r, layer))
        return results

    def direct(integer, reuse):
        results = []
        for i, buf in enumerate(destinations):
            out = buf if reuse else torch.empty_like(buf)
            if integer:
                a, r = encoded[i]
                w = weights[i]
                torch.ops._C.cutlass_scaled_mm(out, a, w.qweight.T, r[:, None], w.scales[:, None], None)
            else:
                torch.mm(inputs[i], dense[i].weight.T, out=out)
            results.append(out)
        return results

    return dict(bf16=bf16, encoded=lambda: cutlass(False), inclusive=lambda: cutlass(True),
                bf16_direct=lambda: direct(False, False), int8_direct=lambda: direct(True, False),
                bf16_out=lambda: direct(False, True), int8_out=lambda: direct(True, True))


def measure(root, trial, spec, signed):
    import torch
    from . import v3_backend as backend
    from experiments.native_ptq import kernels, worker, arithmetic
    from experiments.packed_w8_speed.diagnostics import samples

    trial.load_arm('bf16')
    model = trial.worker[0]
    layers = backend.projections(model)[:7]
    buffers, pack = backend.ptq.pack(model)
    require(pack == spec['packed'], 'RTN pack drift')
    case = spec['probe']['case']
    trial.inputs(trial.pipeline.name, [case])
    require(trial.expected[case] == spec['probe']['identity'], 'Probe witness drift')
    captured = worker.capture(model, lambda: trial.probe(case, trial.input(case)))
    xs = worker.arguments(captured, 512)
    codes = [kernels.encode(x) for x in xs]
    packed, outputs, launches = [], [], []
    expected = {'bf16': [], 'int8': []}
    for i, (layer, x, (a, r), (k, n)) in enumerate(zip(layers, xs, codes, SHAPES, strict=True)):
        q, s, bias = buffers[i]
        require(layer.bias is None and bias is None and x.shape == (512, k)
                and x.is_contiguous() and q.shape == layer.weight.shape == (n, k)
                and layer.weight.is_contiguous() and layer.weight.dtype == torch.bfloat16
                and not torch.is_autocast_enabled('cuda'), 'Expected bias-free V3 layout')
        w = SimpleNamespace(qweight=q.to(x.device), scales=s.to(x.device), bias=None)
        packed.append(w)
        qa, scale = arithmetic.codes(x)
        require(torch.equal(a, qa) and torch.equal(r, scale), 'Activation codes or scales changed')
        expected['bf16'].append(torch.nn.functional.linear(x, layer.weight))
        expected['int8'].append(arithmetic.reference(x, w.qweight, w.scales))
        outputs.append(x.new_empty((512, n)))
        symbol = backend.ops.trace(lambda: backend.scaled(a, r, w), list(signed), root/f'launch-{i}.json')
        require(symbol == spec['symbols'][i], 'Signed SM80 kernel changed')
        launches.append(symbol)

    calls = {name: paths(indices, layers, packed, xs, codes, outputs, torch, backend, kernels.encode)
             for name, indices in CASES.items()}
    for name, indices in CASES.items():
        for path, invoke in calls[name].items():
            refs = expected['bf16' if path.startswith('bf16') else 'int8']
            for i in indices:
                outputs[i].fill_(float('nan'))
            for i, y in zip(indices, invoke(), strict=True):
                require(y.dtype == torch.bfloat16 and y.is_contiguous() and y.is_cuda
                        and torch.isfinite(y).all() and torch.equal(y, refs[i]),
                        f'Projection mismatch {name} {path} {i}')

    print('Verified projection outputs and signed dispatch. Timing both orders.', flush=True)
    timings = {}
    for name, functions in calls.items():
        timings[name] = [dict(order=order, ms={k: samples(functions[k]) for k in order})
                         for order in ORDERS]
    lc.write(root/'timings.json', timings)
    torch.cuda.synchronize()
    from torch.profiler import profile, ProfilerActivity, record_function
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for path in PATHS:
            with record_function('projection/' + path):
                calls[GROUP][path]()
                torch.cuda.synchronize()
    trace = root/'private-trace.json'
    prof.export_chrome_trace(str(trace))
    return dict(pack=pack, witness=trial.expected[case], launches=launches, exact=True,
                samples=timings, trace=trace_rows(json.loads(trace.read_text())['traceEvents']),
                trace_sha256=sha(trace), allocated=torch.cuda.max_memory_allocated(),
                reserved=torch.cuda.max_memory_reserved())


def worker(root, args, spec, cpus, uuid, scratch):
    # Set the same isolation as v3.worker before importing Torch or Triton.
    os.setsid()
    os.umask(0o077)
    os.sched_setaffinity(0, cpus)
    for key in ('RANK', 'WORLD_SIZE', 'LOCAL_RANK', 'PYTORCH_ALLOC_CONF'):
        os.environ.pop(key, None)
    os.environ.update(CUDA_VISIBLE_DEVICES=uuid, CUDA_DEVICE_ORDER='PCI_BUS_ID',
                      TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                      OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', TMPDIR=scratch,
                      PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', TRITON_CACHE_DIR=str(root/'triton'))
    os.environ.setdefault('BASE_MODEL_DIR', str(GRACE/'models/Qwen3-VL-2B-GRACE-BF16'))
    os.environ.setdefault('QAT_W8_MODEL_DIR', str(GRACE/'models/Qwen3-VL-2B-LoRA-QAT-W8A16'))

    import torch
    from . import v3_worker as v
    from evaluation.tests.check_fastv_w8 import environment
    from evaluation.protocols.w8_parity_diagnostics import precision_settings

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_grad_enabled(False)
    torch.manual_seed(42)
    check_live_plan()
    require(sources() == spec['sources'] and torch.cuda.device_count() == 1
            and precision_settings() == p.read(p.SMOKE/'gate.json')['precision_settings'],
            'V3 source, GPU count or precision drift')
    total = torch.cuda.get_device_properties(0).total_memory
    limit = min(36*t.GIB, int(.9*total))
    torch.cuda.set_per_process_memory_fraction(limit/total, 0)
    env = environment()
    env["capability"] = list(env["capability"])
    require(env == spec['device']['environment'], 'V3 runtime mismatch')
    signed, op = v.backend.extension(args.binary, spec['binary'])
    frozen, rows = v.setup()
    ids = dict(policy=p.digest(frozen['policy']), videos=p.digest(frozen['videos']),
               bf16=p.digest(frozen['bf16_identity']), w8=p.digest(frozen['model_identity']),
               gate=frozen['policy']['w8_gate_sha256'])
    device = dict(total=total, limit=limit, operators=op, identities=ids, environment=env,
                  packages=frozen['environment']['packages'])
    require(device == spec['device'], 'V3 hardware, operator, package or asset mismatch')
    lc.write(root/'device.json', dict(device, gpu_uuid_hash=p.digest(uuid)))
    trial = v.Comparison(root, frozen, rows, limit)
    trial.pipeline = v.video.restore(spec['pipeline'])
    trial.plan = v.reference()[0]['plan']
    data = measure(root, trial, spec, signed)
    require(sources() == spec['sources'] and sha(args.binary) == spec['binary'], 'Source or binary drift')
    lc.write(root/'data.json', data)
