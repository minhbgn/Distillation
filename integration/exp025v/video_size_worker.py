"""Run the Q2 instrumented suite clocks with Q3 raw checkpoints and retained packs."""
from collections import Counter
import gc
import os
from time import perf_counter

from . import q3_analysis as decoder, q3_calibration as adapter, q3_worker, video_size_analysis as analysis
from .v3_contract import GRACE, lc, p, require, t
from evaluation.protocols.video_trial_inputs import ordered
from experiments.video_inference_optimization import adaptive
from experiments.video_inference_optimization.adaptive_worker import Trial


def window(trial, size, arm, pipeline, names, fixed):
    import torch
    from evaluation.protocols.video_trial_runtime import generate
    model, audit, processor, _ = trial.worker
    _, gpu, ahead = adaptive.split(pipeline.execution)
    require(pipeline.name == 'B+C2+D' and len({adaptive.controls()[k]['suite'] for k in names}) == 1,
            'Reset lookahead between suites')
    rows, first = [], []

    def first_token(module, args, output):
        require(torch.isfinite(output).all(), 'Nonfinite logits')
        if not first:
            output.argmax(-1).item()
            first.append(perf_counter())

    def consume(i, name, mode, value, wait):
        nonlocal start
        audit.clear()
        ids, trace = generate(model, value[0].to('cuda:0'), 'baseline', trial.policy['feature_reduction'],
                              gpu, cap=fixed or 256, fixed=fixed is not None, limit=trial.limit)
        tokens = ids[0].tolist()
        identity = analysis.trace_id(size, name, trace, tokens, gpu.receipt(), fixed)
        processor.tokenizer.decode(ids[0], skip_special_tokens=True)
        end = perf_counter()
        prompt = trace['input_visual_tokens']+trace['input_text_tokens']
        expected = analysis.dispatch(size, prompt, len(tokens)) if arm == 'w8a8' else {}
        require(dict(audit) == expected, 'Unexpected conversion or product count')
        rows.append(dict(case=name, identity=identity, steps=len(tokens), prompt=prompt, calls=dict(audit),
                         kv_bytes=trace['final_kv_bytes'], peak=torch.cuda.max_memory_allocated(),
                         reserved=torch.cuda.max_memory_reserved(), wait=wait, cpu=value[2]['total'],
                         request=end-start, ttft=first.pop()-start, vision=trace['vision_and_embedding_seconds'],
                         staging=trace['staging_seconds_before_decoder'], prefill=trace['prefill_seconds'],
                         decode=trace['decode_seconds'], model=trace['model_seconds']))
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()

    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    with model.lm_head.register_forward_hook(first_token):
        begin = start = perf_counter()
        ordered(names, lambda i,n,stop: trial.build(pipeline.name,n,stop), consume, ahead=ahead)
        torch.cuda.synchronize()
        seconds = perf_counter()-begin
    return dict(fixed=fixed, seconds=seconds, rows=rows)


def measure(root, args, spec, pipeline, frozen, requests, signed, order, size, arm):
    import torch
    from transformers import GenerationConfig
    from evaluation.protocols.qat_w8_runtime import _guard_linear_precision
    folder = root/f'{order}-{size}-{arm}'
    folder.mkdir()
    path = args.models/spec['models'][size]['name']
    trial = Trial(folder, frozen, requests, spec['device']['limit'])
    trial.method = 'baseline'
    quant = arm == 'w8a8'
    pack = spec['packs'][size] if quant else None
    start = perf_counter()
    model = adapter.load(path, size)
    audit = adapter.install(model, size, args.packs/size, pack) if quant else Counter()
    require(model.model.visual.config._attn_implementation == 'sdpa', 'Vision attention changed')
    for layer in model.modules():
        if isinstance(layer, torch.nn.Linear):
            layer._w8_allow_fp16 = False
            layer.register_forward_pre_hook(_guard_linear_precision, with_kwargs=True)
    proc = t.processor(path)
    require(proc.tokenizer.eos_token_id == spec['eos'], 'Unexpected tokenizer EOS')
    model.generation_config = GenerationConfig(do_sample=False, num_beams=1, repetition_penalty=1.,
        use_cache=True, eos_token_id=spec['eos'], pad_token_id=proc.tokenizer.pad_token_id)
    trial.worker = model, audit, proc, t.processor(path)
    torch.cuda.synchronize()
    load_s = perf_counter()-start

    layers = [block.get_submodule(name) for block in model.model.language_model.layers for name in lc.LINEARS]
    ids = torch.tensor([decoder.tokens(512)], dtype=torch.long, device='cuda')
    launches, captures = q3_worker.gate(model, size, layers, audit, ids, signed, folder, quant)
    del captures, ids
    require(launches == (spec['launches'][size] if quant else {}), 'Signed launch drift')
    for names in analysis.NATURAL:
        trial.inputs(pipeline.name, names)
    require(trial.expected == spec['inputs'], 'Q2 media, prompt or processor tensor mismatch')
    window(trial, size, arm, pipeline, [spec['warmup'][0]], spec['warmup'][1])
    windows = []
    for names, fixed in analysis.WINDOWS:
        result = window(trial, size, arm, pipeline, names, fixed)
        windows.append(result)
        print(names[0], f"fixed={fixed} {result['seconds']:.3f}s", flush=True)
    require(not quant or all(m.inputs.index == 0 for m in layers), 'Incomplete activation group')
    return dict(order=order, size=size, arm=arm, load_s=load_s, pack=pack, inputs=trial.expected,
                launches=launches, oracle=quant, windows=windows)


def worker(root, args, spec, cpus, uuid, scratch):
    os.setsid()
    os.umask(0o077)
    os.sched_setaffinity(0, cpus)
    for key in ('RANK','WORLD_SIZE','LOCAL_RANK','PYTORCH_ALLOC_CONF'):
        os.environ.pop(key, None)
    os.environ.update(CUDA_VISIBLE_DEVICES=uuid, CUDA_DEVICE_ORDER='PCI_BUS_ID',
                      TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                      OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', TMPDIR=scratch,
                      PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', TRITON_CACHE_DIR=str(root/'triton'))
    os.environ.setdefault('BASE_MODEL_DIR', str(GRACE/'models/Qwen3-VL-2B-GRACE-BF16'))
    os.environ.setdefault('QAT_W8_MODEL_DIR', str(GRACE/'models/Qwen3-VL-2B-LoRA-QAT-W8A16'))

    import torch
    from . import v3_backend as backend
    from evaluation.protocols import video_pipeline
    from evaluation.tests.check_fastv_w8 import environment
    from evaluation.runners.run_lmms_matrix import environment as packages
    from evaluation.protocols.w8_parity_diagnostics import precision_settings
    from experiments.video_inference_optimization.adaptive_worker import setup

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_grad_enabled(False)
    torch.manual_seed(spec['seed'])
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
    frozen, requests = setup()
    identities = dict(policy=p.digest(frozen['policy']), videos=p.digest(frozen['videos']),
                      bf16=p.digest(frozen['bf16_identity']), w8=p.digest(frozen['model_identity']),
                      gate=frozen['policy']['w8_gate_sha256'])
    require(identities == spec['identities'], 'Q2 preflight drift')
    rows = []
    for order, size, arm in decoder.SCHEDULE:
        print('Order', order+1, size, arm, flush=True)
        row = measure(root, args, spec, pipeline, frozen, requests, signed, order, size, arm)
        lc.write(root/f'{order}-{size}-{arm}.json', row)
        rows.append(row)
        gc.collect()
        torch.cuda.empty_cache()
    analysis.validate(rows, spec)
    lc.write(root/'rows.json', rows)
