"""Raw Qwen adapter for the V3-D LightCompress recipe. One checkpoint at a time."""
from collections import Counter
from contextlib import ExitStack
import os
from pathlib import Path
import subprocess
from threading import Event
from time import perf_counter

from .q3_analysis import MODELS, shapes
from .v3_contract import HERE, digest, lc, require, sha


def layout(model, size):
    import torch
    depth, width = MODELS[size]
    decoder = model.model.language_model
    cfg = decoder.config
    require(len(decoder.layers) == depth and cfg.hidden_size == width and cfg.intermediate_size == 3*width
            and cfg.num_attention_heads*128 == width and cfg.head_dim == 128 and cfg.num_key_value_heads == 8
            and cfg._attn_implementation == 'sdpa' and cfg.vocab_size == 151936
            and all(x == 'full_attention' for x in getattr(cfg, 'layer_types', []))
            and (model.lm_head.weight is decoder.embed_tokens.weight) == (size == '2B')
            and not model.training and all(p.dtype == torch.bfloat16 for p in model.parameters()),
            'Wrong decoder, attention, precision or embedding layout')
    blocks = []
    for layer in decoder.layers:
        norms = [getattr(layer, name) for name in lc.NORMS]
        modules = [layer.get_submodule(name) for name in lc.LINEARS]
        require(all('RMSNorm' in type(n).__name__ and n.weight.shape == (width,)
                    and getattr(n, 'bias', None) is None for n in norms)
                and all(type(m) is torch.nn.Linear and m.bias is None and m.weight.shape == (n, k)
                        for m, (k, n) in zip(modules, shapes(size), strict=True)),
                'Unexpected Qwen projections or RMSNorm')
        blocks.append((norms, modules))
    require(len({m for ns, ms in blocks for m in ns+ms}) == depth*9, 'Aliased decoder modules')
    return blocks


def load(path, size):
    import torch
    from evaluation.protocols.token_reduction_runtime import load_model
    model, _ = load_model(path, False, 'sdpa')
    layout(model, size)
    require(all(p.is_cuda for p in model.parameters()) and not torch.is_grad_enabled(), 'Expected GPU inference')
    return model


def sample(model, proc, row, cpu, gpu, limit):
    """Use the V3-D unpadded multimodal path and fingerprint actual processor tensors."""
    import torch
    from PIL import Image
    from evaluation.protocols.video_trial_inputs import prepare, tensor_receipt
    from evaluation.protocols.video_trial_runtime import generate, device_features, dense
    from evaluation.protocols.token_reduction_runtime import prepare_features

    path = Path(row['path'])
    require(sha(path) == row['media'], 'Calibration media drift')
    image = row['kind'] == 'image'
    if image:
        message = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': row['prompt']}]}]
        text = proc.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
        with Image.open(path) as source:
            inputs = proc(text=[text], images=[source.convert('RGB')], padding=False, truncation=False,
                          images_kwargs={'min_pixels': 4096, 'max_pixels': 589824}, return_tensors='pt')
        require(0 < int((inputs['input_ids'] == model.config.image_token_id).sum()) <= 576, 'Image geometry')
    else:
        policy = dict(video_fps=2, max_new_tokens=256, image_max_pixels=589824)
        request = dict(prompt=row['prompt'], asset={'path': str(path)})
        inputs, _, _, _ = prepare(proc, request, policy, 'baseline', cpu, Event())
    fingerprint = digest({k: tensor_receipt(v) for k, v in inputs.items() if torch.is_tensor(v)})
    length = inputs['input_ids'].numel()
    require(0 < length <= 131072-256, 'Calibration context overflow')
    inputs = inputs.to('cuda:0')
    if image:
        features = device_features(model, prepare_features(model, inputs), 1)
        dense(model, features, 1, set(), True, gpu)
    else:
        generate(model, inputs, 'baseline', {}, gpu, cap=1, fixed=True, limit=limit)
    return fingerprint, length


def collect(model, size, proc, rows, pipeline, limit):
    import torch
    from experiments.video_inference_optimization import adaptive
    cpu, gpu, _ = adaptive.split(pipeline.execution)
    depth, width = MODELS[size]
    maxima = [None] * (2*depth)
    seen = [0] * len(maxima)

    def capture(index):
        def hook(module, args, x):
            require(x.ndim == 3 and x.shape[0] == 1 and x.shape[2] == width
                    and x.dtype == torch.bfloat16, 'RMSNorm capture mismatch')
            values = x.detach().abs().amax((0, 1)).float()
            old = maxima[index]
            maxima[index] = values if old is None else torch.maximum(values, old)
            seen[index] += x.shape[1]
        return hook

    receipts = []
    with ExitStack() as stack:
        for i, (norms, _) in enumerate(layout(model, size)):
            for j, norm in enumerate(norms):
                stack.enter_context(norm.register_forward_hook(capture(2*i+j)))
        total = 0
        for i, row in enumerate(rows, 1):
            fingerprint, length = sample(model, proc, row, cpu, gpu, limit)
            receipts.append(fingerprint)
            total += length
            require(seen == [total]*len(seen), 'Incomplete norm coverage')
            if i % 8 == 0:
                print(size, 'calibration', i, '/ 128', flush=True)
    require(len(receipts) == 128 and all(torch.isfinite(x).all() and x.max() > 0 for x in maxima),
            'Incomplete or nonfinite maxima')
    return digest(receipts), torch.stack(maxima).cpu()


def validate_block(norms, modules, out):
    import torch
    error = 0.
    factors = {}
    for j, group in enumerate((modules[:3], modules[4:6])):
        # Match V3-D's exact CPU division check on the export device.
        before = norms[j].weight.detach().cpu()
        d, n = out[f'd{j}'], out[f'n{j}']
        require(d.dtype == n.dtype == torch.bfloat16 and d.shape == n.shape == before.shape
                and torch.isfinite(d).all() and (d > 0).all() and torch.isfinite(n).all()
                and torch.equal(n, before/d), 'Invalid LightCompress RMSNorm fold')
        for layer in group:
            factors[layer] = d, n, before
    for j, layer in enumerate(modules):
        q, s = out[f'q{j}'], out[f's{j}']
        require(q.dtype == torch.int8 and q.shape == layer.weight.shape and s.dtype == torch.float32
                and s.shape == (layer.out_features,) and torch.isfinite(s).all() and (s > 0).all(),
                'Invalid packed projection')
        # Repeat the signed, per-output-channel reference on CPU, where the
        # toolkit rounded the BF16 operands. Identity checks alone miss bad codes.
        weight = layer.weight.detach().cpu()
        if layer in factors:
            d, n, before = factors[layer]
            expected = weight.float()*before.float()
            weight = weight*d
            actual = weight.float()*n.float()
            # Two normal BF16 roundings (multiply and divide) before FP32 product.
            torch.testing.assert_close(actual, expected, rtol=.009, atol=1e-7)
            error = max(error, (actual-expected).abs().max().item())
            del actual, expected
        scale = weight.abs().amax(dim=1).clamp_min(1e-5)/127
        codes = (weight/scale[:, None]).round().clamp(-128, 127).to(torch.int8)
        require(torch.equal(scale.float(), s) and torch.equal(codes, q), 'Weight codes or scales drifted')
    return error


def calibrate(folder, path, size, rows, pipeline, spec, args):
    import torch
    from safetensors.torch import load_file, save_file
    from .v3_contract import t
    folder.mkdir()
    start = perf_counter()
    model = load(path, size)
    proc = t.processor(path)
    torch.cuda.synchronize()
    loaded = perf_counter()
    inputs, maxima = collect(model, size, proc, rows, pipeline, spec['device']['limit'])
    calibrated = perf_counter()
    save_file({'maxima': maxima}, str(folder/'maxima.safetensors'))
    blocks = layout(model, size)
    for i, (norms, modules) in enumerate(blocks):
        block = {f'w{j}': m.weight.detach().cpu().contiguous() for j, m in enumerate(modules)}
        for j, norm in enumerate(norms):
            block[f'n{j}'] = norm.weight.detach().cpu()
            block[f'x{j}'] = maxima[2*i+j]
        save_file(block, str(folder/f'input-{i}.safetensors'))
        del block
    q2 = spec['q2']
    require(sha(args.export_python) == q2['export_python'], 'Export interpreter drift')
    subprocess.run([str(args.export_python), '-B', str(HERE/'q3_export.py'), str(folder),
                    str(len(blocks)), q2['packages']], check=True,
                   env=dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONNOUSERSITE='1', PYTHONPATH=''))
    env = lc.read(folder/'export.json')
    require(not env['errors'] and env['package_digest'] == q2['packages'], 'Export packages changed')
    hashes, error = [], 0.
    for i, (norms, modules) in enumerate(blocks):
        file = folder/f'output-{i}.safetensors'
        hashes.append(sha(file))
        error = max(error, validate_block(norms, modules, load_file(str(file))))
    return dict(inputs=inputs, statistics=sha(folder/'maxima.safetensors'), pack=digest(hashes),
                folds=2*len(blocks), products=7*len(blocks), fold_error=error,
                load_s=loaded-start, calibration_s=calibrated-loaded, export_s=perf_counter()-calibrated)


def install(model, size, folder, expected):
    from safetensors.torch import load_file
    from . import v3_backend as backend
    blocks = layout(model, size)
    hashes, audit = [], Counter()
    for i, (layer, (norms, modules)) in enumerate(zip(model.model.language_model.layers, blocks, strict=True)):
        file = folder/f'output-{i}.safetensors'
        hashes.append(sha(file))
        out = load_file(str(file))
        for j, norm in enumerate(norms):
            norm.weight.copy_(out[f'n{j}'])
        k = 0
        for branch, names in backend.ptq.GROUPS:
            parent = getattr(layer, branch)
            inputs = backend.ptq.Inputs(len(names))
            for j, name in enumerate(names):
                old = getattr(parent, name)
                q, s = out[f'q{k}'], out[f's{k}']
                require(old is modules[k] and q.shape == old.weight.shape, 'Unexpected replacement target')
                new = backend.ToolkitLinear((q, s, None), inputs, j, audit)
                new.mode = 'shared'
                setattr(parent, name, new.to(old.weight.device).eval())
                k += 1
        require(k == 7, 'Incomplete block')
        blocks[i] = None  # release the old BF16 matrices before loading the next block
    require(digest(hashes) == expected, 'Export drift between arms')
    return audit
