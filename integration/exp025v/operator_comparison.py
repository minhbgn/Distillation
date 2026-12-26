"""V0-C synthetic operator comparison only. No checkpoint or GRACE worker imports."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace
from statistics import median
import sys
import torch
from experiments.exp025v.contracts import SHAPES, TAILS, require, sha
from experiments.exp025v.cutlass_probe import scaled, sample, oracle, encode

KERNELS = Path(__file__).resolve().parents[2]/'reproduction/GRACE/experiments/native_ptq/kernels.py'
CONFIGS = ((64, 64, 4), (64, 128, 4), (128, 64, 4), (128, 128, 8))


def compare():
    from triton.runtime.errors import OutOfResources
    spec = spec_from_file_location('exp025_readonly_kernels', KERNELS)
    triton = module_from_spec(spec)
    sys.modules[spec.name] = triton
    spec.loader.exec_module(triton)
    weights, choices, trials = [], {}, {}
    for k, n in [SHAPES[i] for i in (1, 0, 0, 1, 2, 2, 3)]:
        layer = SimpleNamespace(out_features=n, bias=None,
                                qweight=torch.randint(-127, 128, (n, k), dtype=torch.int8, device='cuda'),
                                scales=torch.rand(n, device='cuda')*.01+.001)
        weights.append(layer)
        if (k, n) in choices:
            continue
        x = torch.randn(512, k, dtype=torch.bfloat16, device='cuda')
        a, r = triton.encode(x)
        expected = oracle(a, layer.qweight, r[:, None], layer.scales[:, None], None, x.dtype)
        results = []
        for tile in CONFIGS:
            try:
                y, compiled = triton.project(a, r, layer, tile)
                require(torch.equal(y, expected) and '.s32.s8.s8.s32' in compiled.asm['ptx'],
                        'Triton numerical or native dispatch failure')
                results.append(dict(tile=list(tile), ms=sample(lambda: triton.project(a, r, layer, tile))))
            except OutOfResources:
                continue
        require(results, 'No valid tile')
        choices[k, n] = tuple(min(results, key=lambda row: median(row['ms']))['tile'])
        trials[f'{k}x{n}'] = results

    def project(which, a, r, layer):
        if which == 'triton':
            return triton.project(a, r, layer, choices[a.size(1), layer.out_features])[0]
        return scaled(a, layer.qweight, r[:, None], layer.scales[:, None], torch.bfloat16)

    rows = []
    for m in (512, *TAILS, 1):
        xs = [torch.randn(m, k, device='cuda', dtype=torch.bfloat16) for k in (2048, 2048, 2048, 6144)]
        indices = (0, 0, 0, 1, 2, 2, 3)
        codes = [triton.encode(x) for x in xs]
        def group(which, mode, native=False):
            result = []
            for i, layer in zip(indices, weights, strict=True):
                if mode == 'gemm':
                    a, r = codes[i]
                elif mode == 'independent' or not result or i != indices[len(result)-1]:
                    if native:
                        a, scale = encode(xs[i])
                        r = scale[:, 0]
                    else:
                        a, r = triton.encode(xs[i])
                result.append(project(which, a, r, layer))
            return result

        for i, layer in zip(indices, weights, strict=True):
            a, r = codes[i]
            ref = oracle(a, layer.qweight, r[:, None], layer.scales[:, None], None, xs[i].dtype)
            for backend in ('triton', 'cutlass'):
                require(torch.equal(project(backend, a, r, layer), ref), 'Backend parity failure')
        arms = [(b, mode, False) for mode in ('gemm', 'independent', 'shared')
                for b in ('triton', 'cutlass')] + [('cutlass', mode, True) for mode in ('independent', 'shared')]
        for order, sequence in enumerate((arms, arms[::-1])):
            for backend, mode, native in sequence:
                rows.append(dict(m=m, order=order, backend=backend, mode=mode, native=native,
                                 ms=sample(lambda: group(backend, mode, native))))
    return dict(trials=trials, kernels=sha(KERNELS), rows=rows)
