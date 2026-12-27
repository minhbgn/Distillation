"""Direct vLLM CUDA operators in the frozen Qwen graph. No vLLM engine."""
from contextlib import contextmanager, ExitStack
from collections import Counter
from types import MethodType

from .v3_contract import ROWS, require, sha
import torch
from experiments.native_ptq import backend as ptq, arithmetic
from experiments.native_ptq.worker import arguments
from experiments.packed_w8_speed.backend import projections
from experiments.packed_w8_speed.diagnostics import samples
from reproduction.LLMC.experiments.exp025v import cutlass_probe as ops


def native_encode(x):
    a = torch.empty_like(x, dtype=torch.int8)
    r = torch.empty((len(x),1), dtype=torch.float32, device=x.device)
    torch.ops._C.dynamic_scaled_int8_quant(a, x, r, None)
    return a, r[:,0]


# Positional schemas in vLLM v0.6.6 csrc/torch_bindings.cpp. The optional
# final tensors are bias (scaled MM) and asymmetric zero point (conversion).
OP_ARGS = {
    'cutlass_scaled_mm': ('out','a','b','a_scales','b_scales','bias'),
    'dynamic_scaled_int8_quant': ('result','input','scale','azp'),
}


def check_schema(name, schema):
    names = OP_ARGS[name]
    args = schema.arguments
    require(tuple(a.name for a in args)==names and not schema.returns
            and all(not a.kwarg_only and str(a.type)=='Tensor' for a in args[:-1])
            and not args[-1].kwarg_only and str(args[-1].type)=='Optional[Tensor]',
            f'Incompatible CUDA operator schema: {schema}')


def load_ops(binary, expected):
    require(sha(binary) == expected, 'Extension drift')
    require(all(not hasattr(torch.ops._C,n) for n in OP_ARGS),'Preloaded vLLM operators')
    torch.ops.load_library(str(binary))
    schemas = {}
    for name in OP_ARGS:
        require(torch._C._dispatch_has_kernel_for_dispatch_key('_C::'+name, 'CUDA'),
                'Missing native CUDA op')
        schema = getattr(torch.ops._C,name).default._schema
        check_schema(name,schema)
        schemas[name] = str(schema)
    return schemas


def extension(binary, expected):
    schemas = load_ops(binary,expected)
    edge = torch.zeros(2,2048, dtype=torch.bfloat16, device='cuda')
    edge[1,:5] = edge.new_tensor([127,.5,-.5,1.5,-1.5])
    a,r = native_encode(edge)
    require(a[1,:5].tolist() == [127,0,0,2,-2] and r[1].item() == 1
            and torch.isfinite(r).all() and (r>=0).all() and (a[0].float()*r[0]==0).all(),
            'Native INT8 conversion edge drift')
    return ops.symbols(str(binary)), dict(binary=expected,schemas=schemas,
                                        zero_scale=r[0].item(),zero_code=a[0,0].item())


def scaled(a, r, layer):
    return ops.scaled(a,layer.qweight,r[:,None],layer.scales[:,None],torch.bfloat16,layer.bias)


def native_reference(a, r, layer):
    return ops.oracle(a,layer.qweight,r[:,None],layer.scales[:,None],layer.bias,torch.bfloat16)


def forward(layer, x):
    require(x.is_cuda and x.device == layer.qweight.device and x.dtype == torch.bfloat16
            and x.shape[-1] == layer.in_features and not torch.is_autocast_enabled('cuda'),
            'Invalid Qwen activation')
    m = x.numel()//layer.in_features
    require(1 <= m <= 512, 'Unsupported chunk')
    category = 'full' if m == 512 else 'decode' if m == 1 else 'tail'

    def convert(source):
        layer.audit['encode_'+category] += 1
        matrix = source.reshape(m,-1).contiguous()
        if layer.native:
            return native_encode(matrix)
        from experiments.native_ptq.kernels import encode
        return encode(matrix)

    a,r = layer.inputs.get(layer.index,x,convert) if layer.mode == 'shared' else convert(x)
    y = native_reference(a,r,layer) if layer.mode == 'oracle' else scaled(a,r,layer)
    layer.audit[category] += 1
    return y.reshape(*x.shape[:-1],layer.out_features)


class ToolkitLinear(torch.nn.Module):
    """LightCompress permits -128. Preserve all codes including the negative endpoint."""
    def __init__(self, packed, inputs, index, audit):
        super().__init__()
        q,s,bias = packed
        self.out_features,self.in_features = q.shape
        require(q.dtype==torch.int8 and q.is_contiguous() and s.dtype==torch.float32
                and s.shape==(len(q),) and s.is_contiguous() and torch.isfinite(s).all() and (s>0).all()
                and (bias is None or (bias.dtype==torch.bfloat16 and bias.shape==s.shape
                                      and torch.isfinite(bias).all())), 'Invalid LightCompress buffers')
        for name,value in zip(('qweight','scales','bias'),packed,strict=True):
            self.register_buffer(name,value)
        self.native,self.inputs,self.index,self.audit = True,inputs,index,audit
        self.mode = None

    def forward(self,x):
        require(self.mode in ('shared','independent','oracle'),'Unbound LightCompress projection')
        return forward(self,x)


def install_toolkit(model,buffers):
    modules = projections(model)
    require(len(buffers)==len(modules)==196,'Toolkit projection coverage')
    audit = Counter()
    i = 0
    for block in model.model.language_model.layers:
        for branch,names in ptq.GROUPS:
            parent = getattr(block,branch)
            inputs = ptq.Inputs(len(names))
            for j,name in enumerate(names):
                old = getattr(parent,name)
                require(old is modules[i] and type(old) is torch.nn.Linear
                        and old.weight.shape==buffers[i][0].shape and old.weight.dtype==torch.bfloat16,
                        'Wrong Qwen target')
                layer = ToolkitLinear(buffers[i],inputs,j,audit)
                setattr(parent,name,layer.to(old.weight.device).eval())
                i += 1
    return audit


@contextmanager
def bind(model, choices, arm, mode='shared'):
    if arm=='llmc_cutlass':
        layers = projections(model)
        require(all(type(m) is ToolkitLinear and m.mode is None for m in layers),'Wrong toolkit graph')
        try:
            for m in layers:
                m.mode = mode
            yield
            require(all(m.inputs.index==0 for m in layers),'Incomplete toolkit group')
        finally:
            for m in layers:
                m.mode = None
                m.inputs.clear()
        return
    with ptq.dispatch(model,choices,mode), ExitStack() as stack:
        if arm.endswith('_cutlass'):
            for layer in projections(model):
                require('forward' not in vars(layer), 'Unexpected preinstalled dispatch')
                layer.native = False
                layer.forward = MethodType(forward,layer)
                stack.callback(delattr,layer,'forward')
                stack.callback(delattr,layer,'native')
        yield


def screen(model, inputs, choices, binary_symbols, root):
    """First-layer real data, both orders. Profile launches outside event intervals."""
    from experiments.native_ptq import kernels
    layers = projections(model)[:7]
    rows, launches, triton = [], {}, set()
    for m in ROWS:
        xs = arguments(inputs,m)
        codes = [kernels.encode(x) for x in xs]
        for layer,x,(a,r) in zip(layers,xs,codes,strict=True):
            expected = arithmetic.reference(x,layer.qweight,layer.scales,layer.bias)
            y,compiled = kernels.project(a,r,layer,choices[layer.name])
            triton.add(ptq.proof(compiled))
            require(torch.equal(expected,y) and torch.equal(expected,scaled(a,r,layer)),
                    'Real CUTLASS/Triton arithmetic mismatch')
            an,rn = native_encode(x)
            require(torch.isfinite(rn).all() and (rn>=0).all()
                    and torch.equal(scaled(an,rn,layer),native_reference(an,rn,layer)),
                    'Native converter projection mismatch')
            key = f'{m}-{layer.name}-{int(layer.bias is not None)}'
            if key not in launches:
                launches[key] = ops.trace(lambda: scaled(a,r,layer),list(binary_symbols),root/(key+'.json'))

        def group(path):
            results = []
            for i,(x,layer) in enumerate(zip(xs,layers,strict=True)):
                if path.endswith('_dot'):
                    a,r = codes[i]
                elif i in (0,3,4,6):
                    a,r = native_encode(x) if path == 'native' else kernels.encode(x)
                if path.startswith('triton'):
                    results.append(kernels.project(a,r,layer,choices[layer.name])[0])
                else:
                    results.append(scaled(a,r,layer))
            return results

        paths = ['triton_dot','cutlass_dot','triton','cutlass','native']
        for order,sequence in enumerate((paths,paths[::-1])):
            rows.append(dict(m=m,order=order,ms={k:samples(lambda: group(k)) for k in sequence}))
    return dict(rows=rows,launches=launches,triton=sorted(triton))


@contextmanager
def layer_hashes(model, enabled):
    """Only the short, untimed gate copies per-layer outputs to the host."""
    import hashlib
    values = []
    def record(layer,args,out):
        tensor = out[0] if isinstance(out,tuple) else out
        values.append(hashlib.sha256(tensor.detach().contiguous().view(torch.uint8).cpu().numpy()).hexdigest())
    with ExitStack() as stack:
        if enabled:
            for layer in model.model.language_model.layers:
                stack.enter_context(layer.register_forward_hook(record))
        yield values


@contextmanager
def endpoints(model, arm, enabled):
    """Count extreme activation codes once per input group outside timed windows."""
    totals = dict(values=0,low=0,high=0)
    def inspect(layer,args):
        from experiments.native_ptq.kernels import encode
        x = args[0].reshape(-1,layer.in_features).contiguous()
        native = arm=='llmc_cutlass'
        a,_ = native_encode(x) if native else encode(x)
        totals['values'] += a.numel()
        totals['low'] += int((a==(-128 if native else -127)).sum())
        totals['high'] += int((a==127).sum())
    with ExitStack() as stack:
        if enabled:
            for layer in projections(model):
                if layer.index==0:
                    stack.enter_context(layer.register_forward_pre_hook(inspect))
        yield totals

