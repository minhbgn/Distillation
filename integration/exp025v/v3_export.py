"""CPU-only bridge run with the reviewed LLMC export interpreter, one block at a time."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'reproduction/LLMC'))


def fold_block(tensors, sq, quant, packer):
    import torch
    from torch import nn
    result = {}
    # The adapter selects the two known RMSNorm groups explicitly. No Q/K norm folds.
    layers = []
    for i in range(7):
        module = nn.Module()
        module.weight = nn.Parameter(tensors[f'w{i}'],requires_grad=False)
        layers.append(module)
    for j,indices in enumerate(((0,1,2),(4,5))):
        norm = nn.Module()
        norm.weight = nn.Parameter(tensors[f'n{j}'],requires_grad=False)
        consumers = [layers[i] for i in indices]
        scales = sq.search_scale_subset(consumers,[tensors[f'x{j}']])
        if not torch.isfinite(scales).all() or not (scales > 0).all():
            raise ValueError('Invalid LLMC factors')
        sq.scale_ln_fcs(norm,consumers,scales)
        result[f'n{j}'] = norm.weight.detach()
        result[f'd{j}'] = scales
    for i,layer in enumerate(layers):
        q,s = packer.quant_pack(layer,lambda m:quant.real_quant_weight_dynamic(m.weight),
                                {'weight':{'granularity':'per_channel'}})
        result[f'q{i}'] = q
        result[f's{i}'] = s.reshape(-1).float()
    return result


def export(folder):
    import torch
    from safetensors.torch import load_file,save_file
    from experiments.exp025v.environment import inventory
    from experiments.exp025v.contracts import write
    from llmc.compression.quantization import SmoothQuant,IntegerQuantizer
    from llmc.compression.quantization.module_utils import VllmRealQuantLinear

    env = inventory('export')
    if env['errors'] or torch.cuda.is_available():
        raise ValueError('Require isolated LLMC export environment with hidden GPUs')
    class FromMaxima(SmoothQuant):
        # The maxima came from the actual multimodal Qwen forwards. There is no text replay.
        def __init__(self):
            self.alpha = .5

        def get_act_scale(self,tensors):
            return tensors[0]

    torch.set_grad_enabled(False)
    quant = IntegerQuantizer(8,True,'per_channel')
    sq = FromMaxima()
    for i in range(28):
        block = load_file(str(folder/f'input-{i}.safetensors'))
        result = fold_block(block,sq,quant,VllmRealQuantLinear)
        save_file(result,str(folder/f'output-{i}.safetensors'))
    write(folder/'export.json',env)


if __name__ == '__main__':
    export(Path(sys.argv[1]))

