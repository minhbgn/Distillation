"""Isolated CPU process. Keep V3's fold and pack arithmetic for either decoder depth."""
from pathlib import Path
import sys


def export(folder, depth, packages):
    # Running this file directly keeps GRACE off the export interpreter's path.
    from v3_export import fold_block
    import torch
    from safetensors.torch import load_file, save_file
    from experiments.exp025v.environment import inventory
    from experiments.exp025v.contracts import require, write
    from llmc.compression.quantization import SmoothQuant, IntegerQuantizer
    from llmc.compression.quantization.module_utils import VllmRealQuantLinear

    env = inventory('export')
    require(depth in (28, 36) and not env['errors'] and env['package_digest'] == packages
            and not torch.cuda.is_available(), 'Wrong export environment')

    class FromMaxima(SmoothQuant):
        def __init__(self):
            self.alpha = .5

        def get_act_scale(self, tensors):
            return tensors[0]

    torch.set_grad_enabled(False)
    sq = FromMaxima()
    quant = IntegerQuantizer(8, True, 'per_channel')
    for i in range(depth):
        block = load_file(str(folder/f'input-{i}.safetensors'))
        result = fold_block(block, sq, quant, VllmRealQuantLinear)
        save_file(result, str(folder/f'output-{i}.safetensors'))
        del block, result
    write(folder/'export.json', env)


if __name__ == '__main__':
    export(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
