"""Caption-supervised low-rank updates to the final visual transformer blocks."""

import math
from contextlib import contextmanager
import torch
from torch import nn
from torch.nn.utils import parametrize


class Update(nn.Module):
    def __init__(self, weight, rank):
        super().__init__()
        self.left = nn.Parameter(weight.new_zeros(weight.shape[0], rank))
        self.right = nn.Parameter(weight.new_empty(rank, weight.shape[1]))
        nn.init.kaiming_uniform_(self.right, a=math.sqrt(5))

    def forward(self, weight):
        return weight + self.left @ self.right


def install(model, depth, rank):
    blocks = model.blocks if hasattr(model, "caption_config") else model.encoder.layer
    paths = {id(module): name for name, module in model.named_modules()}
    updates = {}
    for block in blocks[-depth:]:
        for layer in list(block.modules()):
            if isinstance(layer, nn.Linear):
                update = Update(layer.weight, rank)
                parametrize.register_parametrization(layer, "weight", update)
                updates[paths[id(layer)]] = update
    return updates


def save_updates(updates):
    return {
        name: {k: v.detach().cpu().half() for k, v in m.state_dict().items()}
        for name, m in updates.items()
    }


@contextmanager
def adapted(model, updates):
    originals = {}
    with torch.no_grad():
        for name, state in updates.items():
            layer = model.get_submodule(name)
            originals[name] = layer.weight.detach().clone()
            left, right = (state[k].to(layer.weight) for k in ("left", "right"))
            layer.weight.add_(left @ right)
    try:
        yield model
    finally:
        with torch.no_grad():
            for name, value in originals.items():
                model.get_submodule(name).weight.copy_(value)
