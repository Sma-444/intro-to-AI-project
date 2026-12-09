"""Visual nearest-neighbor memory fitted on training images."""

import torch
from torch.nn import functional as F


def pooled(x):
    return torch.cat(
        [F.normalize(x[:, 0].float()), F.normalize(x[:, 1:].float().mean(1))], 1
    )


def fit_memory(features, seqs, rank=160):
    device = features.device
    vectors = pooled(features)
    center = vectors.mean(0)
    _, s, basis = torch.pca_lowrank(vectors - center, q=rank, center=False, niter=4)
    basis = basis / s.sqrt().clamp_min(0.001)
    desc = F.normalize((vectors - center) @ basis)
    scale = desc.abs().amax(1, keepdim=True).clamp_min(1e-5) / 127
    return dict(
        center=center.cpu(),
        basis=basis.cpu().half(),
        scale=scale.cpu().half(),
        keys=(desc / scale).round().to(torch.int8).cpu(),
        seqs=seqs.short().cpu(),
    )


def lookup(x, memory, k):
    vectors = F.normalize((pooled(x) - memory["center"]) @ memory["basis"].float())
    keys = F.normalize(memory["keys"].float() * memory["scale"])
    vals, indices = (vectors @ keys.T).topk(k)
    return vals, memory["seqs"][indices].long()
