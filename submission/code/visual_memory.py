"""Store training-image neighbors in visual and caption-supervised subspaces."""

import argparse
from pathlib import Path
import torch
from torch.nn import functional as F
from caption import training_text, read_labels
from decoding import words_vector
from neighbors import pooled


def fit(a):
    torch.manual_seed(28634)
    dev = torch.device("cuda")
    source = torch.load(a.cache / "Training.pt", map_location="cpu")
    texts = read_labels(a.data, "Training", source["ids"])
    _, ids, idf = training_text(texts)
    x = torch.cat([pooled(z.to(dev)) for z in source["features"].split(256)])
    mean = x.mean(0)
    x -= mean
    _, s, v = torch.pca_lowrank(x, q=288, center=False, niter=5)
    basis = v / s.sqrt().clamp_min(0.005)
    xp = x @ basis
    y = words_vector(ids.to(dev), idf.to(dev))
    y -= y.mean(0)
    _, _, vo = torch.pca_lowrank(y, q=128, center=False, niter=5)
    gram = xp.T @ xp
    gram.diagonal().add_(0.15)
    coef = torch.cholesky_solve(xp.T @ (y @ vo), torch.linalg.cholesky(gram))
    proj = torch.cat([basis[:, :112], basis @ coef], 1).half()
    q = x @ proj.float()
    q = torch.cat([F.normalize(q[:, :112]), F.normalize(q[:, 112:])], 1)
    scale = q.abs().amax(1, keepdim=True).clamp_min(0.0001) / 127
    keys = (q / scale).round().to(torch.int8)
    _, index = torch.unique(ids, dim=0, return_inverse=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        dict(
            mean=mean.cpu().half(),
            proj=proj.cpu(),
            keys=keys.cpu(),
            index=index.short(),
        ),
        a.out,
    )


class VisualMemory:
    def __init__(self, o, device):
        self.mean = o["mean"].to(device).float()
        self.proj = o["proj"].to(device).float()
        self.keys = F.normalize(o["keys"].to(device).float())
        self.index = o["index"].to(device).long()

    def similarity(self, x):
        q = (pooled(x) - self.mean) @ self.proj
        return (
            F.normalize(
                torch.cat([F.normalize(q[:, :112]), F.normalize(q[:, 112:])], 1)
            )
            @ self.keys.T
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("data", "cache", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    fit(p.parse_args())
