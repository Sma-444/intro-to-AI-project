"""Estimate reference-caption fluency from genuine and out-of-fold training sentences."""

import argparse
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from caption import PAD, UNK, read_labels, training_text
from denoise import semantic_groups


class StyleNet(nn.Module):
    def __init__(self, words, width=96):
        super().__init__()
        self.word = nn.Embedding(words, width, padding_idx=PAD)
        self.group = nn.Embedding(20, width)
        self.conv = nn.ModuleList(
            [nn.Conv1d(width, width, w, padding=w // 2) for w in (3, 5, 7)]
        )
        self.read = nn.Sequential(
            nn.LayerNorm(6 * width + 3),
            nn.Linear(6 * width + 3, 128),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(128, 1),
        )

    def forward(self, seq, groups):
        use = (
            seq
            if not self.training
            else seq.masked_fill(
                (torch.rand(seq.shape, device=seq.device) < 0.20) & (seq > UNK), UNK
            )
        )
        z = (self.word(use) + self.group(groups[seq])).transpose(1, 2)
        valid = seq != PAD
        values = []
        for kernel in self.conv:
            h = F.gelu(kernel(z))
            values.extend(
                [
                    h.masked_fill(~valid[:, None], -100.0).amax(2),
                    (h * valid[:, None]).sum(2) / valid.sum(1, keepdim=True),
                ]
            )
        content = seq > UNK
        equality = (
            (seq[:, :, None] == seq[:, None, :])
            & content[:, :, None]
            & content[:, None, :]
        )
        duplicates = equality.tril(-1).any(2).sum(1) / content.sum(1).clamp_min(1)
        adjacent = (seq[:, 1:] == seq[:, :-1]) & content[:, 1:]
        stats = torch.stack([valid.sum(1) / 20, duplicates, adjacent.any(1).float()], 1)
        return self.read(torch.cat([*values, stats], 1)).squeeze(-1)


class StyleScorer:
    def __init__(self, obj, device):
        self.net = StyleNet(**obj["config"]).to(device).eval()
        self.net.load_state_dict(obj["state"])
        self.groups = obj["groups"].to(device)

    def score(self, ids):
        n, k, l = ids.shape
        seq = F.pad(ids.flatten(0, 1), (0, 34 - l))
        return torch.cat([self.net(t, self.groups) for t in seq.split(256)]).reshape(
            n, k
        )


def run(a):
    torch.manual_seed(58632)
    ids = sorted(p.stem for p in (a.data / "Training").glob("*.jpg"))
    vocab, truth, _ = training_text(read_labels(a.data, "Training", ids))
    folds = [torch.load(p, map_location="cpu") for p in a.folds]
    order = torch.cat([q["index"] for q in folds])
    assert torch.equal(order.sort().values, torch.arange(len(ids)))
    made = torch.cat([q["seq"][:, :32] for q in folds])[order.argsort()].long()
    # Match identical training strings before assigning generated examples a label.
    _, mapping = torch.unique(
        torch.cat([truth, made.flatten(0, 1)]), dim=0, return_inverse=True
    )
    positive = (
        torch.isin(mapping[len(ids) :], mapping[: len(ids)])
        .reshape(len(ids), -1)
        .cuda()
    )
    made = made.cuda()
    truth = truth.cuda()
    groups = semantic_groups(vocab).cuda()
    cfg = dict(words=len(vocab))
    model = StyleNet(**cfg).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.0006, weight_decay=0.04)
    a.out.mkdir(parents=True, exist_ok=True)
    for e in range(1, a.epochs + 1):
        total = 0.0
        for ix in torch.randperm(len(ids), device="cuda").split(a.batch):
            n = len(ix)
            j = torch.randint(32, (n,), device="cuda")
            # A second negative preserves almost the entire authentic caption.
            damaged = truth[ix].clone()
            length = (damaged != PAD).sum(1)
            pos = (torch.rand(n, device="cuda") * (length - 4).clamp_min(1)).long() + 1
            ixrow = torch.arange(n, device="cuda")
            u = torch.rand(n, device="cuda")
            left = damaged[ixrow, pos].clone()
            right = damaged[ixrow, pos + 1].clone()
            damaged[ixrow, pos] = torch.where(u < 0.50, right, left)
            damaged[ixrow, pos + 1] = torch.where(
                u < 0.25, left, torch.where(u < 0.75, right, left)
            )
            seq = torch.cat([truth[ix], made[ix, j], damaged])
            label = torch.cat(
                [
                    torch.full((n,), 0.96, device="cuda"),
                    0.08 + 0.82 * positive[ix, j],
                    torch.where((damaged == truth[ix]).all(1), 0.96, 0.12),
                ]
            )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(seq, groups).float()
                loss = F.binary_cross_entropy_with_logits(logits, label)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            total += loss.detach() * n
        print(e, float(total / len(ids)), flush=True)
        if e in (8, 16, a.epochs):
            torch.save(
                dict(
                    config=cfg,
                    state={
                        k: v.detach().cpu().half()
                        for k, v in model.state_dict().items()
                    },
                    groups=groups.cpu(),
                ),
                a.out / f"style{e}.pt",
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--folds", nargs="+", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--batch", type=int, default=384)
    run(p.parse_args())
