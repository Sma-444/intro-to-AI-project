"""Learn an implicit image-caption reward by preferring better out-of-fold alternatives."""

import argparse
from pathlib import Path
import torch
from torch.nn import functional as F
from caption import PAD, read_labels, training_text
from decoding import restore_heads
from oof_grader import utilities


def likelihood(net, x, seq):
    n, k, l = seq.shape
    rep = net.visual(x)[:, None].expand(-1, k, -1, -1).flatten(0, 1)
    flat = seq.flatten(0, 1)
    target = flat[:, 1:]
    logit = net.language(rep, flat[:, :-1]).float()
    lp = logit.log_softmax(-1).gather(-1, target[:, :, None]).squeeze(-1)
    return (
        (lp * (target != PAD)).sum(1) / (target != PAD).sum(1).clamp_min(1)
    ).reshape(n, k)


class PreferenceScorer:
    def __init__(self, obj, device):
        head = dict(config=obj["config"], head=obj["state"])
        self.net = restore_heads([head], device)[0]

    def score(self, x, seq):
        return torch.cat([likelihood(self.net, x, t) for t in seq.split(8, 1)], 1)


def run(a):
    d = torch.device("cuda")
    torch.manual_seed(29415)
    cache = torch.load(a.cache / "Training.pt", map_location="cpu")
    x = cache["features"].to(d)
    caption = read_labels(a.data, "Training", cache["ids"])
    vocab, ids, idf = training_text(caption)
    spec = torch.load(a.head, map_location="cpu")
    assert vocab == spec["vocab"]
    fixed = restore_heads([spec], d)[0].requires_grad_(False)
    net = restore_heads([spec], d)[0]
    folds = [torch.load(p, map_location="cpu") for p in a.folds]
    order = torch.cat([f["index"] for f in folds])
    assert torch.equal(order.sort().values, torch.arange(len(ids)))
    seq = torch.cat([f["seq"] for f in folds])[order.argsort()].long()
    seq = torch.cat([seq, ids[:, None]], 1)
    targets = utilities(seq, ids, idf.to(d), vocab, a.teachers, d) @ torch.tensor(
        [0.50, 0.22, 0.28], device=d
    )
    seq = seq.to(d)
    base = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for ix in torch.arange(len(ids), device=d).split(64):
            base.append(
                torch.cat([likelihood(fixed, x[ix], s) for s in seq[ix].split(6, 1)], 1)
            )
    base = torch.cat(base)
    opt = torch.optim.AdamW(net.parameters(), lr=0.00008, weight_decay=0.035)
    a.out.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, a.epochs + 1):
        total = 0
        for ix in torch.randperm(len(ids), device=d).split(a.batch):
            n = len(ix)
            k = 6
            choices = torch.randint(seq.size(1), (n, k), device=d)
            choices[:, -1] = seq.size(1) - 1
            selected = seq[ix[:, None], choices]
            selected = selected[:, :, : int((selected != PAD).sum(2).max())]
            target = targets[ix[:, None], choices]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                net.eval()
                reward = likelihood(net, x[ix], selected) - base[ix[:, None], choices]
                gaps = reward[:, :, None] - reward[:, None, :]
                target_gap = target[:, :, None] - target[:, None, :]
                loss = F.binary_cross_entropy_with_logits(
                    gaps * 5, (target_gap * 6).sigmoid()
                )
                loss += (
                    0.16
                    * F.smooth_l1_loss(
                        reward - reward.mean(1, keepdim=True),
                        1.2 * (target - target.mean(1, keepdim=True)),
                        beta=0.1,
                    )
                    + 0.03 * reward.square().mean()
                )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5)
            opt.step()
            total += loss.detach() * n
        print(epoch, float(total / len(ids)), flush=True)
        if epoch in (4, 10, a.epochs):
            torch.save(
                dict(
                    config=spec["config"],
                    state={
                        k: v.detach().cpu().half() for k, v in net.state_dict().items()
                    },
                ),
                a.out / f"pref{epoch}.pt",
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("data", "cache", "head", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    for key in ("folds", "teachers"):
        p.add_argument("--" + key, type=Path, nargs="+", required=True)
    p.add_argument("--epochs", type=int, default=16)
    p.add_argument("--batch", type=int, default=160)
    run(p.parse_args())
