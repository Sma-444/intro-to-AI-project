"""Compare captions that differ on a few words using localized visual evidence."""

import argparse
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from caption import PAD, read_labels, training_text
from oof_grader import utilities
from concepts import ROOT
from roles import HUMAN


class PairJudge(nn.Module):
    def __init__(self, in_dim, words, width=160):
        super().__init__()
        self.visual = nn.Sequential(
            nn.LayerNorm(in_dim), nn.Linear(in_dim, width), nn.LayerNorm(width)
        )
        self.word = nn.Embedding(words, width, padding_idx=PAD)
        self.pos = nn.Parameter(torch.randn(1, 34, width) * 0.02)
        self.block = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(
                width,
                5,
                3 * width,
                0.19,
                batch_first=True,
                norm_first=True,
                activation="gelu",
            ),
            1,
            nn.LayerNorm(width),
        )
        self.read = nn.Sequential(
            nn.Linear(4 * width, width),
            nn.GELU(),
            nn.Dropout(0.23),
            nn.Linear(width, 1),
        )

    def encode(self, x, ids):
        n, k, l = ids.shape
        ix = ids.flatten(0, 1)
        z = self.word(ix) + self.pos[:, :l]
        mem = self.visual(x.float())[:, None].expand(-1, k, -1, -1).flatten(0, 1)
        z = self.block(z, mem, tgt_key_padding_mask=ix == PAD).reshape(n, k, l, -1)
        return z

    def compare(self, a, b, ha, hb, idf):
        overlap = (a[:, :, :, None] == b[:, :, None, :]).any(-1)

        def weighted(h, w):
            return (h * w[:, :, :, None]).sum(2) / w.sum(2, keepdim=True).clamp_min(
                0.01
            )

        own = idf[a].sqrt()
        other = idf[b].sqrt()
        different = weighted(ha, own * (~overlap))
        summary = weighted(ha, own)
        opp = weighted(hb, other)
        return self.read(
            torch.cat([different, summary, summary - opp, summary * opp], -1)
        ).squeeze(-1)

    def margin(self, a, b, ha, hb, idf):
        return self.compare(a, b, ha, hb, idf) - self.compare(b, a, hb, ha, idf)


class PairScorer:
    def __init__(self, state, device):
        self.net = PairJudge(**state["config"]).to(device).eval()
        self.net.load_state_dict(state["state"])
        self.idf = state["idf"].to(device)

    def score(self, x, ids):
        h = self.net.encode(x, ids)
        votes = 0
        for shift in range(1, ids.size(1)):
            votes += self.net.margin(
                ids, ids.roll(shift, 1), h, h.roll(shift, 1), self.idf
            )
        return votes / max(1, ids.size(1) - 1)


def run(a):
    d = torch.device("cuda")
    torch.manual_seed(a.seed)
    src = torch.load(a.cache / "Training.pt", map_location="cpu")
    x = src["features"].to(d)
    flip = torch.load(a.cache / "flip.pt", map_location="cpu").to(d)
    text = read_labels(a.data, "Training", src["ids"])
    vocab, ids, idf = training_text(text)
    allowed = torch.tensor(
        [not {"left", "right"}.intersection(t.lower().split()) for t in text], device=d
    )
    human = torch.tensor(
        [any(ROOT.get(w, w) in HUMAN for w in t.lower().split()) for t in text],
        device=d,
    )
    files = [torch.load(f, map_location="cpu") for f in a.folds]
    order = torch.cat([s["index"] for s in files])
    assert torch.equal(order.sort().values, torch.arange(len(ids)))
    candidates = torch.cat([s["seq"] for s in files])[order.argsort()].long()
    # Include grammatically correct alternatives matched on common words.
    from decoding import words_vector

    bow = words_vector(ids.to(d), idf.to(d))
    neighbor = []
    for i in range(0, len(ids), 256):
        scores = bow[i : i + 256] @ bow.T
        scores[scores > 0.99] = -1
        neighbor.append(scores.topk(18).indices[:, [1, 4, 8, 15]].cpu())
    near = ids[torch.cat(neighbor)]
    candidates = torch.cat([candidates, near, ids[:, None]], 1)
    utility = utilities(candidates, ids, idf.to(d), vocab, a.teacher, d)
    utility = utility @ torch.tensor([0.48, 0.24, 0.28], device=d)
    candidates = candidates.to(d)
    idf = idf.to(d)
    cfg = dict(in_dim=x.size(-1), words=len(vocab))
    net = PairJudge(**cfg).to(d)
    teacher = torch.load(a.teacher[0], map_location="cpu")
    with torch.no_grad():
        net.word.weight.copy_(teacher["state"]["word.weight"])
    opt = torch.optim.AdamW(net.parameters(), lr=0.00055, weight_decay=0.035)
    a.out.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, a.epochs + 1):
        order = torch.randperm(len(ids), device=d)
        if a.human:
            extra = order[human[order]]
            order = torch.cat([order, extra, extra])
            order = order[torch.randperm(len(order), device=d)]
        warm = min(1, epoch / 2)
        opt.param_groups[0]["lr"] = (
            0.0005
            * warm
            * (
                0.16
                + 0.84
                * (
                    1
                    + __import__("math").cos(
                        __import__("math").pi * (epoch - 1) / a.epochs
                    )
                )
                / 2
            )
        )
        total = 0.0
        for ix in order.split(a.batch):
            n = len(ix)
            picks = torch.randint(candidates.size(1), (n, 8), device=d)
            picks[:, -1] = candidates.size(1) - 1
            seq = candidates[ix[:, None], picks]
            seq = seq[:, :, : int((seq != PAD).sum(-1).max())]
            y = utility[ix[:, None], picks]
            xs = torch.where(
                ((torch.rand(n, device=d) < 0.5) & allowed[ix])[:, None, None],
                flip[ix],
                x[ix],
            )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = net.encode(xs, seq)
                loss = 0.0
                for shift in (1, 3):
                    margin = net.margin(
                        seq, seq.roll(shift, 1), h, h.roll(shift, 1), idf
                    ).float()
                    diff = y - y.roll(shift, 1)
                    loss += F.smooth_l1_loss(margin, diff, beta=0.12)
                    loss += 0.18 * F.binary_cross_entropy_with_logits(
                        margin * 8, (diff * 8).sigmoid()
                    )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            total += loss.detach() * n
        print(epoch, float(total / len(order)), flush=True)
        if epoch in (12, 24, a.epochs):
            torch.save(
                dict(
                    config=cfg,
                    state={
                        k: v.detach().cpu().half() for k, v in net.state_dict().items()
                    },
                    idf=idf.cpu(),
                ),
                a.out / f"p{epoch}.pt",
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("data", "cache", "out"):
        p.add_argument("--" + k, required=True, type=Path)
    for k in ("teacher", "folds"):
        p.add_argument("--" + k, required=True, nargs="+", type=Path)
    p.add_argument("--batch", type=int, default=192)
    p.add_argument("--epochs", type=int, default=32)
    p.add_argument("--seed", type=int, default=52812)
    p.add_argument("--human", action="store_true")
    run(p.parse_args())
