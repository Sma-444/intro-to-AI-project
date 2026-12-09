"""An image-text matching model trained exclusively on course training pairs."""

import argparse
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from caption import LIMIT, PAD, read_labels, training_text


class Verifier(nn.Module):
    def __init__(self, in_dim, words, width=160):
        super().__init__()
        self.image = nn.Sequential(
            nn.LayerNorm(in_dim), nn.Linear(in_dim, width), nn.LayerNorm(width)
        )
        self.word = nn.Embedding(words, width, padding_idx=PAD)
        self.pos = nn.Parameter(torch.randn(1, LIMIT, width) * 0.02)
        self.text = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                width,
                5,
                width * 3,
                0.18,
                batch_first=True,
                norm_first=True,
                activation="gelu",
            ),
            2,
            nn.LayerNorm(width),
            enable_nested_tensor=False,
        )
        self.vision_pool = nn.Linear(2 * width, width)
        self.compare = nn.Sequential(
            nn.Linear(4 * width, width),
            nn.GELU(),
            nn.Dropout(0.18),
            nn.Linear(width, 1),
        )

    def encode_image(self, vision):
        tokens = self.image(vision.float())
        pool = self.vision_pool(torch.cat([tokens[:, 0], tokens[:, 1:].mean(1)], -1))
        return F.normalize(pool), tokens

    def encode_text(self, ids):
        valid = ids != PAD
        tokens = self.text(
            self.word(ids) + self.pos[:, : ids.size(1)], src_key_padding_mask=~valid
        )
        return F.normalize(
            (tokens * valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True)
        ), tokens

    def pair(self, v, region, t, words, valid):
        evidence = F.normalize(words, dim=-1) @ F.normalize(region, dim=-1).transpose(
            -2, -1
        )
        attended = (evidence * 8.0).softmax(-1) @ region
        local = (attended * words * valid.unsqueeze(-1)).sum(1) / valid.sum(
            1, keepdim=True
        )
        return self.compare(torch.cat([v, t, v * t * 10.0, local], dim=-1)).squeeze(-1)

    def score(self, x, seq):
        v, region = self.encode_image(x)
        n, k, length = seq.shape
        flat = seq.reshape(-1, length)
        t, words = self.encode_text(flat)
        v = v.repeat_interleave(k, 0)
        region = region.repeat_interleave(k, 0)
        logit = self.pair(v, region, t, words, flat != PAD)
        return ((v * t).sum(-1) + 0.08 * logit).reshape(n, k)


def fit(a):
    torch.manual_seed(a.seed)
    d = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = torch.load(a.cache / "Training.pt", map_location="cpu")
    visual = data["features"].to(d)
    flip_path = a.cache / "flip.pt"
    flipped = (
        torch.load(flip_path, map_location="cpu").to(d) if flip_path.exists() else None
    )
    captions = read_labels(a.data, "Training", data["ids"])
    vocab, ids, idf = training_text(captions)
    ids, idf = ids.to(d), idf.to(d)
    allow = torch.tensor(
        [not {"left", "right"}.intersection(c.lower().split()) for c in captions],
        device=d,
    )
    bow = torch.zeros(len(ids), len(vocab), device=d).scatter_(1, ids, 1.0) * idf
    bow = F.normalize(bow)
    cfg = dict(in_dim=visual.shape[-1], words=len(vocab))
    model = Verifier(**cfg).to(d)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.025)
    nsteps = math.ceil(len(ids) / a.batch)
    a.out.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, a.epochs + 1):
        total = 0.0
        for j, ix in enumerate(torch.randperm(len(ids), device=d).split(a.batch)):
            t = epoch - 1 + j / nsteps
            opt.param_groups[0]["lr"] = (
                0.0008
                * min(1, (t + 1 / nsteps) / 2)
                * (0.12 + 0.88 * (1 + math.cos(math.pi * t / a.epochs)) / 2)
            )
            x = visual[ix]
            if flipped is not None:
                alt = ((torch.rand(len(ix), device=d) < 0.5) & allow[ix])[:, None, None]
                x = torch.where(alt, flipped[ix], x)
            seq = ids[ix]
            seq = seq[:, : (seq != PAD).sum(1).max().item()]
            valid = seq != PAD
            # Near-identical training captions share some retrieval target mass.
            overlap = (bow[ix] @ bow[ix].T).clamp(0, 1)
            target = (overlap / 0.075).softmax(1)
            with torch.autocast(d.type, dtype=torch.bfloat16, enabled=d.type == "cuda"):
                v, regions = model.encode_image(x)
                text, words = model.encode_text(seq)
                logits = (v @ text.T).float() / 0.07
                loss = (
                    -(target * (logits.log_softmax(1) + logits.T.log_softmax(1)))
                    .sum(1)
                    .mean()
                    / 2
                )
                # Sample confusing alternative captions; lexical overlap supplies a graded label.
                prob = (logits.detach() * 0.65).softmax(1)
                prob.fill_diagonal_(0)
                neg = prob.multinomial(1).squeeze(1)
                pos = model.pair(v, regions, text, words, valid)
                alt = model.pair(v, regions, text[neg], words[neg], valid[neg])
                y = overlap[torch.arange(len(ix), device=d), neg].square()
                loss = loss + 0.35 * (
                    F.softplus(-pos.float()).mean()
                    + F.binary_cross_entropy_with_logits(alt.float(), y)
                )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            total += loss.detach() * len(ix)
        print(epoch, float(total / len(ids)), flush=True)
        if epoch in (12, 24, a.epochs):
            torch.save(
                dict(
                    config=cfg,
                    state={
                        k: v.detach().cpu().half()
                        for k, v in model.state_dict().items()
                    },
                ),
                a.out / f"verify{epoch}.pt",
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("data", "cache", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--batch", type=int, default=384)
    p.add_argument("--epochs", type=int, default=36)
    p.add_argument("--seed", type=int, default=7305)
    fit(p.parse_args())
