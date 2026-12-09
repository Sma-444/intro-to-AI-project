"""Predict agreement with a course caption using synthetic training-only caption pairs."""

import argparse
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from caption import PAD, read_labels, training_text
from decoding import words_vector
from verifier import Verifier


class Grader(nn.Module):
    def __init__(self, in_dim, words, width=192):
        super().__init__()
        self.vision = nn.Sequential(
            nn.LayerNorm(in_dim), nn.Linear(in_dim, width), nn.LayerNorm(width)
        )
        self.word = nn.Embedding(words, width, padding_idx=PAD)
        self.pos = nn.Parameter(torch.randn(1, 34, width) * 0.02)
        self.cross = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(
                width,
                6,
                3 * width,
                0.22,
                batch_first=True,
                norm_first=True,
                activation="gelu",
            ),
            2,
            nn.LayerNorm(width),
        )
        self.regress = nn.Sequential(
            nn.Linear(3 * width, width),
            nn.GELU(),
            nn.Dropout(0.22),
            nn.Linear(width, 3),
        )
        self.visual_words = nn.Linear(width, words)

    def score(self, features, ids, return_all=False):
        memory = self.vision(features.float())
        n, k, l = ids.shape
        seq = ids.reshape(-1, l)
        valid = seq != PAD
        text = self.word(seq) + self.pos[:, :l]
        visible = memory[:, None].expand(-1, k, -1, -1).flatten(0, 1)
        h = self.cross(text, visible, tgt_key_padding_mask=~valid)
        pooled = (h * valid[:, :, None]).sum(1) / valid.sum(1, keepdim=True)
        y = self.regress(torch.cat([h[:, 0], pooled, visible[:, 0]], 1)).reshape(
            n, k, 3
        )
        if return_all:
            return y, self.visual_words(memory[:, 0] + memory[:, 1:].mean(1))
        return y.mean(-1)


@torch.no_grad()
def teacher_text(net, ids):
    return torch.cat([net.encode_text(s)[0] for s in ids.split(512)])


def fit(a):
    d = torch.device("cuda")
    torch.manual_seed(a.seed)
    data = torch.load(a.cache / "Training.pt", map_location="cpu")
    visual = data["features"].to(d)
    flip = torch.load(a.cache / "flip.pt", map_location="cpu").to(d)
    text = read_labels(a.data, "Training", data["ids"])
    vocab, ids, idf = training_text(text)
    ids, idf = ids.to(d), idf.to(d)
    allow = torch.tensor(
        [not {"left", "right"}.intersection(c.lower().split()) for c in text], device=d
    )
    teacher_state = torch.load(a.teacher, map_location="cpu")
    teacher = Verifier(**teacher_state["config"]).to(d).eval()
    teacher.load_state_dict(teacher_state["state"])
    teacher.requires_grad_(False)
    semantics = teacher_text(teacher, ids)
    lexical = words_vector(ids, idf)
    # The lead phrase often identifies the subject. Downweight stopwords via IDF.
    lead = words_vector(ids[:, :6], idf)
    near = []
    for i in range(0, len(ids), 256):
        angle = semantics[i : i + 256] @ semantics.T + lexical[i : i + 256] @ lexical.T
        near.append(angle.topk(256).indices)
    near = torch.cat(near)
    cfg = dict(in_dim=visual.shape[-1], words=len(vocab))
    net = Grader(**cfg).to(d)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0006, weight_decay=0.03)
    nstep = math.ceil(len(ids) / a.batch)
    a.out.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, a.epochs + 1):
        epoch_loss = 0.0
        for j, ix in enumerate(torch.randperm(len(ids), device=d).split(a.batch)):
            t = epoch - 1 + j / nstep
            opt.param_groups[0]["lr"] = (
                0.00065
                * min(1, (t + 1 / nstep) / 2)
                * (0.12 + 0.88 * (1 + math.cos(math.pi * t / a.epochs)) / 2)
            )
            n = len(ix)
            ranges = [(1, 9), (1, 25), (9, 65), (25, 128), (65, 256)]
            cols = torch.stack(
                [torch.randint(lo, hi, (n,), device=d) for lo, hi in ranges], 1
            )
            cix = torch.cat(
                [
                    ix[:, None],
                    near[ix].gather(1, cols),
                    torch.randint(len(ids), (n, 1), device=d),
                ],
                1,
            )
            seq = ids[cix]
            # Replace a content-bearing word in one authentic phrase by a word from a related phrase.
            probs = idf[ids[ix]].clamp_min(0).square()
            slot = (probs + 1e-6).multinomial(1)
            donor = seq[:, 2]
            replacement = donor.gather(1, (idf[donor].square() + 1e-6).multinomial(1))
            edited = ids[ix].clone().scatter_(1, slot, replacement)
            seq = torch.cat([seq, edited[:, None]], 1)
            seq = seq[:, :, : int((seq != PAD).sum(-1).max())]
            with torch.no_grad():
                sem = torch.cat(
                    [semantics[cix], teacher.encode_text(edited)[0][:, None]], 1
                )
                y_sem = (sem * semantics[ix, None]).sum(-1)
                y_lex = (words_vector(seq, idf) * lexical[ix, None]).sum(-1)
                y_lead = (words_vector(seq[:, :, :6], idf) * lead[ix, None]).sum(-1)
                target = torch.stack([y_sem, y_lex, 0.5 * y_lex + 0.5 * y_lead], -1)
            source = torch.where(
                ((torch.rand(n, device=d) < 0.5) & allow[ix])[:, None, None],
                flip[ix],
                visual[ix],
            )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred, words = net.score(source, seq, True)
                pred = pred.float()
                loss = F.smooth_l1_loss(pred, target, beta=0.12)
                # Centering on each image additionally trains relative candidate ordering.
                loss += 0.7 * F.smooth_l1_loss(
                    pred - pred.mean(1, keepdim=True),
                    target - target.mean(1, keepdim=True),
                    beta=0.12,
                )
                loss += 0.35 * (
                    1 - (F.normalize(words.float()) * lexical[ix]).sum(1).mean()
                )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            epoch_loss += loss.detach() * n
        print(epoch, float(epoch_loss / len(ids)), flush=True)
        if epoch in [12, 24, a.epochs]:
            torch.save(
                dict(
                    config=cfg,
                    state={
                        k: v.detach().cpu().half() for k, v in net.state_dict().items()
                    },
                ),
                a.out / f"grader{epoch}.pt",
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("data", "cache", "teacher", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--batch", type=int, default=192)
    p.add_argument("--epochs", type=int, default=36)
    p.add_argument("--seed", type=int, default=8401)
    fit(p.parse_args())
