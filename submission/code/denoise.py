"""Visual masked-word prediction and replaced-word detection from course captions."""

import argparse
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from caption import BOS, EOS, PAD, UNK, read_labels, training_text
from concepts import COLORS, VERBS, ROOT
from roles import HUMAN, SCENE, CLOTHING


def semantic_groups(vocab):
    animals = set("dog cat horse sheep cow bird".split())
    vehicles = set("aircraft bicycle motorcycle train boat car bus truck".split())
    numeric = {"two", "three", "four", "five", "six", "many", "several"}
    groups = [COLORS, HUMAN, animals, vehicles, VERBS, SCENE, CLOTHING, numeric]
    ids = []
    for word in vocab:
        if word in COLORS:
            ids.append(0)
            continue
        group = next(
            (i for i, g in enumerate(groups) if ROOT.get(word, word) in g), None
        )
        ids.append(len(groups) if group is None else group)
    return torch.tensor(ids)


class Denoiser(nn.Module):
    def __init__(self, in_dim, words, width=256):
        super().__init__()
        self.image = nn.Sequential(
            nn.LayerNorm(in_dim), nn.Linear(in_dim, width), nn.LayerNorm(width)
        )
        self.word = nn.Embedding(words, width, padding_idx=0)
        self.pos = nn.Parameter(torch.randn(1, 34, width) * 0.03)
        self.layers = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(
                width,
                8,
                width * 3,
                0.25,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            ),
            2,
            nn.LayerNorm(width),
        )
        self.mlm = nn.Linear(width, words)
        self.valid = nn.Linear(width, 1)

    def forward(self, x, seq):
        return self.layers(
            self.word(seq) + self.pos[:, : seq.size(1)],
            self.image(x.float()),
            tgt_key_padding_mask=seq == PAD,
        )


class DenoiseScorer:
    def __init__(self, obj, d):
        self.net = Denoiser(**obj["config"]).to(d).eval()
        self.net.load_state_dict(obj["state"])
        self.idf = obj["idf"].to(d)
        self.mean = obj.get("mean_training_view")
        if self.mean is not None:
            self.mean = self.mean.to(d)

    def score(self, x, seq):
        n, k, l = seq.shape
        flat = seq.flatten(0, 1)
        z = self.net(x.repeat_interleave(k, 0), flat)
        weight = self.idf[flat].clamp_max(5).sqrt()
        out = F.logsigmoid(self.net.valid(z).squeeze(-1).float())
        return ((out * weight).sum(1) / weight.sum(1).clamp_min(1)).reshape(n, k)

    def masked_score(self, x, seq):
        n, k, l = seq.shape
        flat = seq.flatten(0, 1)
        row, pos = torch.where(self.idf[flat] >= 1.1)
        weight = self.idf[flat[row, pos]].clamp_max(5.0).sqrt()
        image = self.net.image(x.float())
        average = (
            self.net.image(self.mean[None].float())
            if self.mean is not None
            else image.new_zeros(1, *image.shape[1:])
        )
        scores = []
        gain = []
        for rr, pp in zip(row.split(256), pos.split(256)):
            ix = torch.arange(len(rr), device=x.device)
            tokens = flat[rr].clone()
            targets = tokens[ix, pp]
            tokens[ix, pp] = UNK
            emb = self.net.word(tokens) + self.net.pos[:, :l]
            mem = torch.cat([image[rr // k], average.expand(len(rr), -1, -1)], 0)
            h = self.net.layers(
                emb.repeat(2, 1, 1),
                mem,
                tgt_key_padding_mask=(tokens == PAD).repeat(2, 1),
            )
            logits = self.net.mlm(
                h[torch.arange(2 * len(rr), device=x.device), pp.repeat(2)]
            ).float()
            prob = (
                logits.log_softmax(-1).gather(1, targets.repeat(2)[:, None]).flatten()
            )
            seen, prior = prob.chunk(2)
            scores.append(seen.clamp_min(-7))
            gain.append((seen - prior).clamp(-4, 4))
        norm = (
            torch.zeros(n * k, device=x.device)
            .scatter_add_(0, row, weight)
            .clamp_min(1e-6)
        )
        return [
            (
                torch.zeros_like(norm).scatter_add_(0, row, torch.cat(vals) * weight)
                / norm
            ).reshape(n, k)
            for vals in (scores, gain)
        ]

    def edits(self, x, parents, max_changes=30):
        # Predict a replacement using both the image and the surrounding words.
        n, k, l = parents.shape
        flat = parents.flatten(0, 1)
        context = x.repeat_interleave(k, 0)
        z = self.net(context, flat)
        reliability = (
            self.net.valid(z)
            .squeeze(-1)
            .float()
            .masked_fill(self.idf[flat] < 1.15, float("inf"))
        )
        positions = reliability.topk(3, largest=False).indices
        edits = []
        for i in range(3):
            pos = positions[:, i]
            idx = torch.arange(len(flat), device=x.device)
            masked = flat.clone()
            masked[idx, pos] = UNK
            h = self.net(context, masked)[idx, pos]
            logits = self.net.mlm(h).float()
            logits[:, :4] = -torch.inf
            logits[idx, flat[idx, pos]] = -torch.inf
            for replacement in logits.topk(2).indices.T:
                changed = flat.clone()
                ok = self.idf[flat[idx, pos]] >= 1.15
                changed[idx[ok], pos[ok]] = replacement[ok]
                edits.append(changed.reshape(n, k, l))
        return torch.cat(edits, 1)[:, :max_changes]


def fit(a):
    torch.manual_seed(a.seed)
    d = torch.device("cuda")
    raw = torch.load(a.cache / "Training.pt", map_location="cpu")
    x = raw["features"].to(d)
    flip = torch.load(a.cache / "flip.pt", map_location="cpu").to(d)
    texts = read_labels(a.data, "Training", raw["ids"])
    vocab, ids, idf = training_text(texts)
    ids, idf = ids.to(d), idf.to(d)
    allowed = torch.tensor(
        [not {"left", "right"}.intersection(c.lower().split()) for c in texts], device=d
    )
    freq = ids.flatten().bincount(minlength=len(vocab)).float()
    freq[:4] = 0
    group = semantic_groups(vocab).to(d)
    # Compatible replacements share a broad attribute family. For other words,
    # sample a grammatically plausible alternative from a corpus-trained model.
    probs = (group[:, None] == group[None, :]).float() * freq.pow(0.65)[None, :]
    probs.fill_diagonal_(0)
    probs = probs + 0.000001 * (freq > 0)
    cfg = dict(in_dim=x.shape[-1], words=len(vocab))
    net = Denoiser(**cfg).to(d)
    opt = torch.optim.AdamW(net.parameters(), lr=0.00085, weight_decay=0.025)
    a.out.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, a.epochs + 1):
        opt.param_groups[0]["lr"] = (
            0.00085
            * min(1, epoch / 3)
            * (0.10 + 0.90 * (1 + math.cos(math.pi * (epoch - 1) / a.epochs)) / 2)
        )
        total = 0.0
        for ix in torch.randperm(len(ids), device=d).split(a.batch):
            n = len(ix)
            image = torch.where(
                ((torch.rand(n, device=d) < 0.5) & allowed[ix])[:, None, None],
                flip[ix],
                x[ix],
            )
            seq = ids[ix]
            seq = seq[:, : (seq != PAD).sum(1).max().item()]
            content = seq > 3
            chance = (0.15 + 0.50 * torch.rand(n, 1, device=d)) * (
                0.7 + 0.3 * idf[seq].clamp(0, 4) / 4
            )
            mask = (torch.rand_like(seq, dtype=torch.float) < chance) & content
            hidden = seq.masked_fill(mask, UNK)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = net(image, hidden)
                logits = net.mlm(h[mask]).float()
                mlm = F.cross_entropy(logits, seq[mask], label_smoothing=0.04)
                with torch.no_grad():
                    count = int(mask.sum())
                    repl = probs[seq[mask]].multinomial(1).squeeze(1)
                    pseudo = (
                        (logits.detach() / 1.3).softmax(-1).multinomial(1).squeeze(1)
                    )
                    use = (torch.rand(count, device=d) < 0.40) & (pseudo > 3)
                    repl = torch.where(use, pseudo, repl)
                    changed = seq.clone()
                    changed[mask] = repl
                check = net.valid(net(image, changed)).squeeze(-1).float()
                valid = (seq == changed).float()
                bce = F.binary_cross_entropy_with_logits(check[content], valid[content])
                loss = mlm + 1.3 * bce
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            total += loss.detach() * n
        print(epoch, float(total / len(ids)), flush=True)
        if epoch in (16, 30, a.epochs):
            torch.save(
                dict(
                    config=cfg,
                    state={
                        k: v.detach().cpu().half() for k, v in net.state_dict().items()
                    },
                    idf=idf.cpu(),
                ),
                a.out / f"denoise{epoch}.pt",
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("data", "cache", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--seed", type=int, default=16177)
    fit(p.parse_args())
