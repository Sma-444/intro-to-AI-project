"""Predict ordered caption attributes from local image features."""

import argparse
import collections
import math
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from caption import read_labels, tokenize, training_text
from concepts import ROOT, STOP, SUBJECT, VERBS, COLORS

HUMAN = set("man woman boy girl child baby person group".split())
PLURAL = set(
    "men women boys girls children kids people babies guys ladies friends".split()
)
CLOTHING = set(
    "shirt jacket dress suit hat shorts pants jeans coat helmet sweater tie uniform swimsuit top skirt cap".split()
)
SCENE = set(
    "grass field beach water lake ocean sea river street road sidewalk track stage room bed couch sofa table chair kitchen bathroom floor wall bench rail tree branch fence sky airport runway tarmac station platform museum mountain snow sand park parking building forest woods dirt rock boat car train".split()
)
EXTRA_VERBS = set(
    "lean dance race cut read watch drink catch throw pet kiss smile point lean feed face photograph hug surf climb wave show reach kick ski hit hang cross lift compete brush shake rest".split()
)


def parse(words):
    normalized = [ROOT.get(w, w) for w in words]
    entities = [
        (i, t) for i, t in enumerate(normalized) if t in SUBJECT or t in CLOTHING
    ]
    subject = (
        entities[0][1]
        if entities
        else next((w for w in normalized if w not in STOP | COLORS and len(w) > 2), "~")
    )
    if subject == "group" and len(entities) > 1:
        subject = entities[1][1]
    remaining = [t for i, t in entities if t != subject and t != "group"]
    human = next((t for _, t in entities if t in HUMAN and t != "group"), "~")
    count = next(
        (
            w
            for w in words
            if w
            in {
                "two",
                "three",
                "four",
                "five",
                "six",
                "several",
                "many",
                "group",
                "pair",
            }
        ),
        "~",
    )
    if count == "~" and human != "~":
        count = "plural" if PLURAL.intersection(words) else "one"
        if len({t for _, t in entities if t in HUMAN - {"group"}}) > 1:
            count = "two"
    action = next((w for w in normalized if w in (VERBS | EXTRA_VERBS) - {"wear"}), "~")
    secondary = next(iter(remaining), "~")
    clothes = next((w for w in normalized if w in CLOTHING), "~")
    wearcolor = "~"
    for i, w in enumerate(normalized):
        if w in CLOTHING:
            wearcolor = next(
                (v for v in reversed(normalized[max(0, i - 4) : i]) if v in COLORS), "~"
            )
            if wearcolor != "~":
                break
    color = next((w for w in normalized if w in COLORS), "~")
    place = next((w for w in reversed(normalized) if w in SCENE and w != subject), "~")
    return [subject, human, count, action, secondary, clothes, wearcolor, color, place]


class RoleNet(nn.Module):
    def __init__(self, in_dim, sizes, width=192):
        super().__init__()
        self.map = nn.Sequential(
            nn.LayerNorm(in_dim), nn.Linear(in_dim, width), nn.GELU(), nn.Dropout(0.22)
        )
        self.query = nn.Parameter(torch.randn(1, len(sizes), width) * 0.04)
        self.attn = nn.MultiheadAttention(width, 6, batch_first=True, dropout=0.12)
        self.ffn = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 2 * width),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(2 * width, width),
        )
        self.classify = nn.ModuleList(nn.Linear(width, n) for n in sizes)

    def forward(self, x):
        memory = self.map(x.float())
        q = memory[:, :1] + self.query
        q = q + self.attn(q, memory, memory, need_weights=False)[0]
        z = q + self.ffn(q)
        return [head(z[:, i]) for i, head in enumerate(self.classify)]


class RoleScorer:
    def __init__(self, obj, d):
        self.net = RoleNet(**obj["config"]).to(d).eval()
        self.net.load_state_dict(obj["state"])
        self.lookup = [{w: i for i, w in enumerate(group)} for group in obj["labels"]]
        self.vocab = obj["vocab"]
        self.cache = {}
        self.priors = [p.to(d) for p in obj["prior"]]

    def score(self, x, ids):
        n, k, l = ids.shape
        indices = []
        for row in ids.flatten(0, 1).tolist():
            key = tuple(t for t in row if t > 3)
            if key not in self.cache:
                role = parse([self.vocab[t] for t in key])
                self.cache[key] = [g.get(w, 0) for g, w in zip(self.lookup, role)]
            indices.append(self.cache[key])
        ix = torch.tensor(indices, device=x.device).view(n, k, -1)
        score = x.new_zeros((n, k), dtype=torch.float32)
        coeff = [1.7, 0.6, 0.65, 1.2, 0.6, 0.35, 0.5, 0.45, 0.85]
        if getattr(self, "cached_x", None) is not x:
            self.cached_logits = self.net(x)
            self.cached_x = x
        for i, (logit, p, w) in enumerate(zip(self.cached_logits, self.priors, coeff)):
            label = ix[:, :, i]
            # Temper uncertain predictions; high prior for an absent field keeps
            # an omitted attribute from eclipsing a confidently visible one.
            soft = (logit.float() / 1.45).softmax(-1)
            value = soft.gather(1, label).clamp_min(0.0003).log()
            base = p[label].clamp_min(0.0003).log()
            score += w * (value - 0.35 * base)
        return score / sum(coeff)


def fit(a):
    torch.manual_seed(a.seed)
    d = torch.device("cuda")
    raw = torch.load(a.cache / "Training.pt", map_location="cpu")
    x = raw["features"].to(d)
    flip = torch.load(a.cache / "flip.pt", map_location="cpu").to(d)
    labels = read_labels(a.data, "Training", raw["ids"])
    allow = torch.tensor(
        [not {"left", "right"}.intersection(c.lower().split()) for c in labels],
        device=d,
    )
    vocab, _, _ = training_text(labels)
    roles = [parse(tokenize(c)) for c in labels]
    classes = []
    for col in zip(*roles):
        counts = collections.Counter(col)
        classes.append(
            ["~"] + sorted(w for w, n in counts.items() if n >= 3 and w != "~")
        )
    lookup = [{w: i for i, w in enumerate(col)} for col in classes]
    y = torch.tensor(
        [[g.get(w, 0) for g, w in zip(lookup, row)] for row in roles], device=d
    )
    priors = [
        y[:, i].bincount(minlength=len(g)).float() / len(y)
        for i, g in enumerate(classes)
    ]
    cfg = dict(in_dim=x.shape[-1], sizes=[len(g) for g in classes])
    net = RoleNet(**cfg).to(d)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0008, weight_decay=0.04)
    a.out.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, a.epochs + 1):
        opt.param_groups[0]["lr"] = (
            0.0009
            * min(1, epoch / 3)
            * (0.10 + 0.90 * (1 + math.cos(math.pi * (epoch - 1) / a.epochs)) / 2)
        )
        total = 0.0
        for ix in torch.randperm(len(y), device=d).split(a.batch):
            inp = torch.where(
                ((torch.rand(len(ix), device=d) < 0.5) & allow[ix])[:, None, None],
                flip[ix],
                x[ix],
            )
            alpha = float(torch.distributions.Beta(0.4, 0.4).sample())
            alpha = max(alpha, 1 - alpha)
            inp = alpha * inp + (1 - alpha) * inp.roll(1, 0)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = net(inp)
                loss = sum(
                    alpha * F.cross_entropy(out.float(), y[ix, i], label_smoothing=0.06)
                    + (1 - alpha)
                    * F.cross_entropy(
                        out.float(), y[ix, i].roll(1), label_smoothing=0.06
                    )
                    for i, out in enumerate(logits)
                ) / len(logits)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            total += loss.detach() * len(ix)
        print(epoch, float(total / len(y)), flush=True)
        if epoch in (18, 32, a.epochs):
            torch.save(
                dict(
                    config=cfg,
                    labels=classes,
                    prior=[v.cpu() for v in priors],
                    vocab=vocab,
                    state={
                        k: v.detach().cpu().half() for k, v in net.state_dict().items()
                    },
                ),
                a.out / f"roles{epoch}.pt",
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("data", "cache", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--epochs", type=int, default=48)
    p.add_argument("--batch", type=int, default=384)
    p.add_argument("--seed", type=int, default=13219)
    fit(p.parse_args())
