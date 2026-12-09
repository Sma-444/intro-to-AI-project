"""Caption-derived subject, attribute and predicate supervision."""

import argparse
import collections
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from caption import tokenize, read_labels, training_text

STOP = set(
    "a an the is are was were of and or on in to by at with its it his her their some there this that has have as from for over out up off been be being".split()
)
FAMILIES = [
    "aircraft airplane airplanes plane planes jet jets airliner airliners aircraft",
    "bicycle bicycles bike bikes",
    "motorcycle motorcycles motorbike motorbikes",
    "train trains locomotive locomotives",
    "boat boats",
    "dog dogs puppy puppies",
    "cat cats kitten kittens",
    "sheep lamb lambs",
    "horse horses pony",
    "cow cows cattle",
    "bird birds",
    "car cars sedan",
    "bus buses",
    "truck trucks",
    "man men guy guys gentleman",
    "woman women lady ladies",
    "child children kid kids",
    "boy boys",
    "girl girls",
    "baby babies",
    "person people",
    "group crowd",
    "sofa sofas couch couches",
    "tv television televisions",
    "monitor monitors screen screens",
    "chair chairs",
    "table tables",
    "tree trees",
    "sit sits seated sitting",
    "stand stands standing",
    "ride rides riding",
    "lie lies lying lay lays laying",
    "walk walks walking",
    "run runs running",
    "jump jumps jumping",
    "hold holds holding held",
    "play plays playing",
    "fly flies flying",
    "park parks parked",
    "drive drives driving",
    "wear wears wearing",
    "look looks looking",
    "eat eats eating",
    "sleep sleeps sleeping",
    "talk talks talking",
    "swim swims swimming",
    "perch perches perched",
    "sail sails sailing",
    "take takes taking",
    "pose poses posing",
    "pull pulls pulling",
    "carry carries carrying",
    "road roads street streets",
    "track tracks",
    "field fields",
    "building buildings",
]
ROOT = {w: line.split()[0] for line in FAMILIES for w in line.split()}
SUBJECT = set(
    "aircraft bicycle motorcycle train boat dog cat sheep horse cow bird car bus truck man woman child boy girl baby person group sofa tv monitor chair table tree bottle plant computer".split()
)
VERBS = set(
    "sit stand ride lie walk run jump hold play fly park drive wear look eat sleep talk swim perch sail take pose pull carry".split()
)
COLORS = set(
    "white black brown yellow green blue gray grey purple pink orange silver gold red striped spotted".split()
)
NUM = set("two three four five six several many pair group".split())


def tags(words):
    out = set()
    normalized = [ROOT.get(w, w) for w in words]
    content = [w for w in normalized if w not in STOP and w != "-"]
    if not content:
        return out
    subject = next((w for w in content if w in SUBJECT), content[0])
    out.add("subject/" + subject)
    for i, w in enumerate(normalized):
        if w in STOP or w == "-":
            continue
        out.add("word/" + w)
        if w in VERBS:
            out.add("action/" + w)
        if w in COLORS:
            out.add("color/" + w)
            noun = next(
                (
                    n
                    for n in normalized[i + 1 : i + 5]
                    if n not in STOP | COLORS | VERBS
                ),
                None,
            )
            if noun:
                out.add("attribute/" + w + "_" + noun)
        if w in NUM:
            out.add("count/" + w)
        if w in VERBS and w != "wear":
            out.add("event/" + subject + "_" + w)
    for w in content[:3]:
        out.add("lead/" + w)
    return out


class ConceptNet(nn.Module):
    def __init__(self, in_dim, labels, width=256):
        super().__init__()
        self.project = nn.Sequential(
            nn.LayerNorm(in_dim), nn.Linear(in_dim, width), nn.GELU(), nn.Dropout(0.25)
        )
        self.global_out = nn.Sequential(
            nn.LayerNorm(width * 2),
            nn.Linear(width * 2, width * 2),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(width * 2, labels),
        )
        self.local = nn.Linear(width, labels)
        self.attend = nn.Linear(width, labels)

    def forward(self, x):
        z = self.project(x.float())
        global_score = self.global_out(torch.cat([z[:, 0], z[:, 1:].mean(1)], 1))
        return global_score + (self.attend(z).softmax(1) * self.local(z)).sum(1)


class ConceptScorer:
    def __init__(self, state, device):
        self.net = ConceptNet(**state["config"]).to(device).eval()
        self.net.load_state_dict(state["state"])
        self.labels = {w: i for i, w in enumerate(state["labels"])}
        self.vocab = state["vocab"]
        self.idf = state["idf"].to(device)
        self.device = device
        self.entries = {}

    def score(self, x, ids):
        n, k, l = ids.shape
        rows = ids.flatten(0, 1).tolist()
        active_rows = []
        for row in rows:
            key = tuple(w for w in row if w > 3)
            if key not in self.entries:
                tags_present = tags([self.vocab[w] for w in key])
                self.entries[key] = sorted(
                    self.labels[t] for t in tags_present if t in self.labels
                )
            active_rows.append(self.entries[key])
        width = max(1, max(map(len, active_rows)))
        # Use a zero-weight padding label. Sorting fixes the reduction order across
        # processes and avoids GPU atomics when several labels belong to one caption.
        padding = len(self.idf)
        table = [active + [padding] * (width - len(active)) for active in active_rows]
        indices = torch.tensor(table, device=x.device).reshape(n, k, width)
        if getattr(self, "cached_x", None) is not x:
            probs = self.net(x).float().sigmoid()
            self.cached_weighted = F.pad(F.normalize(probs * self.idf, dim=-1), (0, 1))
            self.cached_x = x
        weight = F.pad(self.idf, (0, 1))[indices]
        hits = self.cached_weighted.gather(1, indices.flatten(1)).reshape(n, k, width)
        return (hits * weight).sum(-1) / weight.square().sum(-1).clamp_min(1e-9).sqrt()


def fit(a):
    torch.manual_seed(a.seed)
    d = torch.device("cuda")
    cache = torch.load(a.cache / "Training.pt", map_location="cpu")
    x = cache["features"].to(d)
    flip = torch.load(a.cache / "flip.pt", map_location="cpu").to(d)
    texts = read_labels(a.data, "Training", cache["ids"])
    allow = torch.tensor(
        [not {"left", "right"}.intersection(c.lower().split()) for c in texts], device=d
    )
    vocab, _, _ = training_text(texts)
    all_tags = [tags(tokenize(s)) for s in texts]
    freq = collections.Counter(t for row in all_tags for t in row)
    labels = sorted(t for t, v in freq.items() if v >= 3)
    lookup = {v: i for i, v in enumerate(labels)}
    targets = torch.zeros(len(x), len(labels))
    for i, row in enumerate(all_tags):
        targets[i, [lookup[t] for t in row if t in lookup]] = 1
    targets = targets.to(d)
    prior = targets.mean(0).clamp(0.0001, 0.99)
    idf = (-prior.log()).sqrt()
    config = dict(in_dim=x.size(-1), labels=len(labels))
    model = ConceptNet(**config).to(d)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.035)
    a.out.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, a.epochs + 1):
        t = (epoch - 1) / a.epochs
        opt.param_groups[0]["lr"] = (
            0.0011 * min(1, epoch / 3) * (0.1 + 0.9 * (1 + math.cos(math.pi * t)) / 2)
        )
        total = 0.0
        for ix in torch.randperm(len(x), device=d).split(a.batch):
            input = torch.where(
                ((torch.rand(len(ix), device=d) < 0.5) & allow[ix])[:, None, None],
                flip[ix],
                x[ix],
            )
            # Shared mixup coefficient across patch features and soft target sets.
            mix = float(torch.distributions.Beta(0.3, 0.3).sample())
            mix = max(mix, 1 - mix)
            input = input * mix + input.roll(1, 0) * (1 - mix)
            gold = targets[ix] * mix + targets[ix].roll(1, 0) * (1 - mix)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input).float() + torch.logit(prior)
                prob = logits.sigmoid()
                loss = F.binary_cross_entropy_with_logits(
                    logits, gold, reduction="none"
                )
                loss = (
                    (loss * idf).mean() * 12
                    + 1
                    - (F.normalize(prob * idf) * F.normalize(gold * idf)).sum(1).mean()
                )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            total += loss.detach() * len(ix)
        print(epoch, float(total / len(x)), flush=True)
        if epoch in (25, a.epochs):
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            state["global_out.4.bias"] += torch.logit(prior).cpu()
            torch.save(
                dict(
                    config=config,
                    state={k: v.half() for k, v in state.items()},
                    idf=idf.cpu(),
                    vocab=vocab,
                    labels=labels,
                ),
                a.out / f"concept{epoch}.pt",
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("data", "cache", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch", type=int, default=384)
    p.add_argument("--seed", type=int, default=10102)
    fit(p.parse_args())
