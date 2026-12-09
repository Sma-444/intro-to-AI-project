"""Estimate expected caption meaning with kernel regression on training images."""

import argparse
import collections
from pathlib import Path
import torch
from torch.nn import functional as F
from caption import read_labels, tokenize, training_text
from concepts import ROOT, STOP, tags
from verifier import Verifier
from neighbors import pooled


def terms(words):
    stems = [ROOT.get(w, w) for w in words if w not in STOP and w != "-"]
    return set(
        ["raw/" + w for w in words if w not in STOP]
        + ["pair/" + a + "_" + b for a, b in zip(stems, stems[1:])]
        + ["stem/" + w for w in stems]
        + list(tags(words))
    )


def vectors(rows, lookup, idf, d):
    n = len(rows)
    ti = []
    ri = []
    for i, r in enumerate(rows):
        idx = [lookup[w] for w in r if w in lookup]
        ti.extend(idx)
        ri.extend([i] * len(idx))
    m = torch.zeros(n, len(lookup), device=d)
    if ti:
        m[ri, ti] = 1.0
    return F.normalize(m * idf)


def kernel(x, anchors):
    sim = (x @ anchors.T).clamp(-1, 1)
    return (sim + 0.25) + 1.5 * (sim - 1).mul(3.5).exp() + 0.75 * sim.pow(2)


def fit(a):
    torch.manual_seed(18113)
    d = torch.device("cuda")
    raw = torch.load(a.cache / "Training.pt", map_location="cpu")
    x = raw["features"]
    caption = read_labels(a.data, "Training", raw["ids"])
    vocab, ids, _ = training_text(caption)
    rows = [terms(tokenize(t)) for t in caption]
    words = collections.Counter(w for row in rows for w in row)
    lookup = {w: i for i, w in enumerate(sorted(k for k, n in words.items() if n >= 3))}
    idf = torch.tensor(
        [
            max(
                0.15, min(5.0, __import__("math").log((1 + len(rows)) / (1 + words[w])))
            )
            for w in lookup
        ],
        device=d,
    ).sqrt()
    bow = vectors(rows, lookup, idf, d)
    # A low-rank representation preserves recurring word and phrase co-occurrences.
    _, sv, basis = torch.pca_lowrank(bow, q=160, center=False, niter=4)
    basis = basis / sv.clamp_min(1.0).pow(0.35)
    lsi = F.normalize(bow @ basis)
    state = torch.load(a.teacher, map_location="cpu")
    teacher = Verifier(**state["config"]).to(d).eval()
    teacher.load_state_dict(state["state"])
    with torch.no_grad():
        semantic = torch.cat([teacher.encode_text(s.to(d))[0] for s in ids.split(512)])
    # Map caption terms to the separate, course-trained visual-text semantics.
    gram = bow.T @ bow
    gram.diagonal().add_(0.55)
    textmap = torch.cholesky_solve(bow.T @ semantic, torch.linalg.cholesky(gram))
    learned = F.normalize(bow @ textmap)
    target = torch.cat([lsi, learned], 1)
    image = torch.cat([pooled(t.to(d)) for t in x.split(256)])
    flipped = torch.load(a.cache / "flip.pt", map_location="cpu")
    image2 = torch.cat([pooled(t.to(d)) for t in flipped.split(256)])
    mean = image.mean(0)
    _, val, proj = torch.pca_lowrank(image - mean, q=224, center=False, niter=4)
    proj = proj / val.sqrt().clamp_min(0.01)
    xp = F.normalize((image - mean) @ proj)
    xp2 = F.normalize((image2 - mean) @ proj)
    anchors = xp[torch.randperm(len(xp), device=d)[:2400]]
    k = torch.cat([kernel(xp, anchors), kernel(xp2, anchors)])
    y = torch.cat([target, target])
    gram = k.T @ k
    gram.diagonal().add_(1.5)
    coef = torch.cholesky_solve(k.T @ y, torch.linalg.cholesky(gram))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    state = dict(
        lookup=lookup,
        vocab=vocab,
        idf=idf,
        basis=basis,
        textmap=textmap,
        mean=mean,
        proj=proj,
        anchors=anchors,
        coef=coef,
    )
    torch.save(
        {
            key: v.cpu().half() if isinstance(v, torch.Tensor) else v
            for key, v in state.items()
        },
        a.out,
    )


class KernelScorer:
    def __init__(self, state, device):
        self.obj = {
            k: v.to(device).float() if isinstance(v, torch.Tensor) else v
            for k, v in state.items()
        }
        self.cache = {}

    def score(self, x, seq):
        o = self.obj
        q = F.normalize((pooled(x) - o["mean"]) @ o["proj"])
        prediction = kernel(q, o["anchors"]) @ o["coef"]
        first, second = prediction.split([o["basis"].size(1), o["textmap"].size(1)], 1)
        rows = []
        n, k, l = seq.shape
        for item in seq.flatten(0, 1).tolist():
            key = tuple(w for w in item if w > 3)
            if key not in self.cache:
                self.cache[key] = terms([o["vocab"][w] for w in key])
            rows.append(self.cache[key])
        bag = vectors(rows, o["lookup"], o["idf"], x.device)
        a = F.normalize(bag @ o["basis"]).reshape(n, k, -1)
        b = F.normalize(bag @ o["textmap"]).reshape(n, k, -1)
        return 0.5 * (a * F.normalize(first)[:, None]).sum(-1) + 0.5 * (
            b * F.normalize(second)[:, None]
        ).sum(-1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("data", "cache", "teacher", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    fit(p.parse_args())
