"""Ground noun phrases, actions and locations separately using the training captions."""

import argparse
import math
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from caption import BOS, EOS, PAD, read_labels, training_text, tokenize
from concepts import ROOT, VERBS
from verifier import Verifier
from decoding import words_vector

PREP = {
    "on",
    "at",
    "in",
    "under",
    "over",
    "through",
    "behind",
    "beside",
    "near",
    "with",
    "next",
    "by",
    "across",
    "along",
    "around",
    "outside",
    "inside",
    "against",
    "towards",
    "toward",
    "off",
    "into",
}
AUX = {"is", "are", "was", "were"}


def decompose(tokens):
    cut = next((i for i, w in enumerate(tokens) if i and w in AUX), None)
    if cut is None:
        cut = next(
            (i for i, w in enumerate(tokens) if i >= 2 and ROOT.get(w, w) in VERBS),
            None,
        )
    lead = next((i for i, w in enumerate(tokens) if i >= 2 and w in PREP), len(tokens))
    boundary = min(cut if cut is not None else len(tokens), lead)
    phrases = [tokens[:boundary]]
    if cut is not None:
        start = cut + int(tokens[cut] in AUX)
        nxt = next(
            (i for i in range(start + 2, len(tokens)) if tokens[i] in PREP), len(tokens)
        )
        phrases.append(tokens[start:nxt])
    markers = [i for i, w in enumerate(tokens) if w in PREP]
    for i, start in enumerate(markers):
        end = markers[i + 1] if i + 1 < len(markers) else len(tokens)
        if end - start >= 2:
            phrases.append(tokens[start:end])
    # The complete predicate preserves the object of an action across prepositions.
    if cut is not None:
        phrases.append(tokens[cut + int(tokens[cut] in AUX) :])
    phrases.append(tokens)
    clean = []
    for words in phrases:
        group = tuple(words[:26])
        if group and group not in clean:
            clean.append(group)
    return clean or [("[unk]",)]


def indexed_phrases(vocab, rows):
    lookup = {w: i for i, w in enumerate(vocab)}
    groups = [decompose(words) for words in rows]
    unique = sorted({p for g in groups for p in g})
    ix = {s: i for i, s in enumerate(unique)}
    encoded = torch.zeros(len(unique), 28, dtype=torch.long)
    for i, words in enumerate(unique):
        ids = [BOS] + [lookup.get(w, 3) for w in words] + [EOS]
        encoded[i, : len(ids)] = torch.tensor(ids)
    maxlen = max(map(len, groups))
    index = torch.empty(len(groups), maxlen, dtype=torch.long)
    sizes = torch.tensor([len(g) for g in groups])
    for i, group in enumerate(groups):
        index[i] = torch.tensor([ix[group[j % len(group)]] for j in range(maxlen)])
    return encoded, index, sizes


class PhraseScorer:
    def __init__(self, obj, device):
        self.net = Verifier(**obj["config"]).to(device).eval()
        self.net.load_state_dict(obj["state"])
        self.vocab = obj["vocab"]
        self.lookup = {w: i for i, w in enumerate(self.vocab)}
        self.cache = {}
        self.device = device

    def score(self, x, seq):
        n, k, l = seq.shape
        owner = []
        phrase_ids = []
        unique = {}
        for i, row in enumerate(seq.flatten(0, 1).tolist()):
            key = tuple(t for t in row if t > 3)
            if key not in self.cache:
                self.cache[key] = [
                    tuple([BOS] + [self.lookup.get(w, 3) for w in words] + [EOS])
                    for words in decompose([self.vocab[t] for t in key])
                ]
            for text in self.cache[key]:
                idx = unique.setdefault(text, len(unique))
                owner.append(i)
                phrase_ids.append(idx)
        length = max(map(len, unique))
        encoded = torch.tensor(
            [p + (PAD,) * (length - len(p)) for p in unique], device=x.device
        )
        owner = torch.tensor(owner, device=x.device)
        pi = torch.tensor(phrase_ids, device=x.device)
        t, words = self.net.encode_text(encoded)
        v, region = self.net.encode_image(x)
        all_scores = []
        for o, p in zip(owner.split(384), pi.split(384)):
            vi = o // k
            score = (v[vi] * t[p]).sum(-1) + 0.08 * self.net.pair(
                v[vi], region[vi], t[p], words[p], encoded[p] != PAD
            )
            all_scores.append(score)
        values = torch.cat(all_scores)
        count = owner.bincount(minlength=n * k).clamp_min(1)
        mean = (
            torch.zeros(n * k, device=x.device).scatter_add_(0, owner, values) / count
        )
        return mean.reshape(n, k)


def fit(a):
    torch.manual_seed(a.seed)
    d = torch.device("cuda")
    raw = torch.load(a.cache / "Training.pt", map_location="cpu")
    x = raw["features"].to(d)
    flip = torch.load(a.cache / "flip.pt", map_location="cpu").to(d)
    texts = read_labels(a.data, "Training", raw["ids"])
    allow = torch.tensor(
        [not {"left", "right"}.intersection(c.lower().split()) for c in texts], device=d
    )
    vocab, _, idf = training_text(texts)
    phrases, index, sizes = indexed_phrases(vocab, [tokenize(s) for s in texts])
    phrases, index, sizes = phrases.to(d), index.to(d), sizes.to(d)
    bags = words_vector(phrases, idf.to(d))
    state = torch.load(a.start, map_location="cpu")
    model = Verifier(**state["config"]).to(d)
    model.load_state_dict(state["state"])
    opt = torch.optim.AdamW(model.parameters(), lr=0.00032, weight_decay=0.035)
    a.out.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, a.epochs + 1):
        opt.param_groups[0]["lr"] = 0.0004 * (
            0.12 + 0.88 * (1 + math.cos(math.pi * (epoch - 1) / a.epochs)) / 2
        )
        total = 0.0
        for ix in torch.randperm(len(x), device=d).split(a.batch):
            n = len(ix)
            source = torch.where(
                ((torch.rand(n, device=d) < 0.5) & allow[ix])[:, None, None],
                flip[ix],
                x[ix],
            )
            choice = (torch.rand(n, device=d) * sizes[ix]).long()
            target_phrase = index[ix, choice]
            tokens = phrases[target_phrase]
            tokens = tokens[:, : (tokens != PAD).sum(1).max().item()]
            positive = torch.zeros(n, n, device=d)
            # A phrase can match any annotated fragment for the image, including
            # a frequent subject shared by many otherwise different captions.
            gb = bags[target_phrase]
            for j in range(index.size(1)):
                positive = torch.maximum(positive, bags[index[ix, j]] @ gb.T)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                v, regions = model.encode_image(source)
                t, words = model.encode_text(tokens)
                score = (v @ t.T).float() / 0.08
                row = (positive / 0.075).softmax(1)
                col = (positive.T / 0.075).softmax(1)
                contrast = (
                    -0.5
                    * (
                        (row * score.log_softmax(1)).sum(1)
                        + (col * score.T.log_softmax(1)).sum(1)
                    ).mean()
                )
                prob = (score.detach() * 0.6).softmax(1) * (
                    1 - positive.clamp(0, 1)
                ) + 0.00001
                neg = prob.multinomial(1).squeeze(1)
                pos = model.pair(v, regions, t, words, tokens != PAD)
                alt = model.pair(v, regions, t[neg], words[neg], tokens[neg] != PAD)
                y = positive[torch.arange(n, device=d), neg].clamp(0, 1).square()
                loss = contrast + 0.5 * (
                    F.softplus(-pos.float()).mean()
                    + F.binary_cross_entropy_with_logits(alt.float(), y)
                )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            total += loss.detach() * n
        print(epoch, float(total / len(x)), flush=True)
        if epoch in (12, 24, a.epochs):
            torch.save(
                dict(
                    config=state["config"],
                    state={
                        k: v.detach().cpu().half()
                        for k, v in model.state_dict().items()
                    },
                    vocab=vocab,
                ),
                a.out / f"phrase{epoch}.pt",
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("data", "cache", "start", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--seed", type=int, default=15433)
    p.add_argument("--epochs", type=int, default=36)
    p.add_argument("--batch", type=int, default=256)
    fit(p.parse_args())
