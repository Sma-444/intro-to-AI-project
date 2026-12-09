"""Propose grammatical subject/predicate and location combinations from the model's own drafts."""

from itertools import combinations
import torch
from caption import BOS, EOS, PAD
from concepts import ROOT, SUBJECT, VERBS

AUX = {"is", "are", "was", "were"}
PLACE = {
    "in",
    "on",
    "at",
    "near",
    "under",
    "beside",
    "behind",
    "through",
    "along",
    "next",
    "outside",
}
ACTION = VERBS - {"wear"}


def parts(words):
    noun = next((ROOT.get(w, w) for w in words if ROOT.get(w, w) in SUBJECT), None)
    cut = next((i for i, w in enumerate(words) if i > 0 and w in AUX), None)
    if cut is None:
        cut = next(
            (i for i, w in enumerate(words) if i > 1 and ROOT.get(w, w) in ACTION), None
        )
    loc = next(
        (i for i in range((cut or 2) + 2, len(words) - 1) if words[i] in PLACE), None
    )
    return noun, cut, loc


def new_sentences(rows, count):
    entries = []
    seen = {tuple(s) for s in rows}
    for words in rows:
        if words not in entries:
            entries.append(words)
    added = []

    def offer(ws):
        if len(ws) < 4 or len(ws) > 22 or tuple(ws) in seen:
            return
        triples = list(zip(ws, ws[1:], ws[2:]))
        if len(set(triples)) != len(triples):
            return
        seen.add(tuple(ws))
        added.append(ws)

    for a, b in combinations(entries, 2):
        for left, right in [(a, b), (b, a)]:
            nl, cl, ll = parts(left)
            nr, cr, lr = parts(right)
            if nl is None or nl != nr:
                continue
            if cl and cr:
                # Retain number agreement across the new subject and finite verb.
                if left[cl] in AUX and right[cr] in AUX and left[cl] != right[cr]:
                    continue
                offer(left[:cl] + right[cr:])
            if (
                lr
                and (not ll or left[ll] != right[lr])
                and right[lr:] != left[-len(right[lr:]) :]
            ):
                if len(right) - lr <= 7 and cl:
                    offer(left[:ll] + right[lr:] if ll else left + right[lr:])
        if len(added) >= count:
            break
    return (added + [entries[0]] * count)[:count]


def propose(candidates, ranking, vocab, count):
    lookup = {s: i for i, s in enumerate(vocab)}
    chosen = candidates.gather(
        1,
        ranking.topk(min(24, ranking.size(1)))
        .indices[:, :, None]
        .expand(-1, -1, candidates.size(-1)),
    ).tolist()
    out = []
    for rows in chosen:
        text = [[vocab[t] for t in row if t > 3] for row in rows]
        new = new_sentences(text, count)
        encoded = []
        for words in new:
            ids = [BOS] + [lookup[w] for w in words] + [EOS]
            encoded.append(ids + [PAD] * (34 - len(ids)))
        out.append(encoded)
    return torch.tensor(out, device=candidates.device)


def adjust(candidates, ranking, vocab, count=38):
    """Edit optional modifiers and borrow locally supported noun modifiers."""
    from collections import Counter, defaultdict
    from concepts import COLORS

    selected = candidates.gather(
        1, ranking.topk(18).indices[:, :, None].expand(-1, -1, candidates.size(-1))
    ).tolist()
    lookup = {w: i for i, w in enumerate(vocab)}
    modifiers = COLORS | {
        "young",
        "little",
        "large",
        "small",
        "old",
        "wooden",
        "tall",
        "long",
        "short",
    }
    results = []
    for items in selected:
        rows = [[vocab[t] for t in row if t > 3] for row in items]
        anchors = defaultdict(Counter)
        for row in rows:
            for i in range(len(row) - 1):
                if row[i] in modifiers and row[i + 1] not in modifiers | {
                    "and",
                    "is",
                    "are",
                }:
                    anchors[row[i + 1]][row[i]] += 1
        existing = {tuple(row) for row in rows}
        options = []

        def add(words):
            key = tuple(words)
            if (
                4 <= len(key) <= 22
                and key not in existing
                and words[-1] not in PLACE | AUX | {"a", "the", "and", "of", "to"}
            ):
                existing.add(key)
                options.append(words)

        for row in rows:
            for i, w in enumerate(row):
                if w in modifiers:
                    if (
                        i + 2 < len(row)
                        and row[i + 1] == "and"
                        and row[i + 2] in modifiers
                    ):
                        add(row[:i] + row[i + 3 :])
                    elif (i == 0 or row[i - 1] != "and") and (
                        i + 1 == len(row) or row[i + 1] != "and"
                    ):
                        add(row[:i] + row[i + 1 :])
                if i and w in anchors and row[i - 1] not in modifiers:
                    for mod, _ in anchors[w].most_common(2):
                        add(row[:i] + [mod] + row[i:])
            noun, cut, loc = parts(row)
            if cut and loc and loc > cut + 2:
                add(row[:loc])
            if cut:
                # Drop a clothing phrase between the subject and its finite verb.
                starts = [
                    i
                    for i, w in enumerate(row[:cut])
                    if i >= 2 and w in {"in", "wearing", "with"}
                ]
                if starts:
                    add(row[: starts[0]] + row[cut:])
            if len(options) >= count:
                break
        options = (options + [rows[0]] * count)[:count]
        seq = []
        for words in options:
            ids = [BOS] + [lookup[w] for w in words] + [EOS]
            seq.append(ids + [PAD] * (34 - len(ids)))
        results.append(seq)
    return torch.tensor(results, device=candidates.device)
