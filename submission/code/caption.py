"""Image-conditioned word decoder and lexical prediction head."""

import collections
import csv
import re
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

PAD, BOS, EOS, UNK = 0, 1, 2, 3
LIMIT = 34


def read_labels(root, split, ids):
    with (Path(root) / f"{split}_Labels.csv").open(encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    labels = {Path(row["image_filename"]).stem: row["description"] for row in rows}
    if len(labels) != len(rows) or set(labels) != set(ids):
        raise ValueError(f"{split} label/image mismatch")
    return [labels[k] for k in ids]


def tokenize(text):
    return re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)*|[-]", text.lower())


def training_text(captions):
    tokens = [tokenize(text) for text in captions]
    counts = collections.Counter(w for words in tokens for w in words)
    vocab = ["<pad>", "<bos>", "<eos>", "<unk>"] + sorted(
        w for w, n in counts.items() if n >= 2
    )
    lookup = {w: i for i, w in enumerate(vocab)}
    ids = torch.zeros(len(tokens), LIMIT, dtype=torch.long)
    for i, words in enumerate(tokens):
        seq = [BOS] + [lookup.get(w, UNK) for w in words[: LIMIT - 2]] + [EOS]
        ids[i, : len(seq)] = torch.tensor(seq)
    present = torch.zeros(len(ids), len(vocab)).scatter_(1, ids, 1.0)
    idf = ((len(ids) + 1) / (1 + present.sum(0))).log().clamp_min(0.01)
    idf[:4] = 0
    return vocab, ids, idf


class Captioner(nn.Module):
    def __init__(self, in_dim, words, width=256, layers=2, dropout=0.20, slots=0):
        super().__init__()
        self.project = nn.Sequential(
            nn.LayerNorm(in_dim), nn.Linear(in_dim, width), nn.LayerNorm(width)
        )
        self.grid_position = nn.Parameter(
            torch.randn(1, 145 if slots else 37, width) * 0.02
        )
        if slots:
            self.queries = nn.Parameter(torch.randn(1, slots, width) * 0.04)
            self.pool = nn.MultiheadAttention(width, 8, dropout=0.10, batch_first=True)
            self.refine = nn.Sequential(
                nn.LayerNorm(width),
                nn.Linear(width, width * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(width * 2, width),
            )
        self.embedding = nn.Embedding(words, width, padding_idx=PAD)
        self.position = nn.Parameter(torch.randn(1, LIMIT, width) * 0.02)
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerDecoderLayer(
            width,
            8,
            4 * width,
            dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, layers, nn.LayerNorm(width))
        self.output = nn.Linear(width, words)
        self.lexical = nn.Sequential(
            nn.LayerNorm(width * 2),
            nn.Linear(width * 2, 2 * width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * width, words),
        )
        self.register_buffer(
            "mask", torch.ones(LIMIT, LIMIT, dtype=torch.bool).triu(1), persistent=False
        )

    def visual(self, features):
        memory = self.project(features.float()) + self.grid_position
        if hasattr(self, "queries"):
            q = self.queries.expand(len(memory), -1, -1) + memory[:, :1]
            slots = q + self.pool(q, memory, memory, need_weights=False)[0]
            slots = slots + self.refine(slots)
            grid = memory[:, 1:].reshape(len(memory), 12, 12, -1).permute(0, 3, 1, 2)
            coarse = F.avg_pool2d(grid, 2).flatten(2).transpose(1, 2)
            return torch.cat([memory[:, :1], slots, coarse], 1)
        return memory

    def word_scores(self, memory):
        pooled = torch.cat([memory[:, 0], memory[:, 1:].mean(1)], 1)
        return self.lexical(pooled)

    def language(self, memory, seq):
        n = seq.shape[1]
        inputs = self.drop(self.embedding(seq) + self.position[:, :n])
        return self.output(
            self.decoder(inputs, memory, tgt_mask=self.mask[:n, :n], tgt_is_causal=True)
        )
