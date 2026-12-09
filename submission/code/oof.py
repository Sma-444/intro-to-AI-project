"""Generate out-of-fold caption alternatives for training the candidate scorer."""

import argparse
from pathlib import Path
import torch
from caption import read_labels, training_text, LIMIT
from decoding import restore_heads, words_vector
from risk import sample


@torch.inference_mode()
def run(a):
    torch.manual_seed(7743 + a.fold)
    d = torch.device("cuda")
    raw = torch.load(a.cache / "Training.pt", map_location="cpu")
    n = len(raw["ids"])
    order = torch.randperm(n, generator=torch.Generator().manual_seed(7740))
    hold = order[torch.arange(n) % 3 == a.fold].sort().values
    train = order[torch.arange(n) % 3 != a.fold]
    spec = torch.load(a.head, map_location="cpu")
    model = restore_heads([spec], d)[0]
    vocab, ids, idf = training_text(read_labels(a.data, "Training", raw["ids"]))
    assert vocab == spec["vocab"]
    bank = torch.unique(ids[train], dim=0).to(d)
    vec = words_vector(bank, idf.to(d))
    out = []
    for ix in hold.split(32):
        memory = model.visual(raw["features"][ix].to(d))
        word = torch.nn.functional.normalize(model.word_scores(memory).float())
        selected = bank[(word @ vec.T).topk(8).indices]
        uniform = torch.rand(len(ix), 32, 22, device=d)
        made = sample([model], [memory], uniform, 32, 22)
        made = torch.nn.functional.pad(made, (0, LIMIT - made.size(-1)))
        out.append(torch.cat([made, selected], 1).short().cpu())
    torch.save(dict(index=hold, seq=torch.cat(out)), a.out)
    print("held out", len(hold), "candidates per image", out[0].size(1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("data", "cache", "head", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--fold", type=int, choices=[0, 1, 2], required=True)
    run(p.parse_args())
