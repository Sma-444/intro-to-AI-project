"""Cache the frozen prefix, then fine-tune the visual tail and caption decoder jointly."""

import argparse
import math
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from adapt import install, save_updates, adapted
from caption import PAD, read_labels, training_text
from decoding import restore_heads
from vision import Images, paths_for, make_bundle, restore_encoder, pool_map, encode


def stack_grid(x, grid, prefix):
    patches = x[:, prefix:].transpose(1, 2).reshape(len(x), x.shape[-1], grid, grid)
    return torch.cat([x[:, :1], pool_map(patches)], dim=1)


@torch.no_grad()
def cache_prefix(model, paths, size, batch, depth, device, flip):
    v3 = hasattr(model, "caption_config")
    loader = DataLoader(
        Images(paths, size), batch_size=batch, num_workers=8, pin_memory=True
    )
    blocks = model.blocks if v3 else model.encoder.layer
    grid = size // (16 if v3 else 14)
    prefix = model.num_prefix_tokens if v3 else 1
    spatial, hidden, rotation = [], [], None
    for images in loader:
        images = images.to(device)
        if flip:
            images = images.flip(-1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if v3:
                x, rotation = model._pos_embed(model.patch_embed(images))
                x = model.norm_pre(x)
            else:
                x = model.embeddings(images)
            memory = []
            for n, block in enumerate(blocks[:-depth], 1):
                x = block(x, rope=rotation) if v3 else block(x)
                if n in (len(blocks) // 3, 2 * len(blocks) // 3):
                    z = stack_grid(x, grid, prefix)
                    memory.append(F.layer_norm(z.float(), (z.size(-1),)))
            spatial.append(torch.cat(memory, dim=-1).half().cpu())
            hidden.append(x.bfloat16().cpu())
    return torch.cat(spatial), torch.cat(hidden), rotation


def tail(model, low, x, rotation, size, depth):
    v3 = hasattr(model, "caption_config")
    blocks = model.blocks if v3 else model.encoder.layer
    for block in blocks[-depth:]:
        x = block(x, rope=rotation) if v3 else block(x)
    if not v3:
        x = model.layernorm(x)
    z = stack_grid(x, size // (16 if v3 else 14), model.num_prefix_tokens if v3 else 1)
    return torch.cat([low, F.layer_norm(z.float(), (z.size(-1),))], dim=-1)


def run(a):
    torch.manual_seed(a.seed)
    device = torch.device("cuda")
    bundle = make_bundle(a.encoder, a.precision)
    model = restore_encoder(bundle).to(device)
    spec = torch.load(a.head, map_location="cpu")
    head = restore_heads([spec], device)[0]
    paths = paths_for(a.data, "Training")
    texts = read_labels(a.data, "Training", [p.stem for p in paths])
    vocab, ids, idf = training_text(texts)
    assert vocab == spec["vocab"]
    ids, idf = ids.to(device), idf.to(device)
    can_flip = torch.tensor(
        [not {"left", "right"}.intersection(c.lower().split()) for c in texts],
        device=device,
    )
    low, x, rotation = cache_prefix(
        model, paths, a.size, a.image_batch, a.depth, device, False
    )
    low2, x2, _ = cache_prefix(
        model, paths, a.size, a.image_batch, a.depth, device, True
    )
    low, x, low2, x2 = (t.to(device) for t in (low, x, low2, x2))
    print("cached native patch grids", tuple(x.shape), flush=True)
    modules = install(model, a.depth, a.rank)
    parameters = [p for m in modules.values() for p in m.parameters()]
    optimizer = torch.optim.AdamW(
        [{"params": parameters}, {"params": head.parameters()}],
        lr=a.lr,
        weight_decay=0.015,
    )
    steps = math.ceil(len(ids) / a.batch)
    a.out.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, a.epochs + 1):
        head.train()
        total = 0.0
        for j, ix in enumerate(torch.randperm(len(ids), device=device).split(a.batch)):
            t = epoch - 1 + j / steps
            factor = min(1, (t + 1 / steps) / 1.25) * (
                0.12 + 0.88 * (1 + math.cos(math.pi * t / a.epochs)) / 2
            )
            for group, lr in zip(optimizer.param_groups, [a.lr, a.head_lr]):
                group["lr"] = factor * lr
            flip = ((torch.rand(len(ix), device=device) < 0.5) & can_flip[ix])[
                :, None, None
            ]
            tokens = torch.where(flip, x2[ix], x[ix])
            early = torch.where(flip, low2[ix], low[ix])
            seq = ids[ix]
            seq = seq[:, : (seq != PAD).sum(1).max().item()]
            truth = torch.zeros(len(ix), len(vocab), device=device).scatter_(
                1, seq, 1.0
            )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                features = tail(model, early, tokens.float(), rotation, a.size, a.depth)
                memory = head.visual(features)
                prediction = head.language(memory, seq[:, :-1])
                ce = F.cross_entropy(
                    prediction.flatten(0, 1).float(),
                    seq[:, 1:].reshape(-1),
                    ignore_index=PAD,
                    label_smoothing=0.05,
                )
                lexical = (
                    F.normalize(head.word_scores(memory).float())
                    * F.normalize(truth * idf)
                ).sum(1)
                loss = ce + 2 * (1 - lexical.mean())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters + list(head.parameters()), 2.0)
            optimizer.step()
            total += loss.detach() * len(ix)
        if not torch.isfinite(total):
            raise FloatingPointError("Nonfinite training loss")
        print("epoch", epoch, "loss", float(total / len(ids)), flush=True)
        if epoch in a.save or epoch == a.epochs:
            record = dict(
                spec,
                head={k: v.detach().cpu().half() for k, v in head.state_dict().items()},
                adapter=save_updates(modules),
                tune_epoch=epoch,
            )
            out = a.out / f"t{epoch}"
            out.mkdir(exist_ok=True)
            torch.save(record, out / "head.pt")
            # Evaluate the serialized low-rank factors at the precise inference arithmetic.
            checked = restore_encoder(bundle).to(device)
            with adapted(checked, record["adapter"]):
                val_paths = paths_for(a.data, "Validation")
                feats = encode(
                    checked, val_paths, a.size, a.image_batch, 6, device, levels="multi"
                )
            torch.save(
                dict(ids=[p.stem for p in val_paths], features=feats),
                out / "Validation.pt",
            )
            del checked


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ["data", "encoder", "head", "out"]:
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--precision", default="int8")
    p.add_argument("--size", type=int, required=True)
    p.add_argument("--rank", type=int, default=24)
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--lr", type=float, default=0.0005)
    p.add_argument("--head-lr", type=float, default=0.00018)
    p.add_argument("--batch", type=int, default=96)
    p.add_argument("--image-batch", type=int, default=80)
    p.add_argument("--epochs", type=int, default=14)
    p.add_argument("--seed", type=int, default=6100)
    p.add_argument("--save", type=int, nargs="+", default=[4, 8, 14])
    run(p.parse_args())
