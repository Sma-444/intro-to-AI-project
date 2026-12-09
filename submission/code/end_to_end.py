"""Jointly optimize the complete image encoder and caption decoder on the training split."""

import argparse
import math
import random
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from caption import PAD, read_labels, training_text
from decoding import restore_heads
from verifier import Verifier
from vision import (
    make_bundle,
    pack_weights,
    restore_encoder,
    paths_for,
    visual_tokens,
    encode,
)


class Augmented(Dataset):
    def __init__(self, paths, captions, size):
        self.paths = paths
        self.flip = [
            not {"left", "right"}.intersection(s.lower().split()) for s in captions
        ]
        self.resize = transforms.Resize(
            (size, size), interpolation=transforms.InterpolationMode.BICUBIC
        )
        self.crop = transforms.RandomResizedCrop(
            size,
            scale=(0.76, 1.0),
            ratio=(0.85, 1.18),
            interpolation=transforms.InterpolationMode.BICUBIC,
        )
        self.photo = transforms.ColorJitter(
            brightness=0.10, contrast=0.10, saturation=0.08
        )
        self.tensor = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
            ]
        )

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as src:
            image = self.resize(src.convert("RGB"))
        if random.random() < 0.55:
            image = self.crop(image)
        if self.flip[i] and random.random() < 0.5:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if random.random() < 0.45:
            image = self.photo(image)
        return self.tensor(image), i


def run(a):
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    d = torch.device("cuda")
    paths = paths_for(a.data, "Training")
    text = read_labels(a.data, "Training", [p.stem for p in paths])
    vocab, seq, idf = training_text(text)
    seq, idf = seq.to(d), idf.to(d)
    spec = torch.load(a.head, map_location="cpu")
    assert spec["vocab"] == vocab
    head = restore_heads([spec], d)[0]
    bundle = (
        torch.load(a.init_bundle, map_location="cpu")
        if a.init_bundle
        else make_bundle(a.encoder, a.precision)
    )
    enc = restore_encoder(bundle).to(d).requires_grad_(True)
    del bundle
    verifier = torch.load(a.teacher, map_location="cpu")
    textnet = Verifier(**verifier["config"]).to(d).eval()
    textnet.load_state_dict(verifier["state"])
    with torch.no_grad():
        semantic = torch.cat([textnet.encode_text(s)[0] for s in seq.split(512)])
    del textnet
    width = spec["config"]["width"]
    bridge = nn.Sequential(
        nn.LayerNorm(width * 2),
        nn.Linear(width * 2, 384),
        nn.GELU(),
        nn.Linear(384, semantic.shape[1]),
    ).to(d)
    loader = DataLoader(
        Augmented(paths, text, a.size),
        batch_size=a.batch,
        num_workers=a.workers,
        persistent_workers=True,
        pin_memory=True,
        shuffle=True,
    )
    if hasattr(enc, "caption_config"):
        blocks = enc.blocks
    else:
        blocks = enc.encoder.layer
    owners = {id(p): i + 1 for i, b in enumerate(blocks) for p in b.parameters()}
    groups = {}
    for param in enc.parameters():
        depth = owners.get(id(param), 0)
        groups.setdefault(depth, []).append(param)
    params = [
        dict(params=ps, base_lr=a.vision_lr * 0.90 ** (len(blocks) - i))
        for i, ps in groups.items()
    ]
    params += [
        dict(params=head.parameters(), base_lr=a.head_lr),
        dict(params=bridge.parameters(), base_lr=0.0006),
    ]
    optimizer = torch.optim.AdamW(params, lr=a.vision_lr, weight_decay=0.025)
    a.out.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, a.epochs + 1):
        enc.eval()  # fixed stochastic-depth policy; gradients flow through every block
        head.train()
        total = torch.zeros((), device=d)
        for j, (images, ix) in enumerate(loader):
            t = epoch - 1 + j / len(loader)
            scale = min(1, (t + 1 / len(loader)) / 1.5) * (
                0.08 + 0.92 * (1 + math.cos(math.pi * t / a.epochs)) / 2
            )
            for group in optimizer.param_groups:
                group["lr"] = group["base_lr"] * scale
            ix = ix.to(d)
            target = seq[ix]
            target = target[:, : (target != PAD).sum(1).max().item()]
            present = (
                torch.zeros(len(ix), len(vocab), device=d).scatter_(1, target, 1.0)
                * idf
            )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                features = visual_tokens(
                    enc, images.to(d, non_blocking=True), a.size, "multi"
                )
                memory = head.visual(features)
                pred = head.language(memory, target[:, :-1])
                ce = F.cross_entropy(
                    pred.float().flatten(0, 1),
                    target[:, 1:].reshape(-1),
                    ignore_index=PAD,
                    label_smoothing=0.07,
                )
                lexical = (
                    1
                    - (
                        F.normalize(head.word_scores(memory).float())
                        * F.normalize(present)
                    )
                    .sum(1)
                    .mean()
                )
                z = F.normalize(
                    bridge(torch.cat([memory[:, 0], memory[:, 1:].mean(1)], -1)).float()
                )
                gold = semantic[ix]
                sims = z @ gold.T
                targets = (gold @ gold.T / 0.08).softmax(1)
                align = -(targets * (sims / 0.10).log_softmax(1)).sum(1).mean()
                loss = ce + 1.5 * lexical + 0.18 * align
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(head.parameters())
                + list(enc.parameters())
                + list(bridge.parameters()),
                2.0,
            )
            optimizer.step()
            total += loss.detach() * len(ix)
        if not torch.isfinite(total):
            raise FloatingPointError("Nonfinite training loss")
        print("epoch", epoch, "loss", float(total / len(paths)), flush=True)
        if epoch in a.save or epoch == a.epochs:
            folder = a.out / f"t{epoch}"
            folder.mkdir(exist_ok=True)
            packed = pack_weights(enc, a.precision)
            torch.save(packed, folder / "encoder.pt")
            record = dict(
                spec,
                head={k: v.detach().cpu().half() for k, v in head.state_dict().items()},
                joint_epoch=epoch,
            )
            torch.save(record, folder / "head.pt")
            model = restore_encoder(packed).to(d)
            val = paths_for(a.data, "Validation")
            f = encode(model, val, a.size, a.batch, 4, d, "multi")
            torch.save(
                dict(features=f, ids=[p.stem for p in val]), folder / "Validation.pt"
            )
            del model, packed


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("data", "encoder", "head", "teacher", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--precision", default="int8")
    p.add_argument("--init-bundle", type=Path)
    p.add_argument("--size", type=int, required=True)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=96)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--head-lr", type=float, default=0.00025)
    p.add_argument("--vision-lr", type=float, default=0.000025)
    p.add_argument("--seed", type=int, default=9911)
    p.add_argument("--save", type=int, nargs="+", default=[4, 8, 14, 20])
    run(p.parse_args())
