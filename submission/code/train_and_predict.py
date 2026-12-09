"""Assemble the selected trained system or reproduce predictions offline."""

import argparse
import csv
import json
from pathlib import Path

import torch

from adapt import adapted
from compact import compact, expand_state
from caption import read_labels
from decoding import captions_from_features, corpus_bank, restore_heads
from vision import encode_view, make_bundle, paths_for, restore_encoder


def write_csv(path, ids, captions):
    if (
        len(ids) != len(captions)
        or len(set(ids)) != len(ids)
        or any(not c.strip(" .") for c in captions)
    ):
        raise ValueError("Invalid predictions")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image_id", "description"])
        writer.writerows(zip(ids, captions))


def assemble(args):
    config = json.loads(args.recipe.read_text())
    encoders = {}
    for key, source in config["encoders"].items():
        if "delta" in source:
            encoders[key] = dict(
                parent=source["parent"],
                delta=torch.load(source["delta"], map_location="cpu"),
            )
        elif "bundle" in source:
            encoders[key] = torch.load(source["bundle"], map_location="cpu")
            if "repack" in source:
                from vision import pack_weights

                encoders[key] = pack_weights(
                    restore_encoder(encoders[key]), source["repack"]
                )
        else:
            encoders[key] = make_bundle(source["source"], source["precision"])
    heads = []
    for settings in config["heads"]:
        spec = torch.load(settings["path"], map_location="cpu")
        if config.get("compact", False):
            spec["head"] = compact(spec["head"])
        heads.append({**spec, "view": settings["view"]})
    vocab = heads[0]["vocab"]
    assert all(h["vocab"] == vocab for h in heads)
    ids = [p.stem for p in paths_for(args.data, "Training")]
    bank = corpus_bank(read_labels(args.data, "Training", ids), vocab)
    bundle = dict(
        encoders=encoders,
        heads=heads,
        bank=bank.short(),
        views=config["views"],
        mode=config["mode"],
        beam=config["beam"],
    )
    if "verifier" in config:
        bundle["verifier"] = load_component(config["verifier"])
        spec = config["extra"]
        bundle["extra"] = {
            k: spec[k]
            for k in ("diverse", "samples", "guided", "mixture", "temperatures")
            if k in spec
        }
        for kind in (
            "verifiers",
            "graders",
            "concepts",
            "roles",
            "phrases",
            "denoisers",
            "kernels",
            "neighbors",
            "judges",
            "styles",
            "preferences",
        ):
            bundle["extra"][kind] = [load_component(s) for s in spec.get(kind, [])]
    if config.get("compact", False) and "verifier" in bundle:
        components = [bundle["verifier"]]
        for name in (
            "verifiers",
            "graders",
            "concepts",
            "roles",
            "phrases",
            "denoisers",
            "judges",
            "styles",
            "preferences",
        ):
            components.extend(bundle["extra"].get(name, []))
        for component in components:
            obj = component["weights"]
            obj["state"] = compact(obj["state"])
    for cfg in bundle["views"].values():
        if "adapt_file" in cfg:
            cfg["update"] = torch.load(cfg.pop("adapt_file"), map_location="cpu")[
                "adapter"
            ]
        if "mapping" in cfg:
            cfg["map_state"] = torch.load(cfg.pop("mapping"), map_location="cpu")
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    temp = args.checkpoint.with_suffix(".part")
    torch.save(bundle, temp)
    if temp.stat().st_size >= 200_000_000:
        length = temp.stat().st_size
        temp.unlink()
        raise ValueError(
            f"Checkpoint has {length:,} bytes, limit is strictly below 200 MB"
        )
    temp.replace(args.checkpoint)


def load_component(spec):
    return dict(view=spec["view"], weights=torch.load(spec["path"], map_location="cpu"))


def load_rankers(bundle, caches, device):
    if "verifier" not in bundle:
        return None, None, None
    from concepts import ConceptScorer
    from roles import RoleScorer
    from phrases import PhraseScorer
    from denoise import DenoiseScorer
    from kernel import KernelScorer
    from visual_memory import VisualMemory
    from pair_judge import PairScorer
    from style import StyleScorer
    from preference import PreferenceScorer
    from grader import Grader
    from verifier import Verifier

    def build(spec, cls):
        state = dict(spec["weights"])
        if "state" in state:
            state["state"] = expand_state(state["state"])
        if cls in (
            ConceptScorer,
            RoleScorer,
            PhraseScorer,
            DenoiseScorer,
            KernelScorer,
            VisualMemory,
            PairScorer,
            StyleScorer,
            PreferenceScorer,
        ):
            obj = cls(state, device)
        else:
            obj = cls(**state["config"]).to(device).eval()
            obj.load_state_dict(state["state"])
        return obj, caches[spec["view"]]

    verifier, features = build(bundle["verifier"], Verifier)
    extras = dict(bundle["extra"])
    for key, cls in [
        ("verifiers", Verifier),
        ("graders", Grader),
        ("concepts", ConceptScorer),
        ("roles", RoleScorer),
        ("phrases", PhraseScorer),
        ("denoisers", DenoiseScorer),
        ("kernels", KernelScorer),
        ("neighbors", VisualMemory),
        ("judges", PairScorer),
        ("styles", StyleScorer),
        ("preferences", PreferenceScorer),
    ]:
        extras[key] = [build(spec, cls) for spec in extras.get(key, [])]
    return verifier, features, extras


@torch.inference_mode()
def predict(args):
    if args.threads:
        torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    bundle = torch.load(args.checkpoint, map_location="cpu")
    paths = paths_for(args.data, args.split)
    if not paths:
        raise ValueError("No input JPGs in split directory")
    caches = {}
    for source, weights in bundle["encoders"].items():
        if "delta" in weights:
            from delta import apply_delta

            model = apply_delta(
                restore_encoder(bundle["encoders"][weights["parent"]]), weights["delta"]
            )
        else:
            model = restore_encoder(weights)
        model.to(device)
        for view, cfg in bundle["views"].items():
            if cfg.get("encoder") == source:
                updates = cfg.get("update", {})
                if "adapter_head" in cfg:
                    updates = bundle["heads"][cfg["adapter_head"]]["adapter"]
                with adapted(model, updates):
                    caches[view] = encode_view(
                        model, paths, cfg, args.image_batch, args.workers, device
                    )
        del model
    for name, cfg in bundle["views"].items():
        if "map_state" in cfg:
            from distill import DistilledView

            mapping = DistilledView(cfg["map_state"], device)
            caches[name] = torch.cat(
                [
                    mapping(t.to(device)).cpu()
                    for t in caches[cfg["source_view"]].split(128)
                ]
            )
        if "concat" in cfg:
            caches[name] = torch.cat([caches[k] for k in cfg["concat"]], -1)
    heads = restore_heads(bundle["heads"], device)
    first = bundle["heads"][0]
    verifier, rank_features, extras = load_rankers(bundle, caches, device)
    captions = captions_from_features(
        heads,
        [caches[h["view"]] for h in bundle["heads"]],
        bundle["bank"].long(),
        first["vocab"],
        first["idf"],
        device,
        [bundle["mode"]],
        args.batch,
        bundle["beam"],
        verifier,
        rank_features,
        extras,
    )
    write_csv(args.out, [p.stem for p in paths], captions[bundle["mode"]])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="action", required=True)
    fit = sub.add_parser(
        "train", help="Rebuild the selected model from course training data."
    )
    fit.add_argument("--data", type=Path, required=True)
    fit.add_argument("--work", type=Path, required=True)
    fit.add_argument("--resume", action="store_true")
    fit.add_argument("--list", action="store_true")
    build = sub.add_parser("assemble")
    build.add_argument("--recipe", type=Path, required=True)
    infer = sub.add_parser("predict")
    for cmd in (infer, build):
        cmd.add_argument("--data", type=Path, required=True)
        cmd.add_argument("--checkpoint", type=Path, required=True)
    infer.add_argument("--split", choices=["Validation", "Test"], default="Test")
    infer.add_argument("--out", type=Path, required=True)
    infer.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    infer.add_argument("--image-batch", type=int, default=16)
    infer.add_argument("--batch", type=int, default=32)
    infer.add_argument("--threads", type=int, default=4)
    infer.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    if args.action == "train":
        from rebuild import run

        run(args)
    elif args.action == "assemble":
        assemble(args)
    else:
        predict(args)
