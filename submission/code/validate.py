import argparse
import json
from pathlib import Path
import torch
from caption import read_labels
from decoding import captions_from_features, corpus_bank, restore_heads
from metric import ValidationMetric


from train_and_predict import write_csv


def evaluate(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    files = [torch.load(p / "Validation.pt", map_location="cpu") for p in args.cache]
    ids = files[0]["ids"]
    assert all(f["ids"] == ids for f in files)
    refs = read_labels(args.data, "Validation", ids)
    train_ids = sorted(p.stem for p in (args.data / "Training").glob("*.jpg"))
    train_text = read_labels(args.data, "Training", train_ids)
    metric = ValidationMetric(args.data / "Text_Embedding_Model", device)
    reference = metric.encode(refs)
    args.out.mkdir(parents=True, exist_ok=True)
    verifier, vcache = None, None
    if args.verifier:
        from verifier import Verifier

        vstate = torch.load(args.verifier, map_location="cpu")
        verifier = Verifier(**vstate["config"]).to(device).eval()
        verifier.load_state_dict(vstate["state"])
        source = torch.load(args.verifier_cache / "Validation.pt", map_location="cpu")
        assert source["ids"] == ids
        vcache = source["features"]
    extras = None
    if args.extras:
        from verifier import Verifier
        from grader import Grader
        from concepts import ConceptScorer
        from roles import RoleScorer
        from phrases import PhraseScorer
        from denoise import DenoiseScorer
        from kernel import KernelScorer
        from visual_memory import VisualMemory
        from pair_judge import PairScorer
        from style import StyleScorer
        from preference import PreferenceScorer

        extras = json.loads(args.extras.read_text())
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
            pairs = []
            for item in extras.get(key, []):
                state = torch.load(item["path"], map_location="cpu")
                if key in (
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
                    net = cls(state, device)
                else:
                    net = cls(**state["config"]).to(device).eval()
                    net.load_state_dict(state["state"])
                cache = torch.load(
                    Path(item["cache"]) / "Validation.pt", map_location="cpu"
                )
                assert cache["ids"] == ids
                pairs.append((net, cache["features"]))
            extras[key] = pairs
    for group in args.group:
        paths = [Path(p) for p in group.split(",")]
        assert len(files) == len(paths)
        specs = [torch.load(p, map_location="cpu") for p in paths]
        vocab, idf = specs[0]["vocab"], specs[0]["idf"]
        assert all(h["vocab"] == vocab for h in specs)
        heads = restore_heads(specs, device)
        bank = corpus_bank(train_text, vocab)
        predictions = captions_from_features(
            heads,
            [f["features"] for f in files],
            bank,
            vocab,
            idf,
            device,
            args.modes,
            args.batch,
            args.beam,
            verifier,
            vcache,
            extras,
        )
        tag = "_".join(
            (p.parent.parent.name if p.name == "head.pt" else "")
            + p.parent.name
            + p.stem
            for p in paths
        )
        for mode, text in predictions.items():
            scores = (metric.encode(text) * reference).sum(1).cpu()
            name = f"{tag}_{mode}"
            write_csv(args.out / f"{name}.csv", ids, text)
            torch.save(scores, args.out / f"{name}.scores.pt")
            stats = dict(
                name=name, score=scores.mean().item(), count=len(scores), beam=args.beam
            )
            (args.out / f"{name}.json").write_text(json.dumps(stats))
            print(stats, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--cache", type=Path, nargs="+", required=True)
    p.add_argument(
        "--group",
        nargs="+",
        required=True,
        help="One comma-delimited checkpoint list per ensemble.",
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--modes", nargs="+", default=["beam", "retrieval", "hybrid2", "hybrid6"]
    )
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--beam", type=int, default=5)
    p.add_argument("--verifier", type=Path)
    p.add_argument("--extras", type=Path)
    p.add_argument("--verifier-cache", type=Path)
    evaluate(p.parse_args())
