"""Score a validation prediction CSV against the course references, matched by ID."""

import argparse
import csv
from pathlib import Path

import torch
from caption import read_labels
from metric import ValidationMetric


def score(data, file, device, details=None):
    with file.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["image_id", "description"]:
            raise ValueError("Expected image_id,description")
        rows = list(reader)
    ids = [r["image_id"] for r in rows]
    if len(set(ids)) != len(ids) or any(not r["description"].strip() for r in rows):
        raise ValueError("Duplicate ID or empty description")
    expected = {p.stem for p in (data / "Validation").glob("*.jpg")}
    if set(ids) != expected:
        raise ValueError(
            f"Expected all {len(expected)} validation image IDs, found {len(ids)} rows."
        )
    refs = read_labels(data, "Validation", ids)
    metric = ValidationMetric(data / "Text_Embedding_Model", device)
    values = (
        (metric.encode(refs) * metric.encode([r["description"] for r in rows]))
        .sum(1)
        .cpu()
    )
    if details:
        details.parent.mkdir(parents=True, exist_ok=True)
        with details.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["image_id", "reference", "prediction", "cosine"])
            writer.writerows(
                zip(ids, refs, [r["description"] for r in rows], values.tolist())
            )
    print(
        f"{len(rows)} validation images; mean cosine = {values.mean().item():.8f}",
        flush=True,
    )
    return values


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--details", type=Path)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    score(args.data, args.predictions, args.device, args.details)
