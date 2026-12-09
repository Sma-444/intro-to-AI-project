"""Rebuild the training artifacts referenced by the selected inference recipe."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

SOURCES = {
    "large": (
        "facebook/dinov2-large",
        "47b73eefe95e8d44ec3623f8890bd894b6ea2d6c",
        "399fba97a95f22c36834418bc69373364a99af3a1153da1c0fb31db567c92e23",
    ),
    "conv_base": (
        "facebook/convnextv2-base-22k-384",
        "53ec0af6e1bd11bf7eba3e9131d29b69625accf3",
        "70dd4eb0d73cbad0f93236564e093cec20ab76a877d2e4d155512097ebf06fd9",
    ),
    "base": (
        "facebook/dinov2-base",
        "f9e44c814b77203eaa57a6bdbbd535f21ede1415",
        "d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841",
    ),
    "v3_base": (
        "timm/vit_base_patch16_dinov3.lvd1689m",
        "c6a5fb7d12bbd3cf3b0079253141c3332aaed7da",
        "1f9ed8a2378d65e24bb710ba522ac9fa7be4e036d7aefb4384ce022833926332",
    ),
    "pose": (
        "usyd-community/vitpose-plus-small",
        "0c30b6534bb621af0162b481176742577264e36e",
        "f7bad8ed09eeeb2a7de6b38faaa8a88d07838e23e9c06a2a782099bca7467cb9",
    ),
}


def source(name):
    from huggingface_hub import hf_hub_download

    repo, rev, digest = SOURCES[name]
    folder = Path("weights") / name
    for f in ("config.json", "model.safetensors"):
        if not (folder / f).is_file():
            hf_hub_download(repo_id=repo, revision=rev, filename=f, local_dir=folder)
    with (folder / "model.safetensors").open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != digest:
            raise ValueError(f"Unexpected image encoder hash for {repo}")


def run(a):
    code = Path(__file__).resolve().parent
    manifest = json.loads((code / "training_steps.json").read_text())
    data = a.data.resolve()
    work = a.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    os.chdir(work)
    (work / "runs").mkdir(exist_ok=True)
    if not a.list:
        for key in manifest["sources"]:
            source(key)
    for step in manifest["steps"]:
        name = step["name"]
        args = [
            str(data)
            if token == "DATA"
            else str(code / "selected_recipe.json")
            if token == "RECIPE"
            else token
            for token in shlex.split(step["args"])
        ]
        command = [sys.executable, str(code / (step["module"] + ".py")), *args]
        print(name, shlex.join(command), flush=True)
        if a.list:
            continue
        marker = work / ".completed" / (name + ".ok")
        if (
            a.resume
            and marker.is_file()
            and all(Path(p).exists() for p in step["outputs"])
        ):
            continue
        subprocess.run(command, check=True)
        for path in step["outputs"]:
            if not Path(path).is_file():
                raise FileNotFoundError(path)
        marker.parent.mkdir(exist_ok=True)
        marker.write_text("completed\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--list", action="store_true")
    p.add_argument(
        "--resume",
        action="store_true",
        help="Skip previously completed steps in this work directory.",
    )
    run(p.parse_args())
