"""Upload the two large deliverables as release assets (no third-party deps)."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = "Sma-444/intro-to-AI-project"
TAG = "final-2026-12-09"
TITLE = "Final submission: report, checkpoint and submitted package"
BODY = ("Final course deliverables. `final_model.pt` is the checkpoint that produced the "
        "submitted CSV (182 MB, under the 200 MB limit); `Group1-as-submitted.zip` is the "
        "package uploaded to Canvas. Source, report LaTeX and reproduction evidence are in "
        "the `report/`, `submission/` and `reproduction/` folders.")

ROOT = Path(r"E:\HKUST课程\AI\Introduction to AI\AIAA2205Project")
ITEMS = [
    ("final_model.pt", ROOT / "final" / "finish" / "Group_1" / "model" / "final_model.pt"),
    ("Group1-as-submitted.zip", ROOT / "final" / "finish" / "Group1.zip"),
]


def token() -> str:
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GCM_INTERACTIVE": "Never"}
    out = subprocess.run(["git", "credential", "fill"],
                         input="protocol=https\nhost=github.com\n\n",
                         capture_output=True, text=True, encoding="utf-8",
                         errors="replace", timeout=60, env=env).stdout
    for line in out.splitlines():
        if line.startswith("password="):
            return line.split("=", 1)[1]
    raise SystemExit("no stored GitHub credential")


TOK = token()
HEAD = {"Authorization": "Bearer " + TOK, "User-Agent": "aiaa-final-upload",
        "Accept": "application/vnd.github+json"}


def api(url: str, data=None, method=None):
    body = json.dumps(data).encode() if data is not None else None
    req = urllib.request.Request(url, data=body, headers=HEAD, method=method)
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code < 500:
                raise
            time.sleep(4)
    raise RuntimeError("api retries exhausted")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


try:
    rel = api(f"https://api.github.com/repos/{REPO}/releases/tags/{TAG}")
    print("release exists:", rel["html_url"], flush=True)
except urllib.error.HTTPError as e:
    if e.code != 404:
        raise
    rel = api(f"https://api.github.com/repos/{REPO}/releases",
              {"tag_name": TAG, "target_commitish": "main", "name": TITLE,
               "body": BODY, "draft": False, "prerelease": False})
    print("release created:", rel["html_url"], flush=True)

existing = {a["name"]: a for a in api(
    f"https://api.github.com/repos/{REPO}/releases/{rel['id']}/assets?per_page=100")}

for name, path in ITEMS:
    size = path.stat().st_size
    digest = sha256(path)
    print(f"\n{name}: {size:,} bytes sha256 {digest}", flush=True)
    if name in existing:
        if existing[name]["size"] == size:
            print("  already uploaded with same size, skipping", flush=True)
            continue
        raise SystemExit(f"existing asset {name} has size {existing[name]['size']} != {size}")
    url = rel["upload_url"].split("{")[0] + "?name=" + name
    headers = dict(HEAD)
    headers.update({"Content-Type": "application/zip",
                    "Content-Length": str(size)})
    with path.open("rb") as stream:
        req = urllib.request.Request(url, data=stream, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=3600) as resp:
            got = json.load(resp)
    print("  uploaded id", got["id"], "size", got["size"], flush=True)
    assert got["size"] == size, "size mismatch after upload"

final = api(f"https://api.github.com/repos/{REPO}/releases/{rel['id']}/assets?per_page=100")
print("\n=== remote assets ===")
for a in sorted(final, key=lambda x: x["name"]):
    print(f"  {a['name']:<28} {a['size']:>14,}  state={a['state']}  digest={a.get('digest')}")
ok = {a["name"]: a["size"] for a in final}
for name, path in ITEMS:
    assert ok.get(name) == path.stat().st_size, f"{name} not verified"
print("\nVERIFIED: both final assets present with matching sizes")
