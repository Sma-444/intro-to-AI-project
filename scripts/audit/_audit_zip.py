"""Audit the shipped Group_1.zip for internal consistency and stale content."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import zipfile
from pathlib import Path

FIN = Path(r"E:\HKUST课程\AI\Introduction to AI\AIAA2205Project\final\finish")
ZIP = FIN / "Group_1.zip"


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


z = zipfile.ZipFile(ZIP)
names = [n for n in z.namelist() if not n.endswith("/")]
inner = {n.split("/", 1)[1]: n for n in names}

print("=" * 78)
print("1. 包内文件逐个校验（与 finish/SHA256SUMS.json 对照）")
print("=" * 78)
sums = json.loads((FIN / "SHA256SUMS.json").read_text(encoding="utf-8"))
bad, missing = [], []
for rel, meta in sums.items():
    if rel == "Group_1.zip":
        continue
    if rel not in inner:
        missing.append(rel)
        continue
    b = z.read(inner[rel])
    if sha(b) != meta["sha256"] or len(b) != meta["bytes"]:
        bad.append(rel)
print(f"  SHA256SUMS 条目 {len(sums)}，ZIP 内文件 {len(names)}")
print(f"  校验不符: {bad if bad else '0 个'}")
print(f"  sums 里有但 ZIP 里没有: {missing if missing else '0 个'}")
extra = [r for r in inner if "Group_1/" + r not in sums]
print(f"  ZIP 里有但 sums 没记: {extra if extra else '0 个'}")
print(f"  ZIP 自身记录: {sums.get('Group_1.zip', {}).get('sha256', '')[:16]} vs 实际 {sha(ZIP.read_bytes())[:16]}")
print(f"  两者一致: {sums.get('Group_1.zip', {}).get('sha256') == sha(ZIP.read_bytes())}")

print()
print("=" * 78)
print("2. 包内文档声明的 SHA-256 是否指向真实文件")
print("=" * 78)
text_files = [r for r in inner if r.lower().endswith((".md", ".json", ".txt", ".csv"))]
actual = {rel: sha(z.read(inner[rel])) for rel in inner}
found_any = False
for rel in sorted(text_files):
    try:
        txt = z.read(inner[rel]).decode("utf-8", "replace")
    except Exception:
        continue
    for h in set(re.findall(r"\b[0-9a-f]{64}\b", txt)):
        found_any = True
        hits = [k for k, v in actual.items() if v == h]
        tag = f"-> {hits}" if hits else "-> ** 包内没有这个哈希，可能是旧值 **"
        print(f"  {rel}: {h[:16]}… {tag}")
if not found_any:
    print("  包内文档没有写具体 SHA-256（只在 REPRODUCIBILITY.md 中提到数值，不含哈希）")

print()
print("=" * 78)
print("3. 关键数字在包内各处是否自洽")
print("=" * 78)
import pymupdf as fitz
report = " ".join(p.get_text() for p in fitz.open(stream=z.read("Group_1/report.pdf"), filetype="pdf"))
report = re.sub(r"\s+", " ", report)
docs = {}
for rel in ("code/README.md", "code/REPRODUCIBILITY.md", "model/README.md",
             "code/selected_recipe.json", "code/training_steps.json"):
    if rel in inner:
        docs[rel] = re.sub(r"\s+", " ", z.read(inner[rel]).decode("utf-8", "replace"))

probes = ["0.74355245", "0.7436184", "0.7436", "0.7448", "0.6988", "0.7019", "0.7173",
          "2,576", "2625", "2,625", "1,417", "182,345,621", "182.35", "2,500", "10,713", "10.42"]
print(f"  {'数字':<14} {'report':>7} " + " ".join(f"{k.split('/')[-1][:10]:>11}" for k in docs))
for p in probes:
    row = f"  {p:<14} {report.count(p):>7} "
    for k in docs:
        row += f"{docs[k].count(p):>11} "
    print(row)

print()
print("=" * 78)
print("4. 报告数字 vs 配置/文档 的一致性逐项")
print("=" * 78)
recipe = json.loads(z.read(inner["code/selected_recipe.json"]).decode("utf-8"))
nv = 1 + len(recipe.get("extra", {}).get("verifiers", []))
ng = len(recipe.get("extra", {}).get("graders", []))
nc = len(recipe.get("extra", {}).get("concepts", []))
nr = len(recipe.get("extra", {}).get("roles", []))
nd = len(recipe.get("extra", {}).get("denoisers", []))
checks = [
    ("verifier 数量 3", nv == 3 and "Three visual veri" in report,
     f"recipe={nv}, 报告={'Three visual verifiers' in report}"),
    ("grader 数量 2", ng == 2 and "Two sentence" in report, f"recipe={ng}"),
    ("concept 数量 3", nc == 3 and "Three concept" in report, f"recipe={nc}"),
    ("role 数量 2", nr == 2 and "Two role" in report, f"recipe={nr}"),
    ("denoiser 数量 1", nd == 1, f"recipe={nd}"),
    ("beam 8", recipe.get("beam") == 8 and "eight beams" in report, f"recipe.beam={recipe.get('beam')}"),
    ("samples 192", recipe.get("extra", {}).get("samples") == 192 and "192" in report,
     f"recipe.samples={recipe.get('extra', {}).get('samples')}"),
    ("heads 4", len(recipe.get("heads", [])) == 4 and "Four independent caption heads" in report,
     f"recipe.heads={len(recipe.get('heads', []))}"),
]
for label, ok, ev in checks:
    print(f"  {'OK ' if ok else 'NG '} {label:<22} {ev}")

print()
print("=" * 78)
print("5. 陈旧信息扫描（旧版本引用 / 已修改的旧措辞）")
print("=" * 78)
stale = {
    "Q = 0.30 / 63.4% / 阈值 0.65": ["0.30", "63.4%", "63.4 %", "0.65"],
    "旧措辞 batching probes": ["batching probes"],
    "旧措辞 quadrant": ["quadrant"],
    "旧措辞 independent Test inference": ["Independent Test inference"],
    "10^-5 半句": ["50.8%", "10−5"],
    "旧报告文件名": ["report1", "report_c2_c7", "report_revised", "report_before"],
    "旧版本号/轮次": ["C2-C7", "C2–C7", "before_issue_fixes"],
}
for label, needles in stale.items():
    hits = {}
    for rel in sorted(inner):
        try:
            t = z.read(inner[rel]).decode("utf-8", "replace")
        except Exception:
            continue
        if rel.endswith(".pt"):
            continue
        if rel == "Group_1/report.pdf":
            continue
        for nd in needles:
            if nd in t:
                hits.setdefault(rel, []).append(nd)
    rhits = [nd for nd in needles if nd in report]
    print(f"  {label}")
    print(f"      报告内: {rhits if rhits else '无'}")
    print(f"      其他文件: {hits if hits else '无'}")

print()
print("=" * 78)
print("6. model/README 声明的 checkpoint 哈希 vs 实际")
print("=" * 78)
mrd = z.read(inner["model/README.md"]).decode("utf-8", "replace")
m = re.search(r"Checkpoint SHA-256\s*\|\s*`([0-9a-f]{64})`", mrd)
actual_ck = actual["model/final_model.pt"]
print(f"  README 声明: {m.group(1)[:32]}…" if m else "  README 未写哈希")
print(f"  实际文件  : {actual_ck[:32]}…")
print(f"  一致: {m and m.group(1) == actual_ck}")
c = re.search(r"Test CSV SHA-256\s*\|\s*`([0-9a-f]{64})`", mrd)
print(f"  README 的 Test CSV 哈希一致: {c and c.group(1) == actual['test_predictions.csv']}")
sz = re.search(r"Checkpoint size\s*\|\s*([\d,]+) bytes", mrd)
print(f"  README 声明大小: {sz.group(1) if sz else '未写'} vs 实际 {z.getinfo(inner['model/final_model.pt']).file_size:,}")
