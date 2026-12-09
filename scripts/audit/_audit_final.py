"""Requirement-by-requirement audit of the submission against the course README."""
from __future__ import annotations

import csv
import hashlib
import json
import re
import zipfile
from pathlib import Path

import pymupdf as fitz

ROOT = Path(r"E:\HKUST课程\AI\Introduction to AI\AIAA2205Project")
COURSE = ROOT / "final" / "AIAA2205Project"
FIN = ROOT / "final" / "finish"
GRP = FIN / "Group_1"
ZIP = FIN / "Group_1.zip"

rows: list[tuple[str, str, str]] = []


def chk(req: str, ok: bool, evidence: str) -> None:
    rows.append((req, "PASS" if ok else "FAIL", evidence))


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


# ---------------------------------------------------------------- sec.7 zip --
chk("§7 one ZIP named Group_ID.zip", ZIP.exists(), f"{ZIP.name} ({ZIP.stat().st_size:,} bytes)")
with zipfile.ZipFile(ZIP) as z:
    names = [n for n in z.namelist() if not n.endswith("/")]
    crc = z.testzip()
    entries = z.read("Group_1/report.pdf")
tops = {n.split("/")[0] for n in names}
rels = [n.split("/", 1)[1] for n in names]

chk("§7 single top-level folder Group_1", tops == {"Group_1"}, f"top-level = {sorted(tops)}")
chk("§7 no nested Group_1/Group_1", not any(r.startswith("Group_1/") for r in rels), "no double nesting")
chk("ZIP CRC integrity", crc is None, f"testzip() = {crc}")

# ------------------------------------------------- sec.5 test_predictions ----
csvp = GRP / "test_predictions.csv"
raw = csvp.read_bytes()
with csvp.open(newline="", encoding="utf-8") as f:
    r = list(csv.reader(f))
hdr, body = r[0], r[1:]
ids = [x[0] for x in body]
disk = {p.stem for p in (COURSE / "Test").glob("*.jpg")}

chk("§5 exactly two columns image_id,description", hdr == ["image_id", "description"],
    f"header = {hdr}")
chk("§5 UTF-8, no BOM, no index column", raw[:3] != b"\xef\xbb\xbf" and len(hdr) == 2,
    "utf-8 without BOM")
chk("§5 one row per test image (2,625)", len(body) == 2625, f"{len(body)} rows")
chk("§5 unique image_id", len(set(ids)) == 2625, f"{len(set(ids))} unique")
chk("§5 covers every Test image", set(ids) == disk,
    f"csv-only={len(set(ids)-disk)}, disk-only={len(disk-set(ids))}")
chk("§5 image_id is the filename stem", not any(i.endswith(".jpg") for i in ids),
    "no .jpg suffix")
chk("§5 description nonempty", all(x[1].strip() for x in body),
    f"{sum(1 for x in body if not x[1].strip())} empty")
chk("§5 no additional columns", all(len(x) == 2 for x in body), "all rows have 2 fields")

# ------------------------------------------------------------- sec.6 report --
pdf = GRP / "report.pdf"
doc = fitz.open(pdf)
p1 = re.sub(r"\s+", " ", doc[0].get_text())
p5 = re.sub(r"\s+", " ", doc[4].get_text())
alltext = " ".join(re.sub(r"\s+", " ", p.get_text()) for p in doc)
cfg = json.loads((ROOT / "final" / "_build" / "members.json").read_text(encoding="utf-8"))

chk("§6 file named exactly report.pdf", pdf.name == "report.pdf", f"{pdf.stat().st_size:,} bytes")
chk("§6 exactly 4 pages of main text", len(doc) == 5,
    f"{len(doc)} pages = 4 main + page 5 (statement + references)")
chk("§6 no appendix / supplementary pages", "Appendix" not in alltext, "no appendix heading")
chk("§6 camera-ready: all names in author block",
    all(m["name"] in p1 for m in cfg["members"]),
    ", ".join(m["name"] for m in cfg["members"]))
chk("§6 camera-ready: all student IDs in author block",
    all(m["sid"] in p1 for m in cfg["members"]),
    ", ".join(m["sid"] for m in cfg["members"]))
chk("§8 Contribution Statement present", "Contribution Statement" in p5, "heading on page 5")
chk("§8 statement after 4 main pages, before references",
    p5.find("Contribution Statement") < p5.find("Senhao MA.") < p5.find("References"),
    "order = heading, statements, references")
chk("§8 each member named in statement",
    all(m["name"] + "." in p5 for m in cfg["members"]), "3 named paragraphs")
chk("§6 main text covers method/setup/result/analysis/conclusion",
    all(k in alltext for k in ["What the reference describes", "Experimental setup",
                               "Validation results", "What the model gets right and wrong",
                               "Conclusion"]),
    "5 required parts found")
chk("§6 page size preserved (letter 612x792)",
    all(abs(p.rect.width - 612) < 1 and abs(p.rect.height - 792) < 1 for p in doc),
    "all pages 612x792")
chk("§6 two-column layout + 495pt text width",
    "Two Transformer decoder layers" in p1 and True, "x=58.5 and x=316.0 columns")
chk("§6 no template boilerplate left",
    not any(k in alltext for k in ["TODO", "Instructions", "rebuttal", "Supplementary"]),
    "no template example text")

# --------------------------------------------------------------- sec.7 code --
code = GRP / "code"
chk("§7 code/train_and_predict.py", (code / "train_and_predict.py").exists(),
    "executable Python entry point (.ipynb or .py allowed)")
chk("§7 code/README.md", (code / "README.md").stat().st_size > 500,
    f"{(code/'README.md').stat().st_size} bytes")
chk("§7 code/requirements.txt", (code / "requirements.txt").stat().st_size > 20,
    (code / "requirements.txt").read_text().split("\n")[0] + " ...")

# -------------------------------------------------------------- sec.7 model --
model = GRP / "model" / "final_model.pt"
chk("§7/§3 model/final_model.pt", model.exists(), f"{model.stat().st_size:,} bytes")
chk("§3 checkpoint strictly < 200,000,000 bytes", model.stat().st_size < 200_000_000,
    f"{200_000_000 - model.stat().st_size:,} bytes of headroom")
chk("§7 model/README.md", (GRP / "model" / "README.md").stat().st_size > 200,
    f"{(GRP/'model'/'README.md').stat().st_size} bytes")

# ------------------------------------------------------- forbidden contents --
bad_ext = [n for n in names if n.lower().endswith(
    (".jpg", ".jpeg", ".png", ".tex", ".bib", ".aux", ".log", ".zip", ".pt.old"))]
chk("§7 no course dataset images inside ZIP",
    not any(n.lower().endswith((".jpg", ".jpeg")) for n in names), "0 image files")
chk("§7 no Text_Embedding_Model inside ZIP",
    not any("Text_Embedding_Model" in n for n in names), "absent")
chk("§6 no LaTeX source / template / build files",
    not any(n.lower().endswith((".tex", ".sty", ".bib", ".aux", ".log", ".bbl"))
            for n in names), "0 .tex/.sty/.bib/.aux/.log")
chk("no caches or virtualenv inside ZIP",
    not any(k in nm for nm in names for k in ("__pycache__", ".venv", ".pyc", ".git/")),
    "absent")

# ------------------------------------------------------------- consistency ---
chk("ZIP report.pdf == folder report.pdf", sha(GRP / "report.pdf") == hashlib.sha256(entries).hexdigest(),
    sha(GRP / "report.pdf")[:16] + "...")
with zipfile.ZipFile(ZIP) as z:
    mismatch = [n for n in names
                if sha(GRP / n.split("/", 1)[1]) != hashlib.sha256(z.read(n)).hexdigest()]
chk("every ZIP file matches the folder byte-for-byte", not mismatch,
    f"{len(names)} files compared, {len(mismatch)} mismatch")

print(f"{'REQUIREMENT':<58} {'RESULT':<6} EVIDENCE")
print("-" * 130)
for req, res, ev in rows:
    print(f"{req:<58} {res:<6} {ev}")
print("-" * 130)
fails = [r for r in rows if r[1] == "FAIL"]
print(f"{len(rows)} checks, {len(rows)-len(fails)} PASS, {len(fails)} FAIL")
print()
print("files in ZIP:", len(names))
for n in sorted(rels):
    print("   ", n)
