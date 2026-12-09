"""Final submission gate: does a Group zip satisfy every README requirement?"""
from __future__ import annotations

import csv
import hashlib
import io
import re
import sys
import zipfile
from pathlib import Path

import pymupdf as fitz

ROOT = Path(r"E:\HKUST课程\AI\Introduction to AI\AIAA2205Project")
FIN = ROOT / "final" / "finish"
ZIP = Path(sys.argv[1]) if len(sys.argv) > 1 else FIN / "Group_1.zip"
COURSE = ROOT / "final" / "AIAA2205Project"

rows: list[tuple[str, bool, str]] = []


def chk(name: str, ok: bool, ev: str = "") -> None:
    rows.append((name, bool(ok), ev))


raw = ZIP.read_bytes()
z = zipfile.ZipFile(ZIP)
names = [n for n in z.namelist() if not n.endswith("/")]
inner = {n.split("/", 1)[1]: n for n in names}

chk("ZIP readable", ZIP.exists(), f"{ZIP.name}, {len(raw):,} bytes")
chk("ZIP CRC ok", z.testzip() is None, "testzip() = None")
tops = sorted({n.split("/")[0] for n in names})
chk("single top-level folder", len(tops) == 1 and tops[0] == "Group_1", str(tops))
chk("zip filename is Group_<id>.zip", ZIP.stem in ("Group_1", "Group1"), ZIP.name)

req = {
    "test_predictions.csv": "test_predictions.csv",
    "report.pdf": "report.pdf",
    "code/train_and_predict.py": "code/train_and_predict.py",
    "code/README.md": "code/README.md",
    "code/requirements.txt": "code/requirements.txt",
    "model/final_model.pt": "model/final_model.pt",
    "model/README.md": "model/README.md",
}
for label, key in req.items():
    chk(f"req {label}", key in inner,
        f"{z.getinfo(inner[key]).file_size:,} B" if key in inner else "MISSING")

csvb = z.read(inner["test_predictions.csv"])
r = list(csv.reader(io.StringIO(csvb.decode("utf-8"))))
hdr, body = r[0], r[1:]
ids = [x[0] for x in body]
disk = {p.stem for p in (COURSE / "Test").glob("*.jpg")}
chk("csv two columns", hdr == ["image_id", "description"], str(hdr))
chk("csv utf-8 no BOM", csvb[:3] != b"\xef\xbb\xbf", "no BOM")
chk("csv covers 2625 test images", len(body) == 2625 and set(ids) == disk,
    f"{len(body)} rows, missing {len(disk - set(ids))}, extra {len(set(ids) - disk)}")
chk("csv id is stem", not any(i.endswith(".jpg") for i in ids), "no .jpg")
chk("csv descriptions nonempty", all(len(x) == 2 and x[1].strip() for x in body), "")

pdfb = z.read(inner["report.pdf"])
doc = fitz.open(stream=pdfb, filetype="pdf")
p1 = re.sub(r"\s+", " ", doc[0].get_text())
p5 = re.sub(r"\s+", " ", doc[-1].get_text())
full = " ".join(re.sub(r"\s+", " ", p.get_text()) for p in doc)
chk("report 5 pages (4 main)", len(doc) == 5, f"{len(doc)} pages")
chk("page5 starts with Contribution Statement",
    p5.strip().startswith("Contribution Statement"), p5[:34])
chk("author names present", all(n in p1 for n in ("Senhao MA", "Bokang GAO", "Buwei SHENG")), "")
chk("author IDs present", all(s in p1 for s in ("50034001", "50035017", "50034130")), "")
chk("statement has 3 members",
    all(f"{n}." in p5 for n in ("Senhao MA", "Bokang GAO", "Buwei SHENG")), "")
chk("statement before references",
    p5.find("Contribution Statement") < p5.find("References"), "")
chk("five required parts", all(k in full for k in (
    "What the reference describes", "From image patches to words", "Experimental setup",
    "Validation results", "Conclusion")), "")
chk("page size 612x792",
    all(abs(p.rect.width - 612) < 1 and abs(p.rect.height - 792) < 1 for p in doc), "")
chk("no appendix", "Appendix" not in full, "")
chk("no unresolved refs", full.count("??") == 0, "")
chk("no Q=0.30 / 63.4%", all(s not in full for s in ("0.30", "63.4%", "announced")), "")
chk("figures/tables", len(re.findall(r"Figure \d+\.", full)) == 6
    and len(re.findall(r"Table \d+\.", full)) == 3, "")

mb = z.getinfo(inner["model/final_model.pt"]).file_size
chk("checkpoint < 200,000,000", mb < 200_000_000, f"{mb:,} B, headroom {200_000_000 - mb:,}")

chk("no course images", not any(n.lower().endswith((".jpg", ".jpeg", ".png")) for n in names), "")
chk("no Text_Embedding_Model", not any("Text_Embedding_Model" in n for n in names), "")
chk("no latex sources", not any(n.lower().endswith((".tex", ".sty", ".bib", ".aux", ".log"))
                               for n in names), "")
chk("no caches", not any(k in n for n in names for k in ("__pycache__", ".venv", ".pyc")), "")

reqtxt = z.read(inner["code/requirements.txt"]).decode("utf-8")
pkgs = {re.split(r"[=<>!]", l.strip())[0].lower().replace("-", "_")
        for l in reqtxt.splitlines() if l.strip()}
chk("deps cover torch/transformers/timm", {"torch", "transformers", "timm"} <= pkgs,
    ", ".join(sorted(pkgs)))

print(f"{'CHECK':<34} {'RESULT':<6} EVIDENCE")
print("-" * 92)
for name, ok, ev in rows:
    print(f"{name:<34} {'PASS' if ok else 'FAIL':<6} {ev}")
fails = [r for r in rows if not r[1]]
print("-" * 92)
print(f"{len(rows)} checks, {len(rows) - len(fails)} PASS, {len(fails)} FAIL")
print()
print(f"ZIP    : {len(raw):,} bytes  sha256 {hashlib.sha256(raw).hexdigest()}")
print(f"report : {len(pdfb):,} bytes  sha256 {hashlib.sha256(pdfb).hexdigest()[:16]}...  {len(doc)} pages")
print(f"files  : {len(names)}")
