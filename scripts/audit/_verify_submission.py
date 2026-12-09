import csv, hashlib, json, os, re, sys, zipfile
from pathlib import Path

BASE = Path(r"E:\HKUST课程\AI\Introduction to AI\AIAA2205Project")
FIN = BASE / "final" / "finish"
GRP = FIN / "Group_1"
COURSE = BASE / "final" / "AIAA2205Project"

out = {}
def rec(k, v):
    out[k] = v
    print(f"{k}: {v}")

# --- 1. directory structure required by README section 7 ---
req = ["test_predictions.csv", "report.pdf", "code/train_and_predict.py",
       "code/README.md", "code/requirements.txt", "model/final_model.pt",
       "model/README.md"]
rec("required_present", {r: (GRP / r).exists() for r in req})

# --- 2. test_predictions.csv ---
csvp = GRP / "test_predictions.csv"
raw = csvp.read_bytes()
rec("csv_bytes", len(raw))
rec("csv_bom", raw[:3] == b"\xef\xbb\xbf")
with csvp.open(newline="", encoding="utf-8") as f:
    rows = list(csv.reader(f))
rec("csv_header", rows[0])
body = rows[1:]
rec("csv_rows", len(body))
ids = [r[0] for r in body]
rec("csv_unique_ids", len(set(ids)))
rec("csv_dup_ids", len(ids) - len(set(ids)))
rec("csv_empty_desc", sum(1 for r in body if len(r) < 2 or not r[1].strip()))
rec("csv_col_counts", sorted({len(r) for r in body}))
rec("csv_ids_have_jpg", sum(1 for i in ids if i.endswith(".jpg")))
rec("csv_sample", body[:2])

# test images present on disk
testdir = COURSE / "Test"
disk = sorted(p.stem for p in testdir.glob("*.jpg"))
rec("disk_test_images", len(disk))
rec("csv_missing_from_disk", sorted(set(ids) - set(disk))[:10])
rec("disk_missing_from_csv", sorted(set(disk) - set(ids))[:10])
rec("csv_id_order_ok", ids == sorted(ids))

# description sanity
descs = [r[1] for r in body]
rec("desc_mean_words", round(sum(len(d.split()) for d in descs) / len(descs), 3))
rec("desc_min_words", min(len(d.split()) for d in descs))
rec("desc_max_words", max(len(d.split()) for d in descs))
rec("desc_nonascii", sum(1 for d in descs if any(ord(c) > 127 for c in d)))

# --- 3. model size ---
mp = GRP / "model" / "final_model.pt"
rec("model_bytes", mp.stat().st_size)
rec("model_under_200MB_strict", mp.stat().st_size < 200_000_000)
rec("model_under_200MiB", mp.stat().st_size < 200 * 1024 * 1024)

# --- 4. pdf ---
pdf = GRP / "report.pdf"
data = pdf.read_bytes()
rec("pdf_bytes", len(data))
rec("pdf_pages", len(re.findall(rb"/Type\s*/Page[^s]", data)))
rec("pdf_is_pdf", data[:5] == b"%PDF-")

# --- 5. code files ---
code = GRP / "code"
pys = sorted(code.glob("*.py"))
rec("py_count", len(pys))
rec("code_other", sorted(p.name for p in code.iterdir() if p.suffix != ".py"))

# --- 6. zip ---
zp = FIN / "Group_1.zip"
with zipfile.ZipFile(zp) as z:
    names = z.namelist()
    rec("zip_bad", z.testzip())
rec("zip_entries", len(names))
tops = {n.split("/")[0] for n in names}
rec("zip_tops", sorted(tops))
rec("zip_size", zp.stat().st_size)
zfiles = sorted(n for n in names if not n.endswith("/"))
rec("zip_file_count", len(zfiles))

# compare zip contents to folder
folder_files = sorted(
    p.relative_to(GRP).as_posix() for p in GRP.rglob("*") if p.is_file())
rec("dir_file_count", len(folder_files))
rec("only_in_zip", sorted({n.split("/", 1)[1] for n in zfiles} - set(folder_files))[:20])
rec("only_in_dir", sorted(set(folder_files) - {n.split("/", 1)[1] for n in zfiles})[:20])

# hash compare
def sha(b):
    return hashlib.sha256(b).hexdigest()
mism = []
with zipfile.ZipFile(zp) as z:
    for n in zfiles:
        rel = n.split("/", 1)[1]
        fp = GRP / rel
        if fp.exists() and sha(z.read(n)) != sha(fp.read_bytes()):
            mism.append(rel)
rec("zip_hash_mismatch", mism)

Path(BASE / "_verify_out.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print("\nWROTE", BASE / "_verify_out.json")
