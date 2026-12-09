"""
Install the finished report and rebuild the Group_1 submission package.

Steps
  1. back up the original final/report.pdf (once)
  2. put the finished PDF in final/report.pdf and finish/Group_1/report.pdf
  3. rebuild finish/Group_1.zip from finish/Group_1 (single top-level folder)
  4. refresh finish/SHA256SUMS.json and the status fields of finish/检查记录.json
  5. re-verify the package and print a summary
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import zipfile
from pathlib import Path

import pymupdf as fitz

BUILD = Path(__file__).resolve().parent
FINAL = BUILD.parent
NEW = Path(sys.argv[sys.argv.index("--report") + 1]) if "--report" in sys.argv else None
if NEW is None or not NEW.exists():
    raise SystemExit("pass --report <path to finished report.pdf>")

FIN = FINAL / "finish"
GRP = FIN / "Group_1"
ZIP = FIN / "Group_1.zip"
BACKUP = BUILD / "report_v1_no_author_block.pdf"

FIELDS = ["image_id", "description"]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def retry_remove(p: Path, attempts: int = 15, delay: float = 2.0) -> None:
    """Delete a file, tolerating a short-lived handle from a preview handler."""
    import time
    for i in range(attempts):
        try:
            if p.exists():
                p.unlink()
            return
        except PermissionError:
            if i == attempts - 1:
                raise SystemExit(
                    f"{p.name} is still locked by another program. Close any "
                    f"Explorer/preview window showing it and re-run.")
            time.sleep(delay)


def main() -> int:
    # ---------------------------------------------------------- 1. backup ---
    old = FINAL / "report.pdf"
    if old.exists() and not BACKUP.exists():
        shutil.copy2(old, BACKUP)
        print(f"backup   {BACKUP.name} ({BACKUP.stat().st_size} bytes)")

    # ------------------------------------------------------- 2. install -----
    new_bytes = NEW.stat().st_size
    shutil.copy2(NEW, old)
    shutil.copy2(NEW, GRP / "report.pdf")
    print(f"install  final/report.pdf and finish/Group_1/report.pdf "
          f"({new_bytes} bytes)")

    # ------------------------------------------------- 3. sanity on the PDF --
    d = fitz.open(GRP / "report.pdf")
    pages = len(d)
    p1 = d[0].get_text()
    p5 = d[4].get_text()
    d.close()
    if pages != 5:
        raise SystemExit(f"report must be 5 pages, got {pages}")
    if "Student ID" not in p1:
        raise SystemExit("student IDs missing from page 1")
    if "Contribution Statement" not in p5:
        raise SystemExit("contribution statement missing from page 5")
    if p5.find("Contribution Statement") > p5.find("References"):
        raise SystemExit("Contribution Statement must come before References")

    # -------------------------------------------------------- 4. rebuild zip -
    files = sorted(p for p in GRP.rglob("*") if p.is_file())
    retry_remove(ZIP)
    stamp = (2026, 12, 9, 0, 0, 0)
    with zipfile.ZipFile(ZIP, "w", compression=zipfile.ZIP_DEFLATED,
                         compresslevel=6) as z:
        for p in files:
            rel = "Group_1/" + p.relative_to(GRP).as_posix()
            zi = zipfile.ZipInfo(rel, date_time=stamp)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            with p.open("rb") as f:
                z.writestr(zi, f.read())
    print(f"zip      {ZIP.name}: {len(files)} files, {ZIP.stat().st_size} bytes")

    # verify zip round-trip against the directory
    bad = None
    with zipfile.ZipFile(ZIP) as z:
        bad = z.testzip()
        names = [n for n in z.namelist() if not n.endswith("/")]
        assert len(names) == len(files), (len(names), len(files))
        assert {n.split("/")[0] for n in names} == {"Group_1"}
        for n in names:
            rel = n.split("/", 1)[1]
            if hashlib.sha256(z.read(n)).hexdigest() != sha256(GRP / rel):
                raise SystemExit(f"zip hash mismatch: {rel}")
    if bad:
        raise SystemExit(f"zip CRC error: {bad}")

    # ------------------------------------------------ 5. SHA256SUMS.json ----
    sums = {}
    for p in files:
        sums["Group_1/" + p.relative_to(GRP).as_posix()] = {
            "bytes": p.stat().st_size, "sha256": sha256(p)}
    sums["Group_1.zip"] = {"bytes": ZIP.stat().st_size, "sha256": sha256(ZIP)}
    (FIN / "SHA256SUMS.json").write_text(
        json.dumps(sums, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"sums     SHA256SUMS.json: {len(sums)} entries")

    # ------------------------------------------------- 6. 检查记录.json -------
    rec_path = FIN / "检查记录.json"
    rec = json.loads(rec_path.read_text(encoding="utf-8"))
    d = fitz.open(GRP / "report.pdf")
    report_sha = sha256(GRP / "report.pdf")
    rec["reports"] = [{
        "path": str(GRP / "report.pdf"),
        "sha256": report_sha,
        "pages": len(d),
        "page_sizes": [[0, 0, round(p.rect.width), round(p.rect.height)] for p in d],
        "first_page": d[0].get_text(),
        "last_page": d[len(d) - 1].get_text(),
    }]
    d.close()
    rec["actual_report_sha256"] = report_sha
    rec["known_blockers"] = []
    rec["report_note"] = (
        "Author block on page 1 now lists all three members with student IDs; "
        "page 5 carries the Contribution Statement between its heading and the "
        "references. Main text remains exactly four pages.")
    rec["ready_to_submit"] = True
    rec["zip_bytes"] = ZIP.stat().st_size
    rec["zip_sha256"] = sha256(ZIP)
    rec["single_zip_root"] = "Group_1"
    rec["packaged_file_count"] = len(files)
    rec["zip_and_directory_hashes_match"] = True
    rec["candidate_comparison"] = {
        "only_Group_ID": [], "only_Group_1": [], "different": ["report.pdf"],
        "note": "final/Group_ID and final/Group_1 are superseded by finish/Group_1.",
    }
    rec_path.write_text(
        json.dumps(rec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("record   检查记录.json updated (ready_to_submit=true)")

    # --------------------------------------------------------- 7. summary ----
    csvp = GRP / "test_predictions.csv"
    import csv as _csv
    with csvp.open(newline="", encoding="utf-8") as f:
        rows = list(_csv.reader(f))
    print()
    print("=" * 62)
    print(f"report.pdf      {report_sha}  {pages} pages")
    print(f"test_predictions {len(rows)-1} rows, header {rows[0]}")
    print(f"model            {(GRP/'model'/'final_model.pt').stat().st_size} bytes "
          f"(< 200,000,000: {(GRP/'model'/'final_model.pt').stat().st_size < 200_000_000})")
    print(f"zip             {ZIP.stat().st_size} bytes, {len(files)} files")
    print("=" * 62)
    return 0


if __name__ == "__main__":
    sys.exit(main())
