"""
Finish the AIAA 2205 report PDF:
  * page 1 : replace the bare "AIAA 2205 Project" line with a three-column
             author block (full name + student ID per member)
  * page 5 : write the Contribution Statement between its heading and the
             References heading, moving the reference list down as needed

Inputs : final/report.pdf (pristine)  +  final/_build/members.json
Output : final/_build/report_final.pdf  (+ page renders for visual check)

The script never invents member data: everything comes from members.json.
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pymupdf as fitz
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent                      # ...\final
SRC = (Path(sys.argv[sys.argv.index("--src") + 1]) if "--src" in sys.argv
       else ROOT / "report.pdf")
CFG = BASE / "members.json"
PAGE3_PATCH = BASE / "page3_patch.json"
OUT_DIR = Path(sys.argv[sys.argv.index("--out-dir") + 1]) if "--out-dir" in sys.argv else BASE
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT = OUT_DIR / "report_final.pdf"

PAGE_W, PAGE_H = 612.0, 792.0
TEXT_X0, TEXT_X1 = 58.5, 553.5          # full text width
COL_W = 236.25                          # left column width
COL_GUTTER_X = TEXT_X1 - COL_W          # 317.25

# page-1 headline geometry (from the original PDF)
TITLE2_BOTTOM = 100.82
ABSTRACT_TOP = 135.52
AUTHOR_LINE_BASELINE = 114.0
AUTHOR_LINE_SIZE = 11.95
ID_LINE_BASELINE = 126.0
ID_LINE_SIZE = 8.5

# page-5 geometry (from the original PDF)
CONTRIB_HEAD_BBOX = fitz.Rect(58.0, 72.0, 300.0, 88.0)   # keep as is
REFS_REGION = fitz.Rect(58.0, 90.0, 300.0, 262.0)        # move as a block
CONTRIB_TOP = 96.0                                       # first text top on page 5
CONTRIB_BODY_SIZE = 9.96
CONTRIB_BODY_LEADING = 11.96
GAP_BEFORE_REFS = 16.0


def load_cfg() -> dict:
    cfg = json.loads(CFG.read_text(encoding="utf-8"))
    members = cfg["members"]
    if not 1 <= len(members) <= 3:
        raise SystemExit(f"expected 1-3 members, got {len(members)}")
    for m in members:
        for key in ("name", "sid"):
            if not str(m.get(key, "")).strip():
                raise SystemExit(f"member {m!r} is missing {key}")
    if any(not str(m["sid"]).strip().isdigit() for m in members):
        raise SystemExit("student IDs must be numeric")
    return cfg


# ---------------------------------------------------------------- page 1 -----
def fix_page1(page: fitz.Page, members: list[dict]) -> None:
    """Replace the course-name line with a three-column author block."""
    hits = page.search_for("AIAA 2205 Project")
    if len(hits) != 1:
        raise SystemExit(f"expected 1 'AIAA 2205 Project' hit, found {len(hits)}")
    r = hits[0]
    page.add_redact_annot(fitz.Rect(r.x0 - 4, r.y0 - 3, r.x1 + 4, r.y1 + 3),
                          fill=(1, 1, 1))
    page.apply_redactions()

    n = len(members)
    slot = (TEXT_X1 - TEXT_X0) / n
    for i, m in enumerate(members):
        cx = TEXT_X0 + slot * (i + 0.5)
        name = m["name"].strip()
        sid = f"Student ID {m['sid'].strip()}"
        for text, baseline, size in ((name, AUTHOR_LINE_BASELINE, AUTHOR_LINE_SIZE),
                                     (sid, ID_LINE_BASELINE, ID_LINE_SIZE)):
            w = fitz.get_text_length(text, fontname="tiro", fontsize=size)
            page.insert_text((cx - w / 2.0, baseline), text,
                             fontname="tiro", fontsize=size, color=(0, 0, 0))

    # sanity: the block must sit between the title and the abstract
    for b in page.get_text("dict")["blocks"]:
        if b["type"] != 0:
            continue
        for line in b["lines"]:
            for s in line["spans"]:
                t = s["text"].strip()
                if t == "Abstract":
                    if s["bbox"][1] < ID_LINE_BASELINE + 2:
                        raise SystemExit("author block collides with Abstract")
    print(f"page 1: author block placed for {n} member(s)")


# ---------------------------------------------------------------- page 3 -----
def build_paragraph_fragment(text: str, width: float, size: float,
                            leading: float) -> tuple[bytes, float, float]:
    """Typeset one justified paragraph; return (pdf, height, first_line_top)."""
    style = ParagraphStyle("p3", fontName="Times-Roman", fontSize=size,
                           leading=leading, alignment=TA_JUSTIFY)
    para = Paragraph(text, style)
    _, height = para.wrap(width, 100_000)
    height = float(height) + 1.0
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=(width, height))
    c.setFillColorRGB(0, 0, 0)
    para.drawOn(c, 0, height - 1.0 - para.height)
    c.showPage()
    c.save()

    frag = fitz.open(stream=buf.getvalue(), filetype="pdf")
    fp = frag[0]
    tops = [b["bbox"][1] for b in fp.get_text("dict")["blocks"] if b["type"] == 0]
    first_top = min(tops) if tops else 0.0
    frag.close()
    return buf.getvalue(), height, first_top


def fix_page3(page: fitz.Page) -> None:
    """Replace the paragraph that asserted a value for the instructor baseline Q."""
    patch = json.loads(PAGE3_PATCH.read_text(encoding="utf-8"))
    text = patch["replace_with"]

    block = None
    for b in page.get_text("dict")["blocks"]:
        if b["type"] != 0:
            continue
        joined = "".join(sp["text"] for l in b["lines"] for sp in l["spans"])
        if "variation across images" in joined.lower():
            block = b
            break
    if block is None:
        raise SystemExit("page 3: could not find the 'Variation across images' block")
    if "instructor announced" not in "".join(
            sp["text"] for l in block["lines"] for sp in l["spans"]).lower():
        raise SystemExit("page 3: block does not contain the Q assertion as expected")

    bb = block["bbox"]
    page.add_redact_annot(fitz.Rect(315.0, bb[1], 556.0, bb[3] + 1.5),
                          fill=(1, 1, 1))
    page.apply_redactions()

    frag_pdf, height, first_top = build_paragraph_fragment(
        text, COL_W, 9.96, 11.96)
    top = bb[1] - first_top
    if top + height > PAGE_H - 76:
        raise SystemExit(
            f"page 3: replacement runs to y={top + height:.1f}, past the text block")
    frag = fitz.open(stream=frag_pdf, filetype="pdf")
    page.show_pdf_page(fitz.Rect(317.25, top, 317.25 + COL_W, top + height),
                       frag, 0)
    frag.close()

    after = page.get_text()
    for bad in ("instructor announced", "63.4%", "Q = 0.30"):
        if bad in after:
            raise SystemExit(f"page 3: {bad!r} still present after the patch")
    print(f"page 3: Q paragraph replaced ({height:.1f}pt tall)")


# ---------------------------------------------------------------- page 5 -----
def build_contrib_block(cfg: dict) -> tuple[bytes, float]:
    """Typeset the contribution statement as a stand-alone PDF fragment."""
    members = cfg["members"]
    style = ParagraphStyle(
        "contrib", fontName="Times-Roman", fontSize=CONTRIB_BODY_SIZE,
        leading=CONTRIB_BODY_LEADING, alignment=TA_JUSTIFY, spaceAfter=4.0,
    )

    story = []
    if cfg.get("contrib_intro"):
        story.append(Paragraph(cfg["contrib_intro"], style))
    for m in members:
        text = (f"<b>{m['name'].strip()}.</b> {m['contribution'].strip()}")
        story.append(Paragraph(text, style))

    # measure
    frames = [s.wrap(COL_W, 10_000) for s in story]
    height = sum(f[1] for f in frames) + 4.0 * max(0, len(frames) - 1) + 4.0
    height = float(height)

    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=(COL_W, height))
    c.setFillColorRGB(0, 0, 0)
    y = height
    for s, (w, h) in zip(story, frames):
        y -= h
        s.drawOn(c, 0, y)
        y -= 4.0
    c.showPage()
    c.save()
    return buf.getvalue(), height


def fix_page5(doc: fitz.Page, pristine: fitz.Document, cfg: dict) -> None:
    page = doc
    frag_pdf, height = build_contrib_block(cfg)

    top = CONTRIB_TOP
    bottom = top + height
    refs_target_top = bottom + GAP_BEFORE_REFS
    dy = refs_target_top - REFS_REGION.y0

    if REFS_REGION.y1 + dy > PAGE_H - 40:
        raise SystemExit("references would overflow page 5; shorten the statement")

    # 1. remove the original reference block (this rect overlaps the area the
    #    statement will occupy, so it must happen before anything is drawn)
    page.add_redact_annot(REFS_REGION, fill=(1, 1, 1))
    page.apply_redactions()

    # 2. stamp the contribution fragment (reportlab output, keeps bold + justify).
    #    Drawn before the references so that the content stream - and therefore
    #    copied text - follows the visual order: statement, then references.
    frag = fitz.open(stream=frag_pdf, filetype="pdf")
    target = fitz.Rect(TEXT_X0, top, TEXT_X0 + COL_W, top + height)
    page.show_pdf_page(target, frag, 0)
    frag.close()

    # 3. lift the reference list (heading + bibliography) to its new position,
    #    copying the untouched original so redaction loses nothing
    moved = fitz.Rect(REFS_REGION.x0, REFS_REGION.y0 + dy,
                      REFS_REGION.x1, REFS_REGION.y1 + dy)
    page.show_pdf_page(moved, pristine, 4, clip=REFS_REGION)

    print(f"page 5: statement {height:.1f}pt tall, references moved down {dy:.1f}pt")
    if moved.y1 > PAGE_H - 36:
        print("  WARNING: reference block reaches y=%.1f" % moved.y1)


# ------------------------------------------------------------------ main -----
def main() -> int:
    cfg = load_cfg()
    if not SRC.exists():
        raise SystemExit(f"missing {SRC}")
    if OUT.exists():
        OUT.unlink()

    doc = fitz.open(SRC)
    pristine = fitz.open(SRC)          # untouched handle, used as stamp source
    if len(doc) != 5:
        raise SystemExit(f"expected 5 pages, got {len(doc)}")

    fix_page1(doc[0], cfg["members"])
    fix_page3(doc[2])
    fix_page5(doc[4], pristine, cfg)

    meta = doc.metadata or {}
    meta.update({
        "title": "Learning What to Say About an Image from One Caption per Training Example",
        "author": ", ".join(f"{m['name']} ({m['sid']})" for m in cfg["members"]),
        "subject": f"AIAA 2205 Project, Group {cfg.get('group_id', '?')}",
    })
    doc.set_metadata(meta)
    doc.save(OUT, garbage=4, deflate=True)
    doc.close()
    pristine.close()

    chk = fitz.open(OUT)
    print(f"saved {OUT.name}: {len(chk)} pages, {OUT.stat().st_size} bytes")
    if len(chk) != 5:
        raise SystemExit("page count changed")
    txt = "".join(p.get_text() for p in chk)
    for m in cfg["members"]:
        for token in (m["name"].split()[-1], m["sid"]):
            if token not in txt:
                raise SystemExit(f"missing {token!r} in output text")
    if "Contribution Statement" not in txt or "References" not in txt:
        raise SystemExit("headings missing")
    if txt.find("Contribution Statement") > txt.find("References"):
        raise SystemExit("Contribution Statement must precede References")
    chk.close()

    # renders for visual inspection
    chk = fitz.open(OUT)
    for i in (0, 4):
        chk[i].get_pixmap(matrix=fitz.Matrix(2, 2)).save(
            OUT_DIR / f"check_page{i + 1}.png")
    chk.close()
    print("wrote check_page1.png / check_page5.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
