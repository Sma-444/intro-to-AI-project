"""
Stage the revised report WITHOUT touching Group_1.zip.

  1. restore finish/Group_1/report.pdf and final/report.pdf to exactly the bytes
     inside the current Group_1.zip, so folder and archive agree again
  2. create finish/revised/ and place the revised report there
  3. write a short change note next to it
"""
from __future__ import annotations

import hashlib
import shutil
import zipfile
from pathlib import Path

FIN = Path(r"E:\HKUST课程\AI\Introduction to AI\AIAA2205Project\final")
GRP = FIN / "finish" / "Group_1"
ZIP = FIN / "finish" / "Group_1.zip"
REVISED = FIN / "finish" / "revised"
NEW = Path(r"E:\HKUST课程\AI\Introduction to AI\AIAA2205Project\_stage\report_final.pdf")

NOTE = """# 修订版报告（尚未打包进 Group_1.zip）

本目录只是给你核对用的修订稿。**Group_1.zip 没有被改动**，里面仍是上一版报告。

## 修订了什么

| 位置 | 上一版（在 ZIP 里） | 本修订版 |
| --- | --- | --- |
| 第 3 页 `Variation across images.` 段 | 写了 "The instructor announced an approximate baseline of Q = 0.30"，并据此推出 "projected improvement of 63.4%" 与 "estimated test threshold of 0.65" | 删除"老师已公布 Q"的说法与 63.4% 推算；保留 R = (P−Q)/(1−Q) 公式与 15 分档条件 P > (1+Q)/2，并明确写出 P、Q 都无法获得，因此不给出任何阈值或预期得分 |

除这一处外，第 3 页逐像素不变。

## 与 ZIP 内版本相同的部分

- 第 1 页作者栏：Senhao MA / 50034001、Bokang GAO / 50035017、Buwei SHENG / 50034130
- 第 5 页 Contribution Statement：三段（72 / 73 / 65 词），位于 References 之前
- 正文仍为 4 页，总共 5 页
- 表 1、表 2、图 1–5 均未改动

## 为什么改

课程 README 从未公布基线 Q 的具体数值，只说明该值由老师固定并会核对分档是否合理；老师也无法给出确切值。因此"老师已公布 Q = 0.30"属于无法支撑的表述，由它推出的 63.4% 与 0.65 也一并不可靠。

## 如果要换用这一版

需要重新打包 ZIP（当前占用/重打包步骤被中断过）。确认后我可以：
1. 把本目录的 report_revised.pdf 覆盖 `Group_1/report.pdf`
2. 重新生成 `Group_1.zip`
3. 更新 `SHA256SUMS.json` 与 `检查记录.json`

原无作者信息版报告仍备份在 `final/_build/report_v1_no_author_block.pdf`。
"""


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def main() -> int:
    if not NEW.exists():
        raise SystemExit(f"missing revised report: {NEW}")

    # 1. restore the folder copy from the archive -----------------------------
    with zipfile.ZipFile(ZIP) as z:
        arch = z.read("Group_1/report.pdf")
    (GRP / "report.pdf").write_bytes(arch)
    (FIN / "report.pdf").write_bytes(arch)
    print(f"restored  Group_1/report.pdf and final/report.pdf from the ZIP")
    print(f"          {len(arch):,} bytes  sha256 {sha(arch)}")

    # 2. stage the revision ---------------------------------------------------
    REVISED.mkdir(parents=True, exist_ok=True)
    target = REVISED / "report_revised.pdf"
    shutil.copy2(NEW, target)
    new_bytes = target.read_bytes()
    print(f"staged    finish/revised/report_revised.pdf")
    print(f"          {len(new_bytes):,} bytes  sha256 {sha(new_bytes)}")

    # 3. note -----------------------------------------------------------------
    (REVISED / "修改说明.md").write_text(NOTE, encoding="utf-8")
    print("wrote     finish/revised/修改说明.md")

    # sanity: the zip is untouched and matches the folder again
    with zipfile.ZipFile(ZIP) as z:
        assert z.testzip() is None
        assert sha(z.read("Group_1/report.pdf")) == sha((GRP / "report.pdf").read_bytes())
    print("\nOK: Group_1.zip unchanged, folder copy matches the archive again")
    print(f"    zip sha256 {sha(ZIP.read_bytes())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
