"""Package the staged contents, keeping audit and pending-user-information notes outside ZIP."""
import csv
import hashlib
import json
import shutil
import zipfile
from pathlib import Path
from pypdf import PdfReader

BASE=Path(__file__).resolve().parent
FINAL=BASE.parent/'final'
DEST=FINAL/'finish'
GROUP=DEST/'Group_1'

def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    audit=json.loads((BASE/'audit.json').read_text(encoding='utf-8'))
    runtime=json.loads((BASE/'runtime_checks.json').read_text())
    assert all(r['exit_code']==0 for r in runtime)
    assert set(p.name for p in GROUP.iterdir())=={'code','model','test_predictions.csv','report.pdf'}
    assert sha(GROUP/'model/final_model.pt')==audit['model']['sha256']
    assert sha(GROUP/'test_predictions.csv')==audit['csv']['sha256']
    assert sha(GROUP/'report.pdf')==sha(FINAL/'report.pdf')
    for file in (FINAL/'Group_ID/code').glob('*.py'):
        assert sha(GROUP/'code'/file.name)==sha(file)
    manifest={p.relative_to(DEST).as_posix():dict(bytes=p.stat().st_size,sha256=sha(p))
              for p in sorted(GROUP.rglob('*')) if p.is_file()}
    assert all(not any(part in name.split('/') for part in ['__pycache__','Training','Validation','Test','Text_Embedding_Model','.venv','.git']) for name in manifest)
    assert all(Path(name).suffix not in ['.tex','.sty','.bib','.pyc','.aux','.log'] for name in manifest)
    target=DEST/'Group_1.zip'
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name in manifest:
            z.write(DEST/name,name)
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None
        assert {n.split('/')[0] for n in z.namelist()}=={'Group_1'}
        assert len(z.namelist())==len(set(z.namelist()))==len(manifest)
        for name,expected in manifest.items():
            with z.open(name) as f:
                assert hashlib.file_digest(f,'sha256').hexdigest()==expected['sha256']
    audit.update(runtime_entry_checks=runtime,packaged_file_count=len(manifest),zip_bytes=target.stat().st_size,
                 zip_sha256=sha(target),single_zip_root='Group_1',zip_and_directory_hashes_match=True,
                 actual_report_sha256=sha(GROUP/'report.pdf'),ready_to_submit=False,
                 report_note='Preserved current latest report unchanged; required personal author and contribution information is missing.')
    (DEST/'检查记录.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False),encoding='utf-8')
    manifest['Group_1.zip']=dict(bytes=target.stat().st_size,sha256=audit['zip_sha256'])
    (DEST/'SHA256SUMS.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
    note=f'''# 提交前必读：资料已整理，报告尚待补齐个人信息

本目录建立于2026-12-09。**当前尚不能认定为可直接提交的封版包**：报告缺少成员姓名/学号和真实分工，组号也需要对照Canvas确认。

## 已整理好的文件

```text
finish/
├── Group_1.zip                   只包含下方单层Group_1目录
├── Group_1/
│   ├── test_predictions.csv      原待提交预测，2625条
│   ├── report.pdf                最新final/report.pdf，已更换图4(b)
│   ├── code/                    46个Python文件、2个配置JSON、环境和运行说明
│   └── model/                   final_model.pt、使用说明、DINO许可证
├── 提交前必读.md                  本说明，不在提交ZIP内
├── 检查记录.json                  本地检查证据，不在提交ZIP内
└── SHA256SUMS.json               文件校验值，不在提交ZIP内
```

老师只要求上传一个命名正确的ZIP。补齐下列问题后，上传Group_1.zip（如Canvas组号不是1，应同时修改ZIP文件名和ZIP内顶层目录名）。**不要把整个finish文件夹重新压缩上传**，否则会混入检查资料和重复提交包。

## 必须补齐

1. **首页作者信息**：最新报告只有“AIAA 2205 Project”，没有成员姓名和学号。课程README第6、8节要求在作者栏列出每一名成员的全名与学号。
2. **贡献声明**：第5页Contribution Statement与References之间没有内容。课程要求按成员写明实际承担的模型设计、实现、实验、分析、报告工作。不能根据聊天历史推定每个人的贡献。
3. **Canvas组号**：当前沿用已有文件夹中的Group_1，但本机文件名不能证明Canvas登记组号就是1。应同时核对Canvas成员名单。
4. **最终LaTeX源稿同步**：课程要求使用所给CVPR2027的camera-ready LaTeX模板编译，保持默认页面/双栏/字号等设置。本地report_source/main.tex对应旧报告（标题、图和正文不同），不是最新版report.pdf的对应源码；上一轮图4修改是对PDF的修订。需要将最终内容及成员信息同步到对应LaTeX中再编译，不能直接编译旧源码覆盖最新版。现版首页摘要也采用跨双栏排列，补稿时应一并按官方模板核对。LaTeX源码在本地用于编译，**不放进提交ZIP**。

可提供以下信息以完成作者和分工部分；旧源码出现的三个姓名仅作为核对线索，不代表已确认的Canvas名单：

| 旧源码中的姓名 | 正式姓名是否一致 | 学号 | 本人实际分工 |
| --- | --- | --- | --- |
| Senhao MA | 待确认 | 待提供 | 待提供 |
| Buwei SHENG | 待确认 | 待提供 | 待提供 |
| Bokang GAO | 待确认 | 待提供 | 待提供 |

按当前课程README，截止为2026年12月9日23:59；迟交无分。请以Canvas最新通知为准。

## 已通过的检查

| 项目 | 结果 |
| --- | --- |
| 课程要求阅读 | final/AIAA2205Project/README.md的全部条款已核对 |
| 两套候选目录比较 | Group_ID与Group_1/Group_1仅report.pdf不同，其他提交文件一致 |
| 最终报告来源 | final/report.pdf，SHA-256 {audit['actual_report_sha256']} |
| 报告页数 | 5页：前4页正文，第5页贡献声明标题及参考文献；没有附录 |
| 报告主题覆盖 | 方法、实验设置、结果、分析、结论齐全；个人信息不齐全 |
| 报告视觉检查 | 全部5页已渲染检查；首页另用第二种渲染器核对数学符号 |
| 模型大小 | 182,345,621字节，小于严格的200,000,000字节上限 |
| CSV结构 | UTF-8，严格两列image_id/description，2625个唯一ID，完整覆盖Test，无空描述 |
| Python源码 | 46个文件均通过语法解析/编译检查，未改动模型实现 |
| 训练流程 | training_steps.json含37步，所有引用模块都在code内；--list实际运行成功 |
| 入口运行 | train_and_predict.py --help、训练流程--list、score_csv.py --help均退出0 |
| 依赖覆盖 | 直接导入的第三方包均由requirements.txt覆盖 |
| 既有完整推理证据 | 当前模型和Python源码SHA与上一轮全量Validation/Test运行完全一致 |
| ZIP结构 | 唯一顶层Group_1，没有Group_1/Group_1重复嵌套 |
| ZIP完整性 | {len(manifest)-1}个文件，通过CRC及全部文件SHA-256比对 |
| ZIP大小 | {target.stat().st_size:,}字节（{target.stat().st_size/1_000_000:.2f}MB） |

没有把课程图片、Text_Embedding_Model、虚拟环境、缓存、旧模型、LaTeX源码、构建文件或复现大特征混入ZIP。代码选择了.py入口，要求允许.ipynb或.py，不缺notebook。

## 本次补充的运行说明

保留原模型、原CSV、全部.py文件和最新PDF原样。只在提交副本中增加code/REPRODUCIBILITY.md，并在code/README.md及model/README.md增加指向它的链接。该说明记录原环境、本地较小显存运行命令及复现差异，避免把“近似均分复现”误写为“逐条完全一致”。

上一轮完整Validation实际得到0.74361837，原报告记录0.74355245。完整Test与待提交CSV有2576/2625条一致、49条不同。49条在本地固定特征下重复解码全部稳定；只改解码批大小24没有恢复原提交。按原图像批大小80抽查前三条，1条恢复、2条仍不同。**剩余差异尚未全部闭环**。没有隐藏Test标签，保留原待提交CSV，不依据Test输出挑选新的提交版本。

此次入口检查不是又一次全量推理或完整重训；全量证据来自前一轮实际执行，并用模型/源码校验值关联。完整日志及逐图评分仍在../../reproduction_20261208/。完整重训未在本机从头执行。

## 补齐之后

在对应LaTeX源稿中补齐个人信息与分工、同步最终图4和文字，编译并重新核对正文恰好4页，再将最终PDF保存至Group_1/report.pdf。然后重新打包并更新校验值，不能只改目录中的PDF而忘记更新ZIP。当前压缩包与目录的内容已完全一致。

检查依据是现有课程README及本地代码/报告；之前聊天里的邮件临时附件路径已失效，本轮没有重新读取那张邮件截图，也没有访问Canvas核实组号或通知。最终隐藏测试成绩与报告评分由老师决定。
'''
    (DEST/'提交前必读.md').write_text(note,encoding='utf-8')
    print(json.dumps({k:audit[k] for k in ['packaged_file_count','zip_bytes','zip_sha256','ready_to_submit']},indent=2))

if __name__=='__main__': main()
