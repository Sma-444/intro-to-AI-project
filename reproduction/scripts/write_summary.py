"""Write a Chinese handoff based strictly on completed evidence files."""
import json
from pathlib import Path

BASE=Path(__file__).resolve().parent

def main():
    val=json.loads((BASE/'Validation_ib16_db4/result.json').read_text())
    test=json.loads((BASE/'Test_ib16_db4/result.json').read_text())
    diag=json.loads((BASE/'batch_sensitivity.json').read_text())
    repeat=[r for r in diag['cases'] if r['batch']==4]
    large=[r for r in diag['cases'] if r['batch']==24]
    probe=json.loads((BASE/'original_batch_predictions.json').read_text()) if (BASE/'original_batch_predictions.json').exists() else None
    probe_text='原图像批大小80的诊断未完成；不能把残余差异具体归因于某一个底层算子。'
    if probe:
        p=probe['cases']
        probe_text=(f"前{len(p)}条差异还按原图像批大小80、解码批大小24重新运行，保持原文件排序和批次边界。"
                    f"其中{sum(r['same_as_submitted'] for r in p)}/{len(p)}条恢复为原提交文本，"
                    f"{sum(r['same_as_repeat'] for r in p)}/{len(p)}条仍与本地16/4结果一致。"
                    '具体图像特征差值见 encoding_sensitivity.json，句子见 original_batch_predictions.json。'
                    '这只是小样本对照，不能外推为全量Test逐条一致。')
    text=f'''# 最终模型独立推理复现及报告修订

完成日期：2026-12-09。目录沿用任务启动日期 reproduction_20261208。

## 实际结果

| 项目 | 结果 |
| --- | --- |
| Validation样本 | 2500张，完整ID集合，无重复或空描述 |
| 独立复现均值 | {val['mean_cosine']:.8f} |
| 原记录均值 | 0.74355245 |
| 差值（复现减原记录） | {val['difference']:+.8f} |
| Test样本 | 2625张，完整ID集合，无重复或空描述 |
| 与待提交CSV逐条完全一致 | {test['matching']}/2625（{test['matching']/2625*100:.4f}%） |
| 不同描述 | {test['different']}条，见 evidence/Test/prediction_differences.json |

验证均值在四位小数上均为0.7436，确认接近原记录。Test并非逐条完全一致。
没有Test参考答案，因此不能从这次比对判断两个CSV谁的老师评分更高。

## 环境与执行边界

- 使用最终 model/final_model.pt，SHA-256：e3169bf91b073cb5becc14a6f81955aa13bbd5e9dcb1559750d3ecf57828042d。
- 原待提交CSV保持原样，SHA-256：709bb97d29cc5aa7c76d6d57a59bb4d397c5597e59e636063b189dccfb960346。
- 本地：Windows、Python 3.12.16、RTX 5060 Laptop约8GB显存、PyTorch 2.9.0+cu128、torchvision 0.24.0+cu128、Transformers 4.57.3、timm 1.0.22，其余模型依赖也按requirements.txt固定。
- 原README：Linux、Python 3.12、RTX PRO 6000 Blackwell。操作系统、GPU及未记录的底层库不能视为相同环境。
- 全量Validation和Test统一 image_batch=16、decode_batch=4、workers=0、threads=4、PYTHONHASHSEED=0。
- 原80/24尝试在高分辨率编码时实际遇到CUDA显存不足；失败记录保存在工作目录 Validation_ib80_db24.log。
- checkpoint内risk30、beam=8、每图192条采样描述等模型/搜索参数保持原样；没有重新训练或调整评估标签。
- 使用提交代码的 train_and_predict.predict 和 score_csv.score；外层脚本增加进度和缓存，未修改提交模型代码。
- 断点缓存生成于此次独立运行。中断后恢复复用缓存；environment.json校验代码、模型、环境和批大小。Validation恢复后的CSV SHA与分数保持一致。
- result.json中的seconds是该次进程的推理耗时，恢复进程会覆盖该字段；不能当成整个任务总耗时。完整执行过程以追加日志为准。

## 差异诊断

对全部{len(repeat)}条差异固定同一份已缓存视觉特征、同一checkpoint和图像全局采样索引：

1. 再次运行decode_batch=4：{sum(r['same_as_repeat'] for r in repeat)}/{len(repeat)}条与本地全量运行一致。
2. 仅改为原decode_batch=24：{sum(r['same_as_submitted'] for r in large)}/{len(large)}条匹配原提交；{sum(not r['same_as_repeat'] for r in large)}/{len(large)}条相较本地batch=4发生变化。
3. {probe_text}

本地可复现性与原平台逐条一致是两个结论。以上实验只能支持已观察到的批大小影响；尚未用原Linux/GPU环境做完整对照，不能宣称所有残余差异均已唯一归因。原推理代码对每张图按全局索引设定采样随机数；没有重新设随机种子来挑选有利结果。

**提交建议：保留原待提交CSV。** 本次CSV作为独立复现证据。若必须达到逐字一致，再由原作者在原环境按README的80/24配置运行并交叉核验；不要根据无标签Test输出或少量肉眼观察决定替换提交版本。

## 图4(b)及关联文字

- 新图：validation_00843.jpg，按本次cosine升序第1250/2500，位于两个中央样本之一。
- 百分位采用100×(rank−1)/(n−1)=49.9799919968%，四舍五入为50th percentile。它是下中位数样本；不是均分或“得分50%”。
- cosine=0.7620233297348022。图中保留三位小数仍显示0.762，这是新图实际重算值，未沿用旧图数值。
- Output：a person on a bike is jumping through the woods.
- Reference：a person on a bike is jumping through the air.
- 经查看原图，骑车者和自行车在树林中腾空，两句均有图像依据。新标题为Different emphasis；分析解释描述重点不同，不再把它归因为计数错误。
- 已更新照片、标题、cosine、Output/Reference、彩色短语、图注、图4解释段落，以及结论中将差异一概称为错误的措辞。
- 原(a)/(c)也用本次逐图结果核验；文本及三位小数分数保持一致，排名四舍五入仍为10th/90th。
- 使用用户附件report(3).pdf作为基底，而不是旧final/report.pdf。只有第4页修改，其他四页逐页像素校验一致。新版第4页用PyMuPDF和Poppler均渲染检查。
- 没有发现对应最新版的LaTeX源文件，因此提供PDF修订副本、独立图4 PDF/PNG、原始替换照片、可复制文字和可复现编辑脚本；旧LaTeX项目未被伪装为新版源码。
- 原报告整体/分组统计保留原作者的记录。图4注明取自独立推理；原始评估和本次复现精确均值在本说明中分别列出。

## 文件位置

- report/report_revised.pdf：修改后的完整5页报告。
- report/figure4_revised.pdf、figure4_revised.png：新版图4。
- report/replacement_validation_image.jpg：未经生成或修饰的原始验证照片副本。
- report/replacement_text.md：替换内容、排序依据和英文分析。
- evidence/Validation：完整预测、逐图评分、结果和环境。
- evidence/Test：完整预测、与原待提交CSV的逐条差异、结果和环境。
- evidence/*.log：全量推理和对照诊断日志。
- scripts：本次脚本的审计副本。这些脚本按原工作目录布局寻找final数据，并不是一个独立可搬动的训练项目。
- SHA256SUMS.json：交付文件校验值。

## 在当前电脑再次运行

从 E:/HKUST课程/AI/Introduction to AI 执行：

```powershell
& 'AIAA2205Project/reproduction_20261208/run_reproduction.ps1' -ImageBatch 16 -DecodeBatch 4
& 'AIAA2205Project/reproduction_20261208/run_diagnostics.ps1'
```

第一次命令默认复用本任务缓存，用于恢复/校验；若要求再做一次完全冷启动，应把原脚本和匹配环境放到另一个独立工作目录，或使用原提交README的命令写入新的输出目录。不要把缓存恢复耗时当成冷启动性能。

环境、模型、完整数据和大特征缓存未重复放入交付目录，以控制体积。本次交付不覆盖原模型、原CSV或原PDF。
'''
    out=BASE/'deliverables';out.mkdir(exist_ok=True)
    (out/'复现与修改说明.md').write_text(text,encoding='utf-8')
    print(text)

if __name__=='__main__':
    main()
