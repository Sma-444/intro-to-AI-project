# 提交前必读：封版包已完成

本目录于 2026-12-09 重新整理。相比上一版，**报告首页作者信息和第 5 页贡献声明已补齐**，ZIP 已重新打包并更新校验值。当前状态：可以提交，唯一待你本人确认的是学号与姓名的对应顺序（见文末）。

## 目录内容

```text
finish/
├── Group_1.zip                   上传这个文件（唯一顶层目录 Group_1，57 个文件）
├── Group_1/                      与 ZIP 内容逐字节一致，供核对
│   ├── test_predictions.csv      2,625 条预测
│   ├── report.pdf                5 页：正文 4 页 + 第 5 页贡献声明与参考文献
│   ├── code/                     46 个 .py、2 个配置 JSON、README、REPRODUCIBILITY、requirements
│   └── model/                    final_model.pt、README、DINO 许可证
├── 提交前必读.md                  本说明，不在 ZIP 内
├── 检查记录.json                  本地检查证据，不在 ZIP 内
└── SHA256SUMS.json               58 项校验值，不在 ZIP 内
```

上传时只传 `Group_1.zip`。**不要把整个 finish 文件夹压缩上传**，否则会混入检查资料。

## 本轮补齐的内容

| 项目 | 结果 |
| --- | --- |
| 首页作者栏 | 三栏作者块，左起 `Senhao MA / Student ID 50034001`、`Bokang GAO / Student ID 50035017`、`Buwei SHENG / Student ID 50034130`，取代原来只有“AIAA 2205 Project”的一行 |
| 贡献声明 | 第 5 页 `Contribution Statement` 标题下按同一顺序三段英文（72/73/65 词），写明各人在训练阶段的实际工作与报告分工，含 0.54→0.695→0.7436 的迭代记录；声明位于 `References` 之前，符合课程第 8 节 |
| 正文页数 | 仍为 4 页；第 5 页只放贡献声明与参考文献；无附录、无补充材料 |
| 参考文献 | 4 条，随声明整体下移，内容未改 |
| 打包 | `Group_1.zip` 重新生成，57 个文件，167,660,651 字节；CRC 与逐文件 SHA-256 已比对 |
| 报告校验 | `report.pdf` SHA-256 `df56653538b067e56a2d7d53f47faf409d4cba5a8a4e1314a254a83e2b9c4927` |

原报告（无作者信息版）已备份在 `final/_build/report_v1_no_author_block.pdf`，可用于回退。

## 已通过的检查

| 项目 | 结果 |
| --- | --- |
| 课程要求 | `final/AIAA2205Project/README.md` 第 1–9 节逐条核对 |
| 目录结构 | `Group_1/{test_predictions.csv, report.pdf, code/, model/}` 齐全，无嵌套重复目录 |
| CSV 结构 | UTF-8 无 BOM，严格两列 `image_id,description`，2,625 行、2,625 个唯一 ID，与 `Test/` 的 2,625 张图完全对应，无空描述，ID 无 `.jpg` 后缀 |
| 描述文本 | 平均 10.55 词，最短 5 词，最长 22 词，无乱码 |
| 模型大小 | 182,345,621 字节，严格小于 200,000,000 字节 |
| Python 源码 | 46 个文件通过语法编译检查，未改动模型实现 |
| 依赖覆盖 | 直接导入的第三方包均由 `requirements.txt` 覆盖 |
| ZIP 完整性 | 唯一顶层 `Group_1`，57 个文件，CRC 与全部文件 SHA-256 逐个比对通过 |

没有把课程图片、`Text_Embedding_Model/`、虚拟环境、缓存、旧模型、LaTeX 源码或构建文件混入 ZIP。

## 仍需你知道的三件事

1. **学号与姓名已按你确认的对应填写**：`Senhao MA = 50034001`、`Bokang GAO = 50035017`、`Buwei SHENG = 50034130`，作者栏与贡献声明的顺序都是 Senhao → Bokang → Buwei。
2. **Canvas 组号按你确认的 1 使用。** ZIP 文件名与顶层目录名均为 `Group_1`。假如 Canvas 实际不是 1，两者必须同时改名。
3. **这份 report.pdf 不是由当前 `final/report_source/` 里的 LaTeX 编译出来的。** 那份源码对应的是更早一版报告（标题、图、正文均不同），本机也没有 LaTeX 环境；本轮是在最终版 PDF 上直接补齐作者块与贡献声明，页面尺寸、双栏、字号、图与参考文献均保持原样。课程要求用所给 CVPR2027 模板编译，若老师要求提交 LaTeX 源稿，需要先把最终正文回写进模板再编译——但按第 6 节，LaTeX 源稿本身**不进** `Group_1.zip`，所以不影响本次提交。

## 关于分数口径（沿用上一轮记录）

- 报告与模型说明记录的原验证分数为 **0.74355245**（2,500 张），报告中写作 0.7436，二者一致。
- 上一轮独立重跑得到 0.74361837，与记录值有 6.7e-5 的差异；完整 Test 重跑与待提交 CSV 有 2,576/2,625 条一致、49 条不同，49 条在固定特征下重复解码稳定，差异未完全闭环。详见 `reproduction_20261208/` 与 `code/REPRODUCIBILITY.md`。
- 保留原待提交 CSV，没有根据 Test 输出挑选新版本。

截止时间以 Canvas 最新通知为准（课程 README 写的是 2026-12-09 23:59，迟交无分）。
