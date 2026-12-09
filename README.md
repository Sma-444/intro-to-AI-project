# AIAA2205 图像描述生成项目 —— 交付与复现归档

本仓库保存 AIAA2205 课程项目（图像描述生成）的全部可公开材料。**大文件通过 Release 资产分发**，仓库本身只保存文本与源码。

## 目录

| 目录 | 内容 |
| --- | --- |
| `captioning/` | 原始训练代码、实验记录与研究资料（交接包，见根目录 README.md） |
| `handoff/` | 交接说明、原机器环境、迁移检查结果 |
| `report/` | **最终报告**：`final-report.pdf`（提交终稿）、`latex/`（LaTeX 源码、图表、消融证据）、`reviews/`（评审与修改记录）、`history/`（历史版本与源码包） |
| `submission/` | **课程提交物**：`test_predictions.csv`、`code/`（46 个模块 + README + 依赖）、`model/`（模型说明与许可证） |
| `reproduction/` | **独立复现证据**：`evidence/`（逐图余弦打分、复现预测、差异清单、环境记录）、`deliverables/`、`logs/` |
| `scripts/` | `audit/`（提交校验脚本）、`build/`（报告构建脚本） |

## 大文件

见 `release-assets.json` 与 Release 页。核心资产：

- `final_model.pt` —— 最终 4 头模型（182 MB），推理所需全部权重、词表、caption bank 与解码设置；
- `Group1-as-submitted.zip` —— 实际提交的课程压缩包（168 MB）；
- `handoff-2026-11-25` 下的 21 个资产 —— 课程图片、MiniLM 评分模型、DINO 预训练权重、历史实验 checkpoint。

## 结果口径

- 原验证均值 0.74355245，独立复现 0.7436184，报告均写作 0.7436（2,500 张）。
- 验证集 bootstrap 95% 区间 [0.7361, 0.7508]，仅反映图像重采样波动，不消除选模偏差。
- 独立 Test 推理与原提交 CSV 有 2,576/2,625 条一致、49 条不同，成因是服务器与笔记本的跨设备数值差异。

## 课程边界

Training 用于拟合，Validation 只用于选择与评分，Test 只做最终推理；未使用外部图文训练数据、预训练文本解码器或完整 VLM；提交 checkpoint 严格小于 200 MB。验证相似度不是正确率，也不是课程正式分数。
