# report1：论文问题清单处理

本轮对照实际代码和配置后修改，并非直接采用清单中的示例措辞。只更新独立的 report1 及其源码，原 report 和提交 ZIP 不变。

| 问题 | 实际处理 |
| --- | --- |
| 1. 评分项无定义 | 补充 sentence fit、concept、role、denoising 的监督或标量计算方式。最终 grader 来自 `oof_grader.py` 的训练集折外候选：三个目标分别是课程训练的语义 cosine、IDF 词 cosine、归一化概念重叠，再平均预测值；不能只依据 `grader.py` 的初始训练描述。Concept 是 IDF 加权 cosine，不是简单的标签支持占比。Role 是各字段经先验修正的加权平均对数概率。Denoising 最终使用替换词检测的 token-validity 对数概率，以截断后的平方根 IDF 加权，并非调用 `masked_score` 计算视觉信息保留量。 |
| 2. 数量及集成 | 写明三个 visual verifiers、两个 sentence-fit graders、三个 concept predictors、两个 role predictors、一个 denoiser。同类模型的分数跨视图平均。核对 `selected_recipe.json` 与 `risk.py`，verifier 数量包含主 verifier 及两个 extra verifiers。 |
| 3. 命名不一致 | 权重列表统一采用 likelihood、word match、sample consensus、visual verifier、sentence fit、concept agreement、role agreement、denoising；图中的短名仍对应这些同类信号。 |
| 4. 训练参数 | 初始 baseline 明确 encoder 冻结、decoder LR 0.0013、dropout 0.2、AdamW weight decay 0.015。根据 `caption.py` 的实际分词与频次规则，对 12,000 条训练描述重算词表为 1,417（含四个特殊 token）。这些参数限定为初始基线，未错误地泛化到所有后续训练阶段；后续完整阶段配置仍在 `training_steps.json`。 |
| 5. 未解释的 10^-5 | 删除“50.8% 的逐图分数提升超过 10^-5”这一半句。不新增未经计算的中位提升数字。 |
| 6. 历史与独立来源 | Table 3 题注明确写 Independent-run；Figure 6 继续标记 Historical comparison。第四页正文、图表结构和 Test 复现说明位置保留。 |
| 7. quadrant | 改为 four overlapping corner crops，与四个角上各覆盖约 2/3 宽高的实际裁剪一致。 |
| 8. ensemble | 明确四个 head 的 next-token **log probabilities** 平均，不采用清单示例中的“概率分布平均”，因为最终 recipe 未启用 mixture。 |

## 版面与证据

通过缩短重复的摘要、引言和区域说明，容纳了方法定义，没有缩小字号、改变模板间距或合并图表。最终仍为四页正文＋一页贡献声明和参考文献。Test 复现说明仍在第四页 “Selection and reproducibility”，未移回第三页。

未改模型、CSV、消融分数、bootstrap 区间、作者信息或贡献声明。报告没有新增推理实验；词表规模来自现有训练标签的确定性计数。

清单关于“增加任何内容都会挤到第五页”的表述过于绝对：不同页可通过删去重复表述分别重排。其 94/100 和折算 10.3/11 也不是老师正式评分，本轮不以这些预测分数作为承诺。

修改前备份：`report1_before_issue_fixes.pdf`。当前文件：`report1.pdf`；配套源码：`report1_source.zip`。
