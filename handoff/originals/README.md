# 快速接手

1. 解压完整ZIP，先阅读00_项目交接说明_先读.md。
2. 用Python运行04_校验与构建/verify_manifest.py检查文件完整性（无需torch）。
3. 进入01_可运行项目，按交接说明创建环境。
4. 当前最佳：captioning/runs/dinov2_transformer_336_decoder4_seed2206/best_model.pt，验证0.690574467。
5. 先复现Validation，再用train_transformer_continue.py启动新的微调阶段，命令见交接说明第8节。
6. 不要直接提交03_旧提交产物；正式报告尚未完成。

本包包含完整数据和模型，因此较大。无需复制原机器Windows虚拟环境；无需使用原服务器账号。
