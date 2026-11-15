# 图5-1 / 图5-2 生成证据链（毕设论文 v1.1）

- 权重：outdir/ablation_6k/{DeepCrack,CrackForest}/D/seed0（变体D，四模块全开，6000 Episode，裁剪256，fp32，train_ablation.py，git d4684cf，见各 train_config.json）
- 评测口径：256 中心裁剪、set_seed(0)、逐 episode 前向，与表5-1/5-2 的 seed0 结果同源
- regen_vis_6kD.py：逐样本可视化面板生成
- regen_montage_6kD.py：4行3列拼版（成图 1789x2351）
- regen_log.json：生成日志（样本名单、权重路径、时间）
- 成图归档：06-毕设改稿/图5-1_DeepCrack可视化结果_6kD.png、图5-2_CrackForest可视化结果_6kD.png
- 2026-11-15 从 .tmp_thesis_check/ 复制入仓库归档（只前向不训练，表格数字未动）
