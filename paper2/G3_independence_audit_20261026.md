# G3 独立性自审：第二篇 vs 第一篇（2026-10-26）

目的只有一个：确认第二篇不是第一篇的重排，而是回答第一篇**自己写下来说没有做**的那件事。
证据全部来自第一篇已定稿的正文与 ESM 原句（投稿-SIVP 版），不凭记忆。

## 一、第一篇自己划的边界（原文）

- `latex/sections/discussion.tex:93`（Limitations）：
  > "We train one seed per variant (except DeepCrack A and E, which have two) … **We do not study 5-shot or cross-dataset transfer: both need trained weights we did not produce.**"
- `投稿-SIVP/ESM/esm.tex:190`：
  > "Our five LCSD variants carry standard deviations between 0.86 and 1.61 … Within that checkpoint family the standard deviation drops from 1.75 to 0.20 as the support set goes from one image to five … **We have no 5-shot variant of our own, so this is measured for us by the official pair rather than verified on our grid.**"

这两句把第二篇的位置钉死了：第一篇**只有 1 个训练种子**、**没有自己的 5-shot 权重**、**没有测过测试侧 shot 网格**。

## 二、第二篇新增的东西（都是第一篇没有的工件）

| 维度 | 第一篇 | 第二篇 |
|---|---|---|
| 训练侧 shot | 只训 1-shot；5-shot 只用官方权重做旁证 | 自己训 9 个 5-shot 臂（DeepCrack/CrackForest/LCSD 各 3 种子），与 9 个 1-shot 臂配对 |
| 训练种子 | 每变体 1 个（DeepCrack A/E 例外 2 个） | 每臂 3 个训练种子，可算跨度、可判"可辨/不可辨" |
| 测试侧 shot | 固定，不扫 | k ∈ {1,2,3,5,10} 全域 |
| 官方权重 | 只在原生 shot 评测一次 | 官方 resnet50 1-shot/5-shot 各扫整条 k 曲线（addendum F） |
| support 标注质量 | **完全没碰**：第一篇的 support mask 一律是数据集给的干净标注 | 四类扰动（腐蚀/膨胀/边界抖动/块丢失）× 两档 × k∈{1,2,5} × 三数据集 = 69 格，档位由裂缝宽度实测定（addendum G，计划书 §7.3） |
| 结论对象 | 哪个变体更好 | 哪个预算轴是可靠杠杆；符号是否跨数据集/跨配方稳定；标注质量是不是杠杆 |

新增权重 15 个、新增评测格点数以十计，全部在 `paper2/scripts/run_batch_p1.py` 的预注册队列里。

## 三、第二篇必须承认的重叠（写进 Data/Protocol 段）

1. 第二篇的 1-shot 臂**复用第一篇的权重**，不重训；同数据集同 crop 同 6k 预算。
2. 第一篇 ESM 已报告过官方 1-shot/5-shot 对的 sd 从 1.75 掉到 0.20。第二篇的差别是**用自己训的 5-shot 臂复验**，得到的是相反的一半结论：LCSD 上跨度确实收缩（s=1 三种子 2.91 → s=5 三种子 **1.63**），但均值没涨——3×3 补齐后均值差还从 +0.22 翻成 −0.51；DeepCrack 上跨度根本不掉（0.32→0.35）。也就是说"5-shot 更稳"这条只在 LCSD 成立、只成立在方差上，且不带来均值收益。
   **点名作废**：本文件此前写的"2.91 掉到 0.12"用的是 s=5 只有两个种子时的读数，`SV_LCSD_H_s5_seed2` 落地后 0.12 已作废，正确值是 1.63。
3. 第二篇不重复第一篇的变体消融（A/B/C/D/E/H 的架构比较），只把 H 当固定架构，A 只做一次对照。

## 四、独立性判定

**通过**，但要盯住一处软肋：第一篇那句"5-shot needs weights we did not produce"读起来像是"没做"，第二篇如果只写"我们补了 5-shot"，会被看成续篇而不是独立稿。所以第二篇的 RQ 必须写成**可靠性问题**（"support 预算这个旋钮到底靠不靠得住"），而不是"补做 5-shot"。前者第一篇没有问过，后者是填空。

三条可写进 Abstract 的独立句：

1. 训练侧 support 预算在三个数据集上都没通过种子检验（+0.17 / −0.34 / 不可辨）。
2. 测试侧 support 预算的方向既不稳，也不能跨配方迁移：DeepCrack +、CrackForest +，我们自己的 LCSD 臂非正，但作者全配方权重在 LCSD 上为正（+2.63 显著 / +2.05 不显著，addendum F 已判完，见计划书 §7.1.7）。**（2026-10-26 20:05 按 addendum H 补强）** 同一权重、同一批 query 下，LCSD 的 k=1→k=10 斜率在原生原型池化下是 −0.41 [−1.52,+0.71]（含 0），在逐 support 预测平均下是 **+3.66 [+2.54,+4.78]**，在多数投票下 +3.49，在 OR 下 −8.16——所以这句要从"不能跨配方迁移"升级成"**不能跨配方、也不能跨融合规则迁移**"。
3. 少样本裂缝分割的种子复现性本身是数据集依赖的（跨度 0.32 / 0.27 / 2.91），所以任何单种子报告都不可判"可辨"——包括第一篇自己的。
4. （addendum G/P2 落地后新增）support 标注的**几何失真方向不能从"标注变脏"推出来**：把 support mask 擦薄在 DeepCrack 是 −0.88 [−0.93,−0.82]、在 LCSD 是 **+2.06** [+1.87,+2.25]；擦掉整块区域（32×32 块丢失）在 18 格里 14 格区间含 0、最大点估 0.08。第一篇从不在推理期改 support，也没有任何表格能支持或反驳这一条。
5. （addendum H/P3 落地后新增）**把模型原生的原型池化换成预测级融合，LCSD 上值 3.7–4.1 个 mIoU 点，DeepCrack/CrackForest 上反而掉 0.25–0.48**；而且 P2 那条"对区域缺失不敏感"在四种融合规则下同样成立，说明它不是池化的性质。第一篇的 6k 表全部只在原生池化下测过一次，没有任何一格能把这条支持或反驳。
   写作纪律：规则 B/C/C2 是**诊断件**，不得写成方法贡献（它们每条 query 多跑 k 次前向）；可写的结论是"support 到底怎么用"这个推理期选择本身是数据集依赖的。

## 五、与 G2 的接口

G2 的最近邻威胁是 CrackFSS（arXiv 2601.13059，Retinex + 双分支原型 + 低光裂缝）。它做的是"更好的模型"，第二篇做的是"预算轴的可信度"，不在同一问题层。它仍必须引用并划清界限：它没有报告训练/测试预算的分离，也没有报告种子跨度。

DPNet（Knowledge-Based Systems 323:113733, 2025）标题即"dual prototype few-shot semantic segmentation for crack detection"，经 Crossref 核实存在，但摘要未能从开放接口取到（OpenAlex/Crossref 均无 abstract，Semantic Scholar 限流）。正式 G2 判定前需从 ScienceDirect 取摘要核对其是否涉及 shot 数量。
