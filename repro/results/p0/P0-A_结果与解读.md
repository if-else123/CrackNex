# P0-A 实测结果（零训练 k-shot 扫描）

**日期**：2026-10-25
**状态**：已跑完（退出码 0），只写 `paper2/`，未触碰第一篇任何文件
**对应计划**：`02-期刊/第二篇_独立稿件_可行性计划书_v1.1.md` §7.1 P0-A

---

## 1. 跑的是什么

- 权重：第一篇 6k 主结果的 H（`--no-decomp --no-pfm`）1-shot checkpoint，
  `outdir/ablation_6k/{dataset}/aspp_ssp/seed0/resnet50_1shot_aspp_ssp_final.pth`（每份 196,346,903 字节）
- 变量：k ∈ {1, 2, 3, 5, 10}，只改测试时的 support 数，**不重训**
- 数据集：DeepCrack、CrackForest
- 评测：`test_ablation.py --shot k --no-decomp --no-pfm --n-class 1 --eval-resize 256`，脚本固定跑 5 个 eval seed（`set_seed(0+seed)`）
- 规模：2 数据集 × 5 个 k = 10 次调用 / 50 次评测
- 产物：
  - `paper2/results/p0/{dataset}/H_shot1/k{k}/{seed0..4.json, summary.json}`
  - `paper2/results/p0/{dataset}/H_shot1/k{k}_support_ids.json`（本次新增的 support id 记录）
  - `paper2/logs/p0/{dataset}_H_shot1_k{k}.log`
  - 汇总：`paper2/results/p0/p0a_table.md` / `.csv`
- 复现脚本：`paper2/scripts/run_p0a.sh`、`record_support_ids.py`、`aggregate_p0a.py`

## 2. 协议核对（前提条件）

k=1 必须复现第一篇的数字，否则整张表不可比：

| 数据集 | 本次 k=1 | 第一篇（`tables/ablation_table.tex:19`） | 判定 |
|---|---|---|---|
| DeepCrack | 84.748 ± 0.3563 | 84.75 ± 0.36 | 一致 |
| CrackForest | 73.4232 ± 0.3130 | 73.42 ± 0.31 | 一致 |

结论：评测协议（crop 256、5 eval seed、mIOU 口径、H 的 flags）与第一篇对齐，k 之间的差异不是协议差异。

## 3. 主表

| 数据集 | k | mIoU | std | Δ vs k=1 | Welch 95% CI（vs k=1） |
|---|---|---|---|---|---|
| DeepCrack | 1 | 84.75 | 0.36 | — | — |
| DeepCrack | 2 | 85.30 | 0.30 | +0.55 | [−0.03, +1.12] |
| DeepCrack | 3 | 85.42 | 0.15 | +0.67 | [+0.20, +1.15] |
| DeepCrack | 5 | 85.58 | 0.13 | +0.83 | [+0.36, +1.30] |
| DeepCrack | 10 | 85.59 | 0.07 | +0.85 | [+0.40, +1.30] |
| CrackForest | 1 | 73.42 | 0.31 | — | — |
| CrackForest | 2 | 73.62 | 0.08 | +0.20 | [−0.21, +0.60] |
| CrackForest | 3 | 73.67 | 0.13 | +0.25 | [−0.17, +0.67] |
| CrackForest | 5 | 73.83 | 0.06 | +0.41 | [+0.01, +0.80] |
| CrackForest | 10 | 73.95 | 0.00 | +0.52 | [+0.13, +0.91] |

CI 用 Welch + t(4)=2.776 的保守写法（df 未做 Satterthwaite 修正，偏宽）。**不同 k 不配对**，理由见 §5。

逐点增量（DeepCrack）：1→2 +0.55、2→3 +0.13、3→5 +0.16、5→10 **+0.01**。
逐点增量（CrackForest）：1→2 +0.20、2→3 +0.05、3→5 +0.16、5→10 +0.12。

## 4. 能下的结论与不能下的结论

**能下（P0-A 范围内）**：

1. 单靠测试时多吃 support（权重不变），两个数据集都出现均值单调上升且**饱和**：DeepCrack 在 k≈5 之后基本平掉（k=5→10 = +0.01，远小于 2×std）。
2. 方差**大幅收缩**：DeepCrack std 0.36 → 0.07（k=10），CrackForest 0.31 → 0.06（k=5）。这是 support 抽样方差的收缩，不是模型变稳。
3. 绝对增益**很小**：DeepCrack +0.83（约 1 个百分点），CrackForest +0.41。DeepCrack 上 k=2 的单点增益 CI 跨 0，说“两张图就够”现在还不行。

**不能下（必须留给 P0-B / P1）**：

1. 不能说“多 support 的收益来自训练时见过多 support”——P0-A 的权重全程是 1-shot 训练的，这只测到测试时预算。
2. 不能把方差收缩当新发现——第一篇 ESM §S1 已在官方 1-shot/5-shot 对上报告 std 1.75 → 0.20。
3. 不能说 k 的收益在架构上稳健——只测了 H（DeepCrack 的 D 对照还没跑）。

## 5. 一个原计划只敢写成“未核实”的东西，现在有数了：k=1 的 support 不嵌在 k>1 里

`paper2/scripts/record_support_ids.py` 按 `test_ablation.py` 完全相同的抽样路径重放（`set_seed(base+seed)` → 顺序 `__getitem__(i)`，不做前向），把每个 seed、每个 query 实抽到的 support id 落盘。

| 数据集 | 对比 | query 数 | 首个 support 与 k=1 相同的比例 | 随机水平 |
|---|---|---|---|---|
| DeepCrack | k=2 vs k=1 | 485 | 2.47% | ~1.0%（池 97） |
| DeepCrack | k=3 vs k=1 | 485 | 1.86% | ~1.0% |
| DeepCrack | k=5 vs k=1 | 485 | 2.06% | ~1.0% |
| DeepCrack | k=10 vs k=1 | 485 | 2.27% | ~1.0% |
| CrackForest | k=2 vs k=1 | 55 | 25.5% | ~10%（池 11） |
| CrackForest | k=5 vs k=1 | 55 | 14.5% | ~10% |
| CrackForest | k=10 vs k=1 | 55 | 20.0% | ~10% |

DeepCrack 上逐个查了命中的 query 下标：**只有 `i=0` 在每个 seed 都必然相同**（此时随机状态尚未分叉），其余是零星巧合。→ 计划 §7.5 的“配对默认不成立”从假设变成实测：**k 之间只能做非配对比较**。

## 6. 两个必须写进论文设计里的数据集事实

1. **CrackForest 的有效 support 池只有 11 张**（`val.txt` 24 张过 PFENet 小目标过滤后剩 11 张，valid queries 也是 11 个）。因此 k=10 等于“除 query 外全部用上”，抽样退化：5 个 seed 的 mIoU **完全相同（73.9454，std=0.0000）**。这不是“k=10 特别稳”，是**没有抽样自由度**。CrackForest 上的 k 曲线到 k=10 已经被池子截断，不能解释成“还没饱和”。
2. **CrackForest 的测试集只有 11 个 query**，效应量 0.2–0.5 个点，CI 宽度约 0.4。它更适合当“方向一致性”证据，不适合当主效应证据。

DeepCrack 池 97、query 97，没有这个问题。

## 7. G0 闸门的当前判定

| 判据 | 状态 | 依据 |
|---|---|---|
| G0-1 非单调/饱和（≥2 个数据集） | **成立（字面）** | 两个数据集在 k=2 之后的逐点增量都小于 2×（k=1 的 std）；DeepCrack k=5→10 = +0.01 |
| G0-2 方差收缩 | **成立** | DeepCrack 0.36→0.07，CrackForest 0.31→0.06（但此条单独不算，ESM 已报告） |
| G0-3 训练×测试交互（P0-B 的 5-shot 权重 k=5 vs P0-A 的 1-shot 权重 k=5，差 ≥2×std） | **未测** | 需要一次 DeepCrack H s=5 的重训 |
| G0-4 排序变化 | **未测** | 需要 D 或第二个变体 |

**诚实结论**：P0-A 同时满足了 G0-1 与 G0-2，按计划字面 G0 已可放行；但这两条的实质内容是“**多给 support 有小幅、会饱和的均值增益，并且抽样方差塌缩**”，前者接近计划 §5 警告的“单调常识”，后者与 ESM §S1 重叠。**仅凭 P0-A 还不足以支撑一篇独立论文**，决定性的仍是 G0-3：训练时见过 5 个 support 的权重，在测试 k=5 时是否明显好于只见过 1 个的权重。

## 8. 下一步（P0-B，需单独同意后才开跑）

- 内容：DeepCrack 上重训 **H，`--shot 5`**，其余与第一篇 6k 完全一致（crop 256 / 6000 updates / batch 1 / fp32 / seed 0 / `--no-decomp --no-pfm`）
- 开跑前先做 10 iter 显存烟测（fp32，峰值必须 < 3.6 GiB，否则这条轴直接砍掉，不降 crop）
- 训练后在同一 k 网格评测：5 次调用 / 25 次评测
- 预计：1–1.5 h 训练 + 分钟级评测（P0-A 实测 k=10 的 5 个 seed 约 6 min，k=5 约 3 min）
