# B32 参数备案（2026-12-09，学生侧自主开启）

报告：SCI论文全面评估报告_第三版，问题 5（数据协议对照仍缺失）与 A 类第 25 项。
目的：补两项缺失对照，回应"本地重划分无官方对照、无不过滤敏感性分析、2048 阈值
几何口径未定义"三条批评。只跑前向评测，不训练、不新增权重。

## 格点

### B32-a 不过滤敏感性（回应"no unfiltered variant is reported"）
- 数据集：DeepCrack、CrackForest、LCSD（3）
- 权重：各数据集 seed0 one-shot（与主网格同权重，P8/P9 已核）
- 条件：clean，关掉 2048 small-object 过滤（`--no-filter`）
- k：1、10（端点两端）
- 格点：3 × 2 = 6 格
- 对照：与已存过滤版同 k 同权重的 rule-A 值并排，看过滤与否是否改变结论方向

### B32-b 官方划分对照（回应"本地重划分、分数不可与已发表数比较"）
- 数据集：DeepCrack、CrackForest（LCSD 无官方划分，如实标注不做）
- 查询集：官方原生 test（DeepCrack 237 张，来自 DeepCrack_raw 提取目录；
  CrackForest 官方 val 24 张）
- 权重：各数据集 seed0 one-shot（训练侧不变，仍用本地重划分训练出的权重）
- 条件：clean，开过滤（与主网格同口径）
- k：1、10
- 格点：2 × 2 = 4 格
- 对照：与本地重划分 val 的同权重读数并排，量化"换官方划分后分数移动多少"

合计 10 格。

## 机时估算
- DeepCrack 官方 test 237 查询最重，clean 4 规则约 3–4 分钟/格；不过滤格查询更多。
- 全轮估计 30–50 分钟（RTX 3050 Laptop，峰值显存参照 P8/P9 约 1 GiB）。

## 实现要点
- fewshot.py 加 `--no-filter` / 划分开关，默认行为不变（不改动已有网格语义）。
- 输出落 `paper2/results/p10/`，不碰任何已有 p0–p9 产物与 `tables/*.tex`。
- seed0 权重先跑一格并复现已存过滤值作为正对照（开过滤时），不过即中止。

## git
- 跑前已提交备份；origin 永不 push。

## 12-11 追加 2：测试残留打进导师包（用户只读复查抓出）
- 我做 P10 表隔离编译烟测时留下的 `_mintest_p10.tex`（只 \input p10 表的独立预览壳）+ 同批 .aux/.log/.pdf 留在 `latex_ci/` 根目录。`_package_review.py` 第 137 行无差别收集根目录所有 .tex，所以 `_mintest_p10.tex` 被打进包内 `latex/`（.pdf/.aux/.log 因后缀不在白名单未进包）。**它无害但脏**：老师解包会看到正文根本不引用的孤立文件。
- 处置：① 删 4 个 `_mintest_p10.*` 残留 + 包内残留；② `_package_review.py` 收集逻辑加 `if name.startswith("_"): continue`（跳过 `_` 开头临时文件）；③ `_package_review.py` 门禁加"包内无 `_` 开头杂散 .tex/.aux/.log/.pdf"检查（`stray` 非空即 SystemExit）。
- **教训**：`_final_check.py` 全绿没拦住这个残留，因为它查的是"表/图引用完整性"，不查"根目录有无未被引用的杂散 .tex"——又一个门禁盲区。凡做隔离编译烟测，烟测壳必须用 `_` 前缀（已加过滤）且跑完即删。


## 12-11 追加：脚本与包内表不一致（用户连续只读复查抓出）
- 我把 p9_geometry/p10_protocols 的 tex 用 heredoc 内联写（不经脚本），导致**重跑脚本会生成退化版**（geometry caption `k=10` 纯文本 vs 包内 `$k{=}10$` 数学模式；protocols caption 丢 `$+0.10$`/`$-0.20$` 正负号）。处置：新建 `paper2/scripts/p10_tables.py`（含 load_p9/tbl_p9_geometry/load_p10/tbl_p10_protocols/num/PROVENANCE），统一用数学模式 `$k{=}10$`、`$+0.10$`/`$-0.20$`，provenance 用规范 `Section~ef{sec:provenance}`，并把两个表首行注释从错误的 `p4_tables.py` 改为 `p10_tables.py`。

## 12-11 追加 2：测试残留打进导师包（用户只读复查抓出）
- 我做 P10 表隔离编译烟测时留下的 `_mintest_p10.tex`（只 \input p10 表的独立预览壳）+ 同批 .aux/.log/.pdf 留在 `latex_ci/` 根目录。`_package_review.py` 无差别收集根目录所有 .tex，所以 `_mintest_p10.tex` 被打进包内 `latex/`（.pdf/.aux/.log 因后缀不在白名单未进包）。**它无害但脏**：老师解包会看到正文根本不引用的孤立文件。
- 处置：① 删 4 个 `_mintest_p10.*` 残留 + 包内残留；② `_package_review.py` 收集逻辑加 `if name.startswith("_"): continue`（跳过 `_` 开头临时文件）；③ 门禁加"包内无 `_` 开头杂散 .tex/.aux/.log/.pdf"检查。
- **教训**：`_final_check.py` 全绿没拦住这个残留，因为它查的是"表/图引用完整性"，不查"根目录有无未被引用的杂散 .tex"——又一个门禁盲区。凡做隔离编译烟测，烟测壳必须用 `_` 前缀（已加过滤）且跑完即删。