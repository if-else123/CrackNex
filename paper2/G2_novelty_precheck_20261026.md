# G2 新颖性预检（2026-10-26 13:30，只覆盖 arXiv）

## 检索范围与对照

- 检索接口：arXiv API（`export.arxiv.org/api/query`），匹配 title+abstract 全文关键词，按 relevance 排序，每次取前 10～15 条。
- **本文件只代表 arXiv 元数据层面的检索，不等于文献综述**。IEEE Xplore、ScienceDirect、Web of Science、Google Scholar 未查（需要用户所在网络的订阅与验证码），因此下面的"未命中"只能写成"arXiv 未命中"，不能写成"无人做过"。
- 检索有效性对照：同一批查询能命中已知相关文献（见下），说明查询词不是哑的；因此"未命中"至少排除了 arXiv 上标题/摘要层面完全对口的先例。

## 命中的相邻工作（按与本文的相关度）

| arXiv ID | 年份 | 标题 | 与本文的关系 |
|---|---|---|---|
| 2601.13059 | 2026 | Prototype Learning-Based Few-Shot Segmentation for Low-Light Crack on Concrete Structures | **最近的一篇**：同为双分支原型 + Retinex + 低光裂缝 few-shot。其摘要只讲架构（跨相似先验 mask、多尺度增强），未提 support 数量或训练种子。本文必须引用并明确区分：它提出架构，本文研究预算与可复现性。 |
| 2510.05266 | 2025 | Attention-Enhanced Prototypical Learning for Few-Shot Infrastructure Defect Segmentation | 原型 + 基础设施缺陷 few-shot，架构类，未研究 shot 预算。 |
| 2110.03674 | 2021 | Dense Gaussian Processes for Few-Shot Segmentation | 唯一命中 "support set size" 的 FSS 论文，方法是 GP 回归，不涉及训练种子或跨数据集符号。 |
| 2207.03398 | 2022 | Diagnosing and Remedying Shot Sensitivity with Cosine Few-Shot Learners | **分类**任务上的 shot sensitivity 概念（余弦分类器对 shot 数敏感）。说明"shot 敏感性"作为现象不新，本文的新意只能落在分割、训练/测试两侧拆解、种子级可复现。 |
| 1908.06391 | 2019 | PANet: Few-Shot Image Semantic Segmentation with Prototype Alignment | 1-shot 训练、1/5-shot 评测的经典协议来源之一；本文的"训练 1-shot 评测 5-shot"正是这一协议的延续。 |

## 对三条主张的分别判断

1. ~~**测试侧 support 预算的符号随数据集变**（DeepCrack/CrackForest 正、LCSD 负）。~~ **这条已被 addendum F 推翻（2026-10-26 16:06）**，不要再按原样写。同一 LCSD 上作者全配方权重为正（+2.63 显著 / +2.05 不显著），我们精简臂为负，所以符号是配方的不是数据集的。改写后的主张：**测试侧预算的效应处处不为零，但方向既不稳也不能跨配方迁移**。
   - 检索结论不变：arXiv 与 OpenAlex 反向引用均未命中"shot 预算方向随配方翻转"这类工作。
   - 这条现在反而更难被审稿人用"你的模型不行"打掉——作者自己的权重在同数据集上是正号，可作对照。
2. **训练侧 support 预算不是可靠杠杆**（三个数据集都没活过种子检验）。
   - arXiv 未命中。FSS 的 5-shot 训练本身有人做，但把它做成"训练 shot 效应 vs 种子噪声"的对照未见。
   - 负结果在 4 区应用刊的接受度低，这条更适合作为"协议建议"而不是主贡献。
3. **训练种子可复现性本身是数据集属性**（跨度 0.14～0.35 vs 2.91）。
   - arXiv 的 "few-shot segmentation + random seed / variance + seeds" 查询均为 0 命中，是目前最干净的一条。
   - 相邻的通用结论（深度学习结果对种子敏感）在别处早有，本文的新意是**在 few-shot 分割里量化它，并证明它会翻转单种子的符号结论**。这条最值得做成主贡献，也最需要在正文里给出可复跑脚本。

## 需要补做的检索（G2 正式判定前）

- Google Scholar / IEEE Xplore / ScienceDirect：关键词 "few-shot segmentation" + "support set size" / "shot sensitivity" / "seed variance" / "reproducibility"；以及裂缝检测领域的 "few-shot crack segmentation"。
- 反向引用：查 2601.13059（CrackFSS）与第一篇 CrackNex 的引用文献，看有没有人已经在做预算研究。
- 结论若仍是"未命中"，G2 可判为通过，但正文措辞只能是"据我们所知（to our knowledge）"，并附检索日期与数据库清单。

## 结论（初步）

G2 初步倾向**通过**：种子可复现性一条在 arXiv 上没有直接先例，裂缝 few-shot 的最近工作（2026）是架构路线，与本文不撞。但主贡献必须从"训练 shot 有没有用"改成"单种子结论不可复现 + 测试侧预算符号随数据集变"，并且要引用 2601.13059。正式判定等期刊数据库检索完成。

（arXiv ID 均按标题回查核对，2026-10-26 13:35；初稿里三个 ID 凭记忆写错，已更正，不再保留错值。）

## 附录：OpenAlex 反向引用与近邻检索（2026-10-26 13:55）

检索通道与阳性对照：先确认 OpenAlex 的 `cites:` 过滤器本身可用——对 CrackNex
（DOI 10.1109/icra57147.2024.10611660，OpenAlex W4392538737）按 `cites:W4392538737`
返回 18 条，与该记录的 `cited_by_count = 18` 一致；而用 `cites:doi:...` 写法返回 0
条，是过滤器语法不认 DOI 前缀，不是"没有引用"。空结果不能当证据，这条先排除。

**CrackNex 的 18 篇引用文献中，无一篇做训练/测试 support 预算分析。** 方向分布：
裂缝分割架构（CrackSight, V2net, CrackMamba, Crack instance segmentation,
U-Net+Transformer 组合、Crack-Net 迁移）、低光/Retinex（QRetinex-Net、
Event-Guided Low-Light Video SS）、无人机与结构健康监测综述、以及少量无关引用
（药片识别、脉冲网络、强化学习）。最接近的是 **F-SEGMAN（ICASSP 2026，few-shot
domain adaptation crack segmentation）**，仍是域适应路线。

裂缝 few-shot 方向的新检索结果（OpenAlex，2022 起）：

- **DPNet**（Knowledge-Based Systems 323:113733, 2025, Chen Xiaoming 等）——标题即
  "dual prototype few-shot semantic segmentation network for crack detection"。
  摘要未能从 OpenAlex/Crossref 取到（两边都没有 abstract 字段），Semantic Scholar
  限流；**须从 ScienceDirect 取全文摘要后再判**，重点看它报了几个 shot 设定、是否
  报告种子方差。
- **CrackFSS**（arXiv 2601.13059, 2026）——Retinex + 双分支原型 + 低光裂缝，已核摘要；
  与本文问题层不同（它做模型，本文做预算轴可信度），但必须引用。
- **Unified Few-Shot Crack Segmentation…3D measurement**（SSRN 2025 预印本）、
  **Prototypical Learning + E-FPN for culvert/sewer defects**（2025 预印本）、
  **FH-Net**（PLoS ONE 2026，频域+层级增强的表面缺陷 FSS）——均为架构路线。

结论未变：**预算轴可信度这条线在可及的检索面上仍是空的**，但"空"来自关键词检索，
不是系统综述；正式 G2 判定仍缺 IEEE Xplore / ScienceDirect / WoS 三库。

## 附：P2（mask 质量轴）的新颖性抽查（2026-10-26 16:22）

P2 的结论要能独立成立，前提是"评测期把 support mask 弄脏、在同一 k 下配对量效应"
这件事没人做过。做了一次关键词抽查（WebSearch，不是系统综述）：

- 查 "noisy support mask few-shot segmentation robustness annotation noise"、
  "support mask corruption few-shot segmentation 5-shot vs 1-shot degradation"。
- **命中都是"训练期加噪/丢像素增强"**：例如 Remote Sensing 2026 的 FSS 综述
  （MDPI 18(4):637）在策略一节写 "adding noise to support labels or dropping pixels"，
  语境是训练时让模型抗不完美监督，不是评测期剂量-响应。
- 其余命中都是常规地报 1-shot/5-shot 两个数（AGENet WACV26、SAM3-FSS、CRNet 等），
  **没有一篇把"固定 k、只改 support mask 质量、用同一批 support 图做配对差"当研究对象**。
- DPNet（KBS 323:113733）仍是同一篇 "A dual prototype few-shot semantic segmentation
  network for crack..."，ScienceDirect 直连返回 403，**摘要依旧未取到**，待查项不变。

判断：P2 这条轴在可及检索面上未命中，但同样只是关键词级证据；写进论文时须与
"训练期鲁棒增强"那类工作明确区分（我们是评测期诊断，不改模型、不重训）。正式判定
仍缺 IEEE Xplore / ScienceDirect / WoS。

## 附二：P3（融合规则对照）的新颖性抽查（2026-10-26 19:38，跑完 block 1 后补记）

检索词与命中面：
- 查 "few-shot segmentation prototype aggregation vs prediction averaging ablation"、
  "support mask annotation noise robustness few-shot segmentation perturbation test"。
- **原型级 vs 预测级聚合本身不是新轴**：命中里成串的是多原型/原型优化类方法
  （Multilevel support-assisted prototype optimization network, Sci Rep 2025；
  Prototype as query for FSS, Complex & Intelligent Systems 2024；
  dual-branch aggregation + edge refinement, Multimedia Systems 2025；
  以及 "uncertainty guided semi-supervised FSS with prototype level fusion" 这一
  类标题）。它们的共同点是**提出新的聚合模块以提高精度**。
- 抗噪那条线上有 PFENet++（"noise-filtered context-aware prior mask", TPAMI）与
  RPMG-FSS（robust prior mask guided FSS）——**必须先读再划界**：它们处理的是
  噪声先验掩码并把鲁棒性换成增益；我们不改模型、不重训、不提出模块。

所以 P3 的定位只能这么写，且论文里不许越界：
1. 它是**诊断对照**，用来判 P2 那条"均值池化原型对区域缺失不敏感"是不是池化规则的
   性质；不是方法贡献，规则 B/C/C2 是评测期的推理变体。
2. 可写成结论的部分是**符号随数据集变**：同一批 support、同一权重、同一 query 下，
   把原型平均换成逐 support 推理平均，在 DeepCrack/CrackForest 是 −0.25~−0.48，
   在 LCSD 是 +3.56~+4.07；OR 融合在 LCSD 是 −6.05~−7.75。这与 shot 轴（addendum F）、
   标注质量轴（addendum G）同形，是第三条互不相容的方向轴。
3. 未命中：没有任何一篇以"固定 k、固定权重、同时报告四种融合规则在同一批 support 上
   的配对差"为研究对象；这仍然只是关键词级证据，正式判定仍缺
   IEEE Xplore / ScienceDirect / WoS，PFENet++ 与 RPMG-FSS 两篇的正文尚未读。

DPNet（KBS 323:113733）摘要仍未取到，待查项不变。

---

## 附三：抗噪线两篇的摘要级划界 + DPNet 著录核死（2026-11-15）

三篇的 DOI 全部按 Crossref 逐条复核，不是凭记忆：

| 文献 | DOI（Crossref 核过） | 出处/年 | OpenAlex 摘要 |
|---|---|---|---|
| PFENet++: Boosting Few-Shot Semantic Segmentation With the Noise-Filtered Context-Aware Prior Mask | 10.1109/TPAMI.2023.3329725 | IEEE TPAMI，2023 在线（2024-02 卷期 46(2):1273-1289），被引 92 | 取到 |
| RPMG-FSS: Robust Prior Mask Guided Few-Shot Semantic Segmentation | 10.1109/TCSVT.2023.3265075 | IEEE TCSVT，2023-11，被引 48 | 取到 |
| DPNet: A dual prototype few-shot semantic segmentation network for crack detection | 10.1016/j.knosys.2025.113733 | Knowledge-Based Systems 323:113733，2025-07，被引 12 | **仍取不到**（Crossref 无 abstract 字段、OpenAlex inverted index 为空、ScienceDirect 正文页 403） |

**划界结论（只写摘要能撑住的话）：**

1. PFENet++ 的 "noise" 指的是**先验掩码生成里最大逐元素相关值容易被噪声特征带偏**，
   解法是引入上下文线索（CAPM）+ 噪声过滤；它的 support 掩码仍是干净标注。
   全文没有出现"把 support 掩码本身扰动掉再测性能"这一层。
2. RPMG-FSS 的 "robust" 指的是**单视角 support 监督有限、query-support 相似像素的位置
   信息被忽略**，解法是生成一个可泛化的鲁棒先验掩码。同样不是标注质量轴。
3. 两篇都是**提出模块换增益**；第二篇不做模块、不重训、只在固定权重上测
   "预算/质量/融合规则三个轴的方向能否迁移"。所以抗噪这个词在两边含义不同，
   Related Work 里必须显式区分：它们处理的是**特征侧噪声先验**，我们测的是
   **标注侧扰动的后果与可靠性**。这两句在正文里不许合并成"鲁棒性研究"。
4. DPNet 标题就是 dual prototype + crack，与本轴最接近的仍只是"用两个原型"这一点。
   摘要拿不到 → 按纪律**不写它做过或没做过 shot 网格**，只引不判；投前必须用
   学校 IP 或文献传递拿原文核一遍（这是唯一残留的 G2 未闭合项）。

**G2 现状**：关键词级与摘要级证据都指向前无重复；正文级（IEEE 全文）与三库
（IEEE Xplore / ScienceDirect / WoS）仍缺，需用户机构账号。判定从"待读两篇"
降级为"两篇已按摘要划界、只缺 DPNet 原文与三大库"。
