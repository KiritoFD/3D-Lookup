# 2023–2026 顶会与前沿 3D 碑帖/铭文读取与修复深度调研报告

> **调研范围**：CVPR / ICCV / ECCV / ACM MM / AAAI / ACL / EMNLP / *Nature* / *The Innovation* / *npj Heritage Science* / SIGGRAPH 周边与文保三维数字化工程（2023–2026）  
> **核心问题**：① 碑帖读取与修复有哪些 3D 与 AI 方法？② 对比 2025–2026 最新顶会（尤其是 **EpiAgent, CVPR 2026** 与 **Aeneas, Nature 2025**），我们这个方向还是空白吗？③ 如何设计严谨的多轮「读字 → 知识库/联网检索 → 回碑 3D 物理反证 + 差集主动重拍」闭环？

---

## 一、核心判断（直面 2025–2026 最新格局）

1. **纯 2D 碑帖修复 Agent 已经出现（不再是空白）**：最具代表性的是东南大学与南京大学团队在 **CVPR 2026** 发表的 **EpiAgent**（*An Agent-Centric System for Ancient Inscription Restoration*），已经提出了模仿金石学家的 *Observe–Conceive–Execute–Reevaluate* LLM 规划范式；同年/前一年，DeepMind 在 ***Nature* 2025** 发表的 **Aeneas** 已实现「铭文图像 + 文本」多模态历史平行文献检索与不定长缺文修复。
2. **纯 3D 几何采集与微痕可视化也已成熟**：非接触式蓝光/激光 3D 扫描 + 电子虚拟拓片、RTI/光度立体、GigaMesh（MSII 多尺度积分不变量）、**Vesuvius Challenge（2023–2025）** 的 CT 卷轴虚拟展平（*Volume Cartographer / Thaumato Anakalyptor* + 3D U-Net/ViT 墨迹检测），以及 2024–2026 的 **3D Gaussian Splatting (3DGS)** 与 **Neural Implicit Surfaces (NeuS / Neuralangelo)** 文化遗产数字化都在快速发展。
3. **已有中文 3D+检索的直接前例，差异须靠实验建立**：[Schmidt、Schütze 与 Boochs，CAA 2011](https://proceedings.caaconference.org/files/2011/09_Schmidt_et_al_CAA2011.pdf#page=7) 在真实四川石经扫描生成的 DEM/坡度图上展示自然字形模板检索（图 6：佛），描述了从壁面连续字串迭代匹配 CBETA、再比对异文；其交互地图支持人工调光。不能把“从 3D 读字、查经文、回碑核查”笼统称为空白。具体待验证的差异是：**在相同候选、相同图像预算下，模型自主选取差异笔画的后续原网格证据，宿主再据相机、三角面和可观测性计算诊断并保留弃权。** 文献未报告这个有界自主策略，不等于全领域唯一。2026 设计目标与已经验收的 Python 能力分开见 [验证合同](HYPOTHESIS_EVIDENCE.md) 和 [实物扫描对照](PHYSICAL_WEDGE_PREFLIGHT.md)。

---

## 二、2023–2026 顶会与代表性工作全景谱系（14 项核心文献）

### 赛道 A：铭文 Agent、多模态检索与古文字大模型释读（2024–2026）

| 年份 / 会议期刊 | 工作 / 系统 | 机构 / 作者 | 核心做法 | 与 Stele3D 的关键差异 |
| :--- | :--- | :--- | :--- | :--- |
| **CVPR 2026** | **EpiAgent** (*An Agent-Centric System for Ancient Inscription Restoration*) | 东南大学 & 南京大学 (Shipeng Zhu, Hui Xue 等) | 提出 LLM 中央规划器，按 *Observe–Conceive–Execute–Reevaluate* 闭环协同古籍辞典、多模态分析与图像修复工具完成碑刻修复。 | 工作在 **2D 拓片/图像层**，侧重像素级视觉修复；无 3D 源网格在线重采样、无完好石面三维冲突证伪与主动掠射角补拍。 |
| **CVPR 2026** | **MCHDoc** (*Multi-Carrier Chinese Historical Documents*) | 计算机视觉基准团队 | 多载体中国古籍/碑刻文档识别与结构一致性评估基准。 | 2D 文档载体基准，不涉及 3D 网格面片绑定与减材残损几何通道。 |
| ***Nature* 2025** | **Aeneas** (*Contextualising ancient texts with generative neural networks*) | Google DeepMind + 牛津/诺丁汉/华威/AUEB | 基于 17.6 万条拉丁铭文数据集（LED），首次融合**图像 + 文本**进行历史平行文本检索、地理归属与**不定长缺文修复**（使学者置信度提升 44%）。 | 开环生成与检索；消费静态 2D 照片，不回原始 3D 网格做半残字残笔配准或完好石面否决。 |
| **ICCV 2025** | **OracleFusion** | CVF / 甲骨文多模态团队 | 两阶段语义字形框架，利用 MLLM 的空间感知推理（SAR）解构偏旁并生成结构受限矢量字形辅助释读。 | 聚焦 2D 甲骨文矢量字形生成与偏旁推理，无三维深度与表面磨蚀分区。 |
| **EMNLP 2026 (Findings)** | **PD-OBS** (*Interpretable OBS Decipherment via Progressive Glyph Analysis*) | ACL Anthology / 古文字 NLP 团队 | 基于 LVLM 的渐进式字形分析框架，构建部首—语义桥梁并输出可解释的辞典检索推理链。 | 纯 2D 视觉—语义推理，不具备 3D 物理磨蚀区与完好光滑区的硬几何界定。 |
| ***The Innovation* 2026** | **AlphaOracle** | 古文字智能研究团队 | 模拟专家「字形—语境—文献」工作流的甲骨文智能释读系统，大幅压缩考释时间。 | 面向甲骨文拓片/照片语料，未接入 3D 主动视角重采样循环。 |
| **ACL 2024** | **OBSD** (*Oracle Bone Script Decipherment*) | 古文字扩散释读团队 | 首次用条件扩散模型生成甲骨文到现代汉字的演进视觉线索。 | 生成式视觉线索辅助，缺乏 3D 物理证伪机制。 |

### 赛道 B：2D 中文碑刻拓片与古文字图像修复（2023–2025）

| 年份 / 会议期刊 | 工作 / 系统 | 机构 / 作者 | 核心做法 | 局限与风险 |
| :--- | :--- | :--- | :--- | :--- |
| **ACM MM 2024** | **CIRI** (*Reproducing the Past: A Dataset for Benchmarking Inscription Restoration*) | 东南大学 (Shipeng Zhu, Hui Xue, Na Nie 等) | 构建中文碑刻拓片数据集（CIRI），设计「完好—退化」配对合成管线与扩散修复基线，兼顾视觉与文本一致性。 | 2D 扩散模型在重度磨蚀区易产生**看似逼真但无原石刻痕依据的幻觉笔画**。 |
| **AAAI** | **DiffACR & ARMCD** (*Towards Automated Chinese Ancient Character Restoration*) | Honglei Li 等 | 构建多朝代单字数据集 ARMCD，提出基于冷扩散（Cold Diffusion）的侵蚀先验提取修复框架 DiffACR。 | 同样停留在 2D 单字图像像素修复，无原碑三维石面深度真值校验。 |
| ***npj Heritage Science* 2025** | **Glyph-Guided OBI Restoration** | Diao 等 | 以字形结构作为语义与拓扑先验，引导清除裂纹、侵蚀与噪点。 | 依赖 2D 图像分割，难以从几何上严格分离浅刻笔画与细裂纹。 |
| **数字人文 / 2024–2025** | **SteleSR / SISTR & BIRD** | 国家图书馆拓片基准 / 金文团队 | SteleSR 利用国图拓片 SISTR 约束书法节奏防乱造字；BIRD 结合异体字感知掩码语言模型修复青铜铭文。 | 无三维原网格与主动光照视角闭环。 |

### 赛道 C：3D 几何扫描、微痕增强、虚拟展平与神经表面（2023–2026）

| 年份 / 领域 | 工作 / 系统 | 核心做法 | 与 Agent 闭环的差距 |
| :--- | :--- | :--- | :--- |
| **2023–2025 (开放科学)** | **Vesuvius Challenge** (*Volume Cartographer*, *Thaumato Anakalyptor*, 3D U-Net/ViT) | 赫库兰尼姆碳化卷轴微米级 X 射线 CT 扫描 → 自动曲面分割与虚拟展平 → 3D 神经网络体素墨迹检测。 | 解决的是**体数据层间展平与墨迹检测**，尚未耦合 LLM 文献检索回溯体素反证闭环。 |
| **2024–2026 (图形学/文保)** | **3DGS + Neural Implicit Surfaces** (*FUNES `.sog`*, *NeuS / Neuralangelo* 混合方案) | 3DGS 以极高保真度保留碑面高频微纹理并支持 WebGL 实时浏览；计量级碑刻分析则结合 NeuS/Neuralangelo 提取水密网格与法向图。 | 偏重三维重建与展示，缺少面向铭文考释的有界取证 Agent 调度器。 |
| **持续演进 (海德堡/国内外文保)** | **GigaMesh (MSII) + 非接触蓝光/激光扫描虚拟拓片 + RTI/光度立体** | 多尺度积分不变量（MSII）滤除风化噪点、局部曲面去趋势拟合生成无损电子拓片；点云法向/曲率分类器分离凿痕与剥落。 | 纯几何预处理，一旦压平为 2D 虚拟拓片即进入开环，丢失了在线交互重采样能力。 |

---

## 三、深度对标：Stele3D 闭环 Agent vs. EpiAgent (CVPR 2026) vs. Aeneas (Nature 2025)

| 对比维度 | Aeneas (*Nature* 2025) | EpiAgent (CVPR 2026) | **Stele3D 升级版闭环 Agent** |
| :--- | :--- | :--- | :--- |
| **输入真相源** | 2D 照片 + 转写文本 | 2D 拓片 / 碑刻图像 | **原始 3D 三角网格（三角面 ID + 重心坐标 + 浮点深度）** |
| **处理减材退化能力** | 仅视觉表观，难辨磨平与留白 | 依赖 2D 视觉修复与工具链 | **严格物理三区切分（留存凿痕 / 完好光滑 / 磨蚀或空洞）** |
| **面对形近字歧义** | 输出 Top-K 概率排序即结束 | 图像级重评估（无新物理观测） | **计算笔画差集 ROI `B₁⊕B₂`，调度垂直掠射角二轮 3D 主动补拍** |
| **面对碑刻异文/避讳字** | 强语料先验易偏向通行本 | 偏重通行本/辞典先验修复 | **完好光滑石面一票否决通行本 → 自动触发二轮异文检索** |
| **全磨平无字时的表现** | 仍可能生成高概率语言补全 | 扩散修复易画出生造笔画 | **检测到留存凿痕低于阈值 → 强制 `inconclusive_over_abraded` 弃权** |
| **证据账本与学术审计** | 置信度 + 平行文本列表 | 修复后图像 + 推理日志 | **`observed_text` 与 `hypothesis_proposals` 分离；宿主评分只作诊断** |

---

## 四、深入细化的多轮 Agent Loop 架构（v2.0 升级方案）

为解决一轮简单配准的局限（书体缩放漂移、形近字分差过小、碑刻异文与通行本冲突、裂纹干扰残笔），我们将 Agent Loop 细化为**四分支自适应多轮状态机**：

### 1. 多尺度仿射配准 + 方向梯度耦合能量函数（`hypothesis_verify.py` v2）
- 不再仅做整数平移 `(dx, dy)`，而是在 `scale ∈ {0.92, 1.00, 1.08}` 与 `dx, dy ∈ [-2..+2]` 上联合配准；
- 在留存可观测区 $\Omega_{\text{obs}}$ 上同时计算四项物理指标：
  1. **残笔召回（Residue Recall）**：3D 真实凿痕被候选笔画解释的比例；
  2. **可观测笔画精度（Observable Precision）**：候选字在可观测区的笔画落入真实凿痕的比例；
  3. **完好石面冲突率（Intact-Stone Conflict）**：候选笔画落在**完好未磨损光滑石面**上的比例（核心证伪惩罚项）；
  4. **3D 梯度脊线对齐度（Ridge Orientation Alignment）**：候选笔画边缘梯度方向与原碑三维浮雕法向梯度方向的一致性（防止把横穿字格的随机噪点或非同向划痕误算成笔画）。
- 计算 Top-1 与 Top-2 的**判别分差 $\Delta\text{margin} = S_{(1)} - S_{(2)}$**，决定是否进入二轮循环。

### 2. 四分支闭环决策门（Loop Branching Gate）
- **分支 A · 单峰高置信互证（$\Delta\text{margin} \ge 0.14$ 且冲突 $\le 0.24$）**：直接写入 `verified_hypotheses`，保留磨蚀区不可观测标签，保持 `observed_text` 隔离。
- **分支 B · 形近字歧义触发二轮差集主动重拍（$\Delta\text{margin} < 0.14$，如「張」vs「弘」）**：
  - 自动求取前两名候选字在可观测边界上的**笔画对称差集** $\Delta B = (B_1 \oplus B_2) \cap \Omega_{\text{obs}}$；
  - 计算 $\Delta B$ 的主笔画切向角 $\theta_{\text{stroke}}$，自动规划**垂直于主笔画方向的低仰角掠射光重采样**（`azimuth = θ + 90°, elevation = 14°`）与高密局部裁切；
  - 用二轮重拍提取出的 `0.12–0.15mm` 微弱起笔残痕重新评分，拉大分差完成决断。
- **分支 C · 通行本遭完好石面否决 → 触发二轮异文检索（`intact_conflict > 0.32`，如「盈昃」vs 碑刻异文「盈仄」）**：
  - 当一轮检索召回的通行本字（如「昃」）在原碑上半完好光滑石面上大面积冲突时，宿主拒绝该候选；
  - 将冲突反馈转化为显式负约束（`exclude: 上部无「日」刻痕，仅中下部存「仄」形残笔`），触发二轮异文/俗字检索并回碑复验通过。
- **分支 D · 裂纹解耦与重度磨平诚实弃权**：
  - 凡与 `narrow_grooves` 提取出的细裂纹重合的凹槽像素，先从 `intact_carved` 掩码中剔除，防止把裂纹误认作竖笔；
  - 若剔除裂纹后留存凿痕不足阈值（如整字磨平对照），无论文献置信度多高，强制输出 `inconclusive_over_abraded`。
