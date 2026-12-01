# 碑刻主动阅读：证据、拒答与对照（研究附录）

检索于 2026-12-01。以论文原文、作者项目或正式会议页为准；arXiv 预印本不等于已录用。这里的“迁移”是实验假设，不是已验证性能。补充较早工作是为了限定新颖性，不计入 2025–2026 新作。

## 最近邻直接工作：已经有什么，差在哪里

| 研究 | 可迁移机制、对照和限制 |
|---|---|
| [Peng et al., A workflow for deciphering a deeply weathered Chibi cliff inscription, npj Heritage Science 2026](https://www.nature.com/articles/s40494-026-02990-x_reference.pdf) | 最近邻。手持 3D → 平面残差深度 → 全局增强 → 专家选 39 字框做局部增强 → 安全证据需多表征与原始深度均相容 → AI 缩小文献搜索范围。可辨踪迹约 15→39，其中只有 23 达到保守认可条件。没有自主选 ROI、自动读字和损坏识别 或固定预算消融；仅一件摩崖，代码不公开、数据须遗址主管机构许可。提出三臂：正面灰度 / 几何拓片 / 代理主动多证据。 |
| [Hu et al., 石刻精细 3D 模型数字拓片, npj Heritage Science 2025](https://www.nature.com/articles/s40494-025-01610-4.pdf) | RMSE 约束平滑拟合参考面，碰撞测深，非线性灰度映射到顶点。是强、无需模型训练的静态对照。CPU 原型可在网格的正交 z-buffer 上做稳健平面拟合和局部表面残差；不能把平面近似声称为论文的完整实现。 |
| [Sheng et al., MCHDoc, CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Sheng_MCHDoc_A_Comprehensive_Benchmark_for_Reading_Multi-Carrier_Chinese_Historical_Documents_CVPR_2026_paper.pdf) | 15,724 图中 Inscription 子集 5,152 张，专家读字时可咨询资料。改单字/整页 OCR，独立统计不含/含外部知识的后校正。可借协议，不能把专家参考校订当作逐字可见 GT；[作者仓库](https://github.com/blackprotoss/MCHDoc)核对时只有 README/LICENSE，未查到公开下载。 |
| [EpiSAM, ICDAR 2026](https://ihdia.iiit.ac.in/episam/) | 针对浅刻字符，联合估计目标和相邻字符的 mask，作者项目连到数据、代码、权重。可在虚拟拓片上作为字符 ROI 提议对照；南亚字符和 2D mask，不直接给中文读字、三维损坏。 |
| [Aeneas, Nature 2025](https://www.nature.com/articles/s41586-025-09292-5) | Latin epigraphical parallels retrieval + missing-text prediction 专家配对实测；可移植成“真实释文/平行版本”假设通道，而不是把补字写回观测层。 |
| [When meshes lie, 2026](https://cris.unibo.it/bitstream/11585/1068554/1/DAACH.pdf) | 网格缺陷可来自扫描、重建、平滑；Poisson 封洞可能把低可信采样变成看起来完整的表面。条件允许加入来源扫描支持量、三角形尺寸与重建 metadata；不是用这些替代几何证据。 |
| [PMN-YOLO, 2026](https://www.mdpi.com/2076-3417/16/12/5762) | 轻量碑刻字符 2D 检测及[作者资料库](https://github.com/sun20000619/Database-of-stone-inscriptions)。在相同渲染上做 ROI proposal；作者自建测试集成绩不是跨碑泛化，更非损坏型别/识字。 |
| [A novel spatiotemporal database for recognition and spatial analysis of Chinese inscriptional rubbings, npj 2026](https://www.nature.com/articles/s40494-026-02914-9) | Kyoto 拓片图、文本、朝代、地点可构成候选检索和按碑／年代划分协议；2D 数据库，不是 metric mesh。 |
| [Ancient-Bench 2026](https://arxiv.org/abs/2608.27169) | 2,700 真实古物图、九载体、七种书体；为长尾和跨载体测试提供分类坐标，非多视点+损坏真值。 |
| [OBIMD, Scientific Data 2026](https://doi.org/10.1038/s41597-026-06967-0) | 像素对齐的拓片/摹本、字符标注、释文和阅读顺序。适合测试布局坐标和观测/整理双层，甲骨文字和石刻域不同。 |
| [OBI-Bench, ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/ff7bf6014f7826da531aa50f4538ee19-Abstract-Conference.html) | 识别、缀合、分类、检索、释读分任务；勿合并成单一 OCR 分数。 |
| [CalliReader/CalliBench 2025](https://arxiv.org/abs/2503.06472) | 字符级切片、排序和字视觉 token 压缩；直接可做 page-input 和 line/glyph-input 消融，但刻痕不等于墨迹。 |
| [HCSU, ECCV 2026, 作者数据页](https://github.com/209-Tongji/HCSU/blob/main/Dataset/README.md) | 明确碑/帖载体差异，给书体与时代分层；书体分类不是字识别，下游不得混用同碑的拓片与临摹进 train/test。 |
| [MCS-Bench, ACL 2025](https://aclanthology.org/2025.acl-long.515/)；[XunZi-MLLM 2025](https://doi.org/10.1093/llc/fqaf026) | 中文古典文献和古字视觉基线优先做单页／单字近似校验、替代检索而非先抄参数量；资料不表明能识别 3D 损坏。 |
| [OBIFlo-SAM, npj 2025](https://www.nature.com/articles/s40494-025-02157-0) | 甲骨字定位、分割和语义多任务，适合作“结构能否辅助字符定位”的机制对比，不能替代石碑 3D 证据。 |
| [Previti et al., From chisel to inscription, PLOS ONE 2025](https://journals.plos.org/plosone/article?id=10.1371%2Fjournal.pone.0327303) | 真实石刻制作痕迹的低成本高分辨率记录协议；作为仿真凿刻/损伤尺度合理性依据。 |
| [Combining geometric and photometric 3D reconstruction techniques for cultural heritage, 2025](https://doi.org/10.1016/j.culher.2025.02.013) | 多光照和三角测量提供不同频段细节；同网格模拟不同灯向只改变可读性，不等于独立传感数据。 |
| [SteleSR/SISTR, npj Heritage Science 2026](https://www.nature.com/articles/s40494-026-03024-2_reference.pdf) | 同域补充：石碑拓片真实劣化而非只用合成，区分粘连、裂缝和不均匀拓印；保留 column 识别协议并把超分结果标为增强假说，不作真实表面证据。 |
| [DeepHadad 扩展版, ACM JOCCH 2026](https://pure.uva.nl/ws/files/307772263/3727623.pdf)；[仿真与评估代码](https://github.com/aioaneia/deep-hadad) | 扩展了由真实 Hadad mesh 生成 displacement maps，做地形条件裂痕、侵蚀程度参数扫描和配对合成；非中文，也并非真古物带损坏前后成对观测。建议复制程序思想而不是把生成位移当作损坏 GT。 |
| [DeepHadad, Eurographics GCH 2024](https://dare.uva.nl/id/d99606bc-9f87-4041-a657-4bd6b33421ec)；[CIRI, ACM MM 2024](https://github.com/blackprotoss/CIRI)；[ARMCD, AAAI 2024](https://ojs.aaai.org/index.php/AAAI/article/view/28090) | 早期定位对照：位移图、二维拓片和真实腐蚀提取 mask 中不同的配对设计；DeepHadad 在位移图混成 erosion/deformation/cracks。CIRI 非商用且需申请，不应称可直接下载，不应把增强生成的字叫测得的 3D。 |
| [A Machine Learning Method Based on 3D Local Surface Representation for Recognizing the Inscriptions on Ancient Stele, 2021](https://www.mdpi.com/2076-3417/11/12/5758) | 已经做碑刻局部三维表面表示学习；故不能宣称首个 3D 碑刻读字。合适新颖性：主动选择 mesh 证据，逐字转写与损坏的自动三维支撑，平行文本隔离及预算控制。 |

公开资产优先级：可立即访问的真实几何 smoke test 是[British Museum Rosetta Stone](https://github.com/BritishMuseumDH/rosettaStone)，作者明确提供按面数简化模型，CC BY-NC-SA；[Digital Epigraphy Rosetta Stone](https://github.com/digitalepigraphy/RosettaStone/)还提供显式深度/法线和模型。两者只能验证渲染、坐标回投、遮挡、低浮雕，不能作为中文识别成绩。MCHDoc/CIRI/Chibi 均不应当写成可下载中国碑的 3D Mesh。

## 证据记忆、预算与拒答：具体迁移

| 研究 | 迁移和边界 |
|---|---|
| [WorldMM, CVPR 2026 Highlight](https://worldmm.github.io/) | 拆 episodic、semantic、raw visual。对应 tool decisions+状态转移 / 外部释文 / 像素实际交付；文字摘要不能替换像素，知识只能给候选，不能晋级为 seen。 |
| [VideoARM, CVPR 2026](https://arxiv.org/abs/2512.12360)（[实现](https://github.com/MILVLG/videoarm/blob/main/videoarm/core/agent.py)） | observe→think→act→memorize；全局面→行→字→笔画的粗到细层级。无需要永久保存整个对话；模型输入的工作记忆可以压缩，原始日志不可覆盖。 |
| [M3-Agent 2025](https://arxiv.org/abs/2508.09736)；[EGAgent 2026](https://arxiv.org/abs/2601.18157)；[EgoLife/EgoRAG, CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Yang_EgoLife_Towards_Egocentric_Life_Assistant_CVPR_2025_paper.pdf) | 实体锚点和跨片段累积对应持久 stable ROI UUID；让同一字的斜光、深度、rubbing 都挂同一节点；按任务选择文本／原画而非盲目召回高清图。 |
| [MAGIC-Video 2026](https://arxiv.org/abs/2605.08271) | 多模态共同节点与跨模态边；若页面少，也许带索引的 ledger 比图检索好，避免未经消融换成图库。 |
| [MRAG-Bench, ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/ee46288ab2aaf5c6e53aebebe719712c-Abstract-Conference.html) | 额外视角有时优于文字，甚至正确检索不保证模型会用；做 oracle 图 vs delivered 图 vs caption-only。 |
| [Utility-Oriented Visual Evidence Selection, ACL 2026](https://aclanthology.org/2026.acl-long.1620/) | 将与问题相关和能改变正确答案区分。不能让相似度独占预算；优先“同 ROI 新的物理信号”并做随机／几何覆盖／固定 raster 对照。 |
| [MMDocRAG, NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/file/1a93178950e92fd2e7b7448f7d68fd7d-Paper-Datasets_and_Benchmarks_Track.pdf) | 文档回答、引用选择和证据命中分别计量；类似把候选文献出处和几何证据分开。 |
| [With Tools or Because of Tools?, 2026](https://arxiv.org/abs/2606.02357)；[Tool-Use Tax, 2026](https://arxiv.org/abs/2605.00136) | 实际执行、格式/调用、结果注入消融不能互相替代；DeepEyesV2/Thyme 的 preprint 结果不是 Qwen 或石刻结果。同 trace 真实 ROI vs 同 token/shape 的邻域、空图或复读概览。 |
| [ViEBench, EMNLP Findings 2026](https://aclanthology.org/2026.findings-emnlp.596/)；[TreeBench 2025/2026](https://arxiv.org/abs/2507.07999)；[VideoZeroBench 2026](https://arxiv.org/abs/2604.01569)；[ViTED, CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Lu_VITED_Video_Temporal_Evidence_Distillation_CVPR_2025_paper.pdf) | 答对且证据准确／答对但没看对／看对但答错／两者均错，保留四象限；几何定位验证对齐像素、可见面、空间坐标；oracle 对准 glyph ROI 和最清楚视图分开，判断规划／几何／识别。 |
| [On the Faithfulness of Visual Thinking 2025/2026](https://arxiv.org/abs/2510.23482)；[Model-Causal Visual Evidence 2026](https://arxiv.org/abs/2609.13228)；[Pixels Versus Priors, EMNLP 2025](https://aclanthology.org/2025.emnlp-main.1262/) | 干预关键证据、不相关证据及文字先验，判定正确性是否真随实际观察变化；注意同一区有冗余观察时只删最后图识别不变未必是捷径。测试单次介入的局部效应，再做全轨迹信息瓶颈。 |
| [When Does an Image Determine the Answer? 2026](https://arxiv.org/abs/2609.34480) | 成组对照，允许原版/保持答案的编辑/改变答案的编辑/删证据。最强不可判定义是两个不同潜在真值在全部准许观察下完全等价（包括 agent 可见 metadata），而非设计者标了 mask。 |
| [MM-AQA 2026](https://arxiv.org/abs/2604.14799)；[A-EQA, CVPR 2026](https://arxiv.org/abs/2512.04597)；[VirtueBench, CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Yu_VirtueBench_Evaluating_Trustworthiness_under_Uncertainty_in_Long_Video_Understanding_CVPR_2026_paper.pdf) | 证据弱、不存在、还没找、相互冲突是不同状态。逐字结论允许 partial / unreadable / insufficient_mesh；枚举式弃权不是附带候选字的解释。 |
| [MultiView-Bench 2026](https://arxiv.org/abs/2607.08970)；[ViewSpatial-Bench 2025](https://arxiv.org/abs/2505.21500) | 显式视角变化和世界坐标对齐；重测 rotation/pose、斜视和 ROI 跨视角投影一致性，避免 VLM 凭屏幕相对位置匹配字符。 |
| [Reliable VQA, ECCV 2022](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/2576_ECCV_2022_paper.php)；[Selective Conformal Risk Control 2025](https://arxiv.org/abs/2512.12844) | risk–coverage，校准集独立；无真实碑验证则统计结果不是现实可承诺误判风险，单碑逐字之间非独立、靠碑采集级别抽样。 |

## 最小对照结构

1. 多级预算统一：累计输入像素（真模型另计视觉 tokens）、调用上限、时间、文本上下文及 baseline 的冷/热渲染条件。报告固定预算结果外也报告成本曲线。生成次数与观察次数分列；从已交付缓存中重取不增加信息。
2. 建议并行测渲染与策略：固定正面单视图、固定正面 Raking/深度虚拟拓片、固定行优先矩阵、动态熵或不确定性优先、oracle ROI/视图。全用同一 recognizer；视觉操纵与模型进出样本一致，oracle 仅上限。
3. 同问题同 ROI、同基础网格做四类配对：原始→换光/非目标区假纹样（不变）；原始→局部近形字换字（变）；同位置色斑与真实几何裂痕（文字相同，损坏状态可变）；原始→完全擦除并且提供真/错释文（观察字必须弃权，拟补建议可以单列）。
4. 模型层证据：先交付原始无高分辨率物料的前缀，再分叉同动作交付正确 ROI、无关 ROI、相同尺寸空白/重复旧图。不能扣除日志 retention 已读取的相同证据；记录重看后救回和回归的配对个数，不把生成轨迹的数量当因果效应。
5. 判分：CER 全文本和可读区、覆盖率、声明风险、不可判拒答率与可读误拒绝率单列；逐类型损坏期间 report per-class IoU/Recall，含 texture, intentional carving, scanning artifact 三种负样本；关键项 “答对 × 观察到 × 局部面证据吻合” 和成组全通过率。真值/布局标签、释文 ID、任何能识别源的文件名均不应泄漏；按碑/版本切分，并用碑级配对 bootstrap。
6. 每字物理证据、释文依据、损坏判断为三个不同槽位。候选的证据 ledger 至少有 mesh hash、版本、ROI anchor、pose+light+modality、实际交付 ID、visible faces、image hash。原始深度支持优先于局部增强；沿同一 mesh 法线换灯是同源观察，不可当独立传感器乘似然。所有真值和 oracle action 只由评估端读取。冻结轨迹仅证明框架、工具和评估正确；人工角色扮演可检验任务可解性与接口，不能把准确率标成 Qwen 实测。

## 主动视觉与相机控制补充

| 工作 | 对 3D-Lookup 的价值或排除理由 |
|---|---|
| [Agent3D-Zero, ECCV 2024](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/2877_ECCV_2024_paper.php)；[Think3D](https://arxiv.org/abs/2601.13029) | 图像标注、全局定位后选择相机动作。用作直接的语义选视角对照；我们不需要从图像重建已知网格。 |
| [GCA, CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Chen_Geometrically-Constrained_Agent_for_Spatial_Reasoning_CVPR_2026_paper.html)；[S-Agent](https://arxiv.org/abs/2606.20515) | 规划意图与几何约束分离。工具承担相机投影和面 ID 检查，模型不手算 3D，也不能用“比较像”覆盖测得的坐标。 |
| [pySpatial, ICLR 2026](https://pyspatial.github.io/)；[SpatialClaw](https://arxiv.org/abs/2606.13673)；[OpenVLHarness](https://arxiv.org/abs/2610.26860) | 可组合相机工具、跨轮状态、保存原图和世界锚点。我们借鉴有类型的小工具，不给予任意代码执行；已有证据按 ID 召回。 |
| [Zhu et al., SIGGRAPH 2026](https://arxiv.org/abs/2605.05095)；[CONVERGE, CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Chen_Coverage_Optimization_for_Camera_View_Selection_CVPR_2026_paper.html)；[AREA3D, CVPR 2026](https://area3d-page.github.io/) | 区分全域覆盖、目标条件覆盖和下游风险。当前只实现条件几何可见性，不把它误称贝叶斯任务风险或最优视角。 |
| [V*, CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/html/Wu_V_Guided_Visual_Search_as_a_Core_Mechanism_in_Multimodal_CVPR_2024_paper.html)；[ZoomEye, EMNLP 2025](https://arxiv.org/abs/2411.16044)；[Chain-of-Focus](https://arxiv.org/abs/2505.15436) | 固定视角下的主动放大是强对照。先证明放大同一视线无法消除前景，再在相同分辨率下比较绕视，而不是拿低清全图作稻草人。 |
| [DeepEyes](https://arxiv.org/abs/2505.14362)；[DeepEyesV2](https://arxiv.org/abs/2511.05271)；[Pixel Reasoner](https://arxiv.org/abs/2505.15966)；[AwaRes](https://arxiv.org/abs/2603.16932) | 学习工具使用与不同分辨率下的必要性。接上实际 Qwen 后，把必要工具和无须工具的样本分别计量；这轮没有训练代理。 |
| [CodeV, CVPR 2026 补充](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Hou_CodeV_Code_with_CVPR_2026_supplemental.pdf#page=4)；[The Illusion of Visual Tool-Use](https://arxiv.org/abs/2608.06270)；[VisualNeedle](https://arxiv.org/abs/2605.26380) | 置空、错 ROI 和固定前缀干预。我们的同遮挡片刻/擦对验证信息是否存在，尚未测实际模型看到错图会不会相应改变回答。 |
| [ViRA/CrossRPO](https://arxiv.org/abs/2611.21605)；[Learning to Think with Images Faithfully](https://arxiv.org/abs/2611.26199)；[LookZoom](https://arxiv.org/abs/2610.32664) | 整组反事实同时成功、选择确实有帮助的 zoom 监督、在视觉预算下用低清提议高价值 ROI。适合在真实模型跑基础四臂后判断是否需要学习，不能把论文的增益搬到石碑。 |
| [TVRBench](https://arxiv.org/abs/2606.01247)；[3DThinker, CVPR 2026](https://arxiv.org/abs/2510.18632) | 前者强调互动策略检查，后者依赖模型内部几何特征。我们当前零训练工具管道，不把高成本 3D token 蒸馏当默认前置。 |
