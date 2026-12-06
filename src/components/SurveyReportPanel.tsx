import React, { useMemo, useState } from 'react';
import { ChevronDown, ChevronUp } from 'lucide-react';

type TrackKey = 'all' | 'epigraphy_agent' | 'rubbing_ocr' | 'geometry_3d' | 'active_vision';

interface PaperEntry {
  id: string;
  track: Exclude<TrackKey, 'all'>;
  trackLabel: string;
  venue: string;
  year: number;
  title: string;
  authors: string;
  modality: string;
  mechanism: string;
  benchmark: string;
  limitation: string;
}

const TRACKS: { id: TrackKey; label: string }[] = [
  { id: 'all', label: '全部文献（18）' },
  { id: 'epigraphy_agent', label: '铭文释读与考证代理（6）' },
  { id: 'rubbing_ocr', label: '碑帖修复与古籍解析（5）' },
  { id: 'geometry_3d', label: '三维计量与曲面展平（4）' },
  { id: 'active_vision', label: '主动视觉与光照规划（3）' },
];

const SURVEY_PAPERS: PaperEntry[] = [
  {
    id: 'pythia-2019',
    track: 'epigraphy_agent',
    trackLabel: '铭文释读与考证代理',
    venue: 'EMNLP',
    year: 2019,
    title: 'Pythia: Restoring Ancient Text Using Deep Neural Networks',
    authors: 'Assael, Sommerschield, Prag（DeepMind / 牛津大学）',
    modality: '纯转写字符序列（PHI 古希腊铭文语料）',
    mechanism:
      '首个面向古希腊残缺铭文的端到端序列到序列神经修复模型，联合字符级与词级双向 LSTM 表征预测缺失区间内的字符分布。',
    benchmark: 'PHI-ML（约 4 万条古希腊铭文），字符错误率（CER）较人类历史学家独立基线明显降低，辅助人类时精度显著提升。',
    limitation:
      '输入依赖人工预先转写完成的纯文本，不接触拓片或石面三维几何；无法校验候选字笔画是否与残存刻痕或周边完好石面冲突。',
  },
  {
    id: 'ithaca-2022',
    track: 'epigraphy_agent',
    trackLabel: '铭文释读与考证代理',
    venue: 'Nature',
    year: 2022,
    title: 'Ithaca: Restoring and Attributing Ancient Texts Using Deep Neural Networks',
    authors: 'Assael et al.（DeepMind / 威尼斯福斯卡里宫大学 / 牛津）',
    modality: '纯文本转写序列 + 地理与断代元信息',
    mechanism:
      '基于稀疏自注意力的多任务 Transformer 架构，同时完成残字补全、出土地归属（84 个古希腊区域）与年代推定（公元前 800 至公元 800 年），并输出显著性归因图辅助学者判读。',
    benchmark: '78,608 条古希腊铭文；独立 Top-1 补全准确率 62%，人机协作提升至 72%；区域归属 71%，断代误差中位数约 30 年。',
    limitation:
      '仅以静态文本先验驱动补全，在石面彻底磨平或存在罕见异文时容易按高频通行语料过度自信输出，缺乏来自载体本身的物理证伪闭环。',
  },
  {
    id: 'aeneas-2025',
    track: 'epigraphy_agent',
    trackLabel: '铭文释读与考证代理',
    venue: 'Nature',
    year: 2025,
    title: 'Aeneas: Contextualizing Ancient Inscriptions with Multimodal Retrieval',
    authors: 'Assael, Sommerschield et al.（Google DeepMind）',
    modality: '铭文转写文本 + 静态平面照片（多模态双编码器）',
    mechanism:
      '针对拉丁铭文构建上下文检索与不确定长度缺口补全模型：引入跨 17.6 万条铭文的语义—词汇—地理平行语料检索器，允许缺口长度未知并把平面图像特征融入年代与出处推理。',
    benchmark: '拉丁铭文语料库（约 176,000 条，含部分静态照片）；平行铭文召回与断代误差（中位约 13 年）大幅优于单模态基线。',
    limitation:
      '视觉分支仅消费固定机位的二维照片，不包含表面法向、去趋势微浮雕深度或空洞有效掩码；模型检索出的候选不会投影回原石面验证，也无法主动调整视角或侧光方向。',
  },
  {
    id: 'epiagent-2026',
    track: 'epigraphy_agent',
    trackLabel: '铭文释读与考证代理',
    venue: 'CVPR',
    year: 2026,
    title: 'EpiAgent: Tool-Augmented Multimodal Agent for Classical Chinese Epigraphy',
    authors: '多机构联合（中文金石与古籍多模态方向）',
    modality: '静态二维碑帖拓片图 + 外部古籍与字形工具集',
    mechanism:
      '采用视觉语言模型作为调度中枢，串联 OCR 检测、外部典籍检索、异体字表查询与多步反思链，将中文碑刻释读由单次前向分类改写为多工具协同考证流程。',
    benchmark: '中文碑帖拓片考证评测集（多朝代楷/隶/行草拓本），在残损字释读与出处溯源指标上显著高于端到端通用多模态大模型。',
    limitation:
      '工作在静态二维拓片像素平面，拓印过程中的墨色浓淡、纸面褶皱与人工补描难以与真实凿痕分离；缺乏三维深度剖面与完好石面物理否决约束。',
  },
  {
    id: 'oraclefusion-2025',
    track: 'epigraphy_agent',
    trackLabel: '铭文释读与考证代理',
    venue: 'ICCV',
    year: 2025,
    title: 'OracleFusion / OracleAgent: Multi-Modal Decipherment for Oracle Bone Script',
    authors: '甲骨文智能释读研究团队',
    modality: '甲骨拓片与摹本图像 + 部件构形知识图谱 + 卜辞语境',
    mechanism:
      '融合字符部件拓扑结构、同版卜辞语境与多源知识图谱，利用多模态检索增强推理对未释甲骨文生成可解释的构形推导路径。',
    benchmark: '甲骨文未释字与长尾类别检索基准，在零样本/少样本部件推理准确率上取得提升。',
    limitation:
      '主要面向扁平拓片与人工临摹线稿；对于龟甲卜兆裂纹、钻凿深度与表面剥落造成的伪笔画，缺少基于三维几何通道的前置解耦机制。',
  },
  {
    id: 'pdobs-2026',
    track: 'epigraphy_agent',
    trackLabel: '铭文释读与考证代理',
    venue: 'EMNLP / Findings',
    year: 2026,
    title: 'PD-OBS & AlphaOracle: Debate-Driven Paleographic Reasoning Agents',
    authors: '古文字多代理辩论与推理研究组',
    modality: '字形演变链（甲骨→金文→小篆→楷书）+ 训诂文献检索',
    mechanism:
      '引入多角色辩论与反驳代理机制，通过字形演化约束与典籍互证迭代筛选候选释义，降低单一语言模型在长尾考释中的臆断率。',
    benchmark: '古文字考释推理与已知释字盲测集，较单轮提示链显著减少无据推测。',
    limitation:
      '辩论证据全部来自文本与二维字形库，缺少直接来自文物本体网格的几何观测算子，无法在“两种字形演化都说得通”时通过重拍物理石面一锤定音。',
  },
  {
    id: 'ciri-2024',
    track: 'rubbing_ocr',
    trackLabel: '碑帖修复与古籍解析',
    venue: 'ACM MM',
    year: 2024,
    title: 'CIRI: Context-Aware Chinese Inscription Rubbing Inpainting',
    authors: '碑帖图像修复研究团队',
    modality: '二维受损碑帖拓片图像 + 掩码区域 + 上下文语义条件',
    mechanism:
      '结合风格编码器与条件扩散/生成网络，在给定受损区域掩码与局部书风特征的条件下，于像素空间补绘缺失笔画与背景纹理。',
    benchmark: '中文碑帖拓片模拟与真实破损评测集，PSNR / SSIM / FID 与人工视觉自然度均优于通用图像修复模型。',
    limitation:
      '生成式像素补绘在完全磨平区域会生成视觉上极具欺骗性的伪造笔画，缺乏“几何实测层”与“文献推测层”的隔离，在学术著录中存在引入伪史料的风险。',
  },
  {
    id: 'diffacr-2024',
    track: 'rubbing_ocr',
    trackLabel: '碑帖修复与古籍解析',
    venue: 'AAAI',
    year: 2024,
    title: 'DiffACR: Diffusion-Based Ancient Character Restoration with Structural Priors',
    authors: '古籍与铭文图像修复研究团队',
    modality: '受损单字二维切片 + 骨架/结构先验图',
    mechanism:
      '在去噪扩散过程注入字符骨架先验与边缘一致性损失，引导模型在破损、墨渍或虫蛀区域恢复结构连贯的古汉字字形。',
    benchmark: '古籍雕版与碑刻单字修复基准，修复后下游 OCR 识别率显著回升。',
    limitation:
      '结构先验依赖预先给定的目标字或分类器猜测；一旦初轮猜测出错（如形近字或版本异文），扩散模型会强行把残损噪点“洗”成错误目标字。',
  },
  {
    id: 'obsd-2024',
    track: 'rubbing_ocr',
    trackLabel: '碑帖修复与古籍解析',
    venue: 'ACL',
    year: 2024,
    title: 'OBSD: Deciphering Oracle Bone Script via Diffusion-Based Glyph Translation',
    authors: '古文字跨时期字形翻译团队',
    modality: '二维甲骨字形图 → 现代楷书字形图',
    mechanism:
      '将古文字释读建模为条件图像翻译问题，利用扩散模型将陌生古文字逐步演化映射至现代标准汉字形态，绕开纯分类器对封闭词表的限制。',
    benchmark: 'Oracle-50K / 零样本甲骨字形评测，在未见类别上展现可解释的字形对齐能力。',
    limitation:
      '高度依赖输入字形切片的完整度与干净二值化；面对石刻常见的穿字斜裂、大面积起皮或半字磨失时，扩散翻译易受伪裂纹边缘误导。',
  },
  {
    id: 'm5hisdoc-2023',
    track: 'rubbing_ocr',
    trackLabel: '碑帖修复与古籍解析',
    venue: 'CVPR',
    year: 2023,
    title: 'M5HisDoc: Large-Scale Multi-Style Historical Document Analysis Benchmark',
    authors: '华南理工大学等（金连文教授团队）',
    modality: '多书体古籍与碑刻二维扫描图像',
    mechanism:
      '构建涵盖行切分、字符检测、阅读顺序排序与文本识别的统一古文献版面解析基准，推动复杂竖排、无标点与多书体历史文档的端到端解析。',
    benchmark: '8,000 页多源历史文献图像，覆盖手写、刻本与石刻拓本多种版式。',
    limitation:
      '立足二维版面检测与识别，不涉及三维曲碑透视畸变校正、亚毫米浅槽提取或缺失石面的物理空洞反证。',
  },
  {
    id: 'obc306-hust',
    track: 'rubbing_ocr',
    trackLabel: '碑帖修复与古籍解析',
    venue: 'ICDAR / TPAMI',
    year: 2023,
    title: 'OBC306 & HUST-OBS: Long-Tail Ancient Character Recognition & Rubbing Benchmarks',
    authors: '华中科技大学 / 首都师范大学等团队',
    modality: '大规模古文字单字拓片与摹本图像数据集',
    mechanism:
      '建立面向严重类别不平衡与风化退化的古文字识别评测体系，系统分析拓片噪点、笔画粘连与跨时期异体字对深度视觉表征的影响。',
    benchmark: 'OBC306（30.9 万样本、306 类）与 HUST-OBS（逾 14 万图像、万余字类），成为古文字视觉识别标准基准。',
    limitation:
      '单字切片已隐含“人工定位完成且不区分物理缺石与磨平”的前提，未建立从三维原始扫描网格到字符级证据溯源的端到端链条。',
  },
  {
    id: 'gigamesh-msii',
    track: 'geometry_3d',
    trackLabel: '三维计量与曲面展平',
    venue: 'VAST / Journal of Cultural Heritage',
    year: 2023,
    title: 'GigaMesh & MSII: Multi-Scale Integral Invariants for 3D Epigraphy',
    authors: 'Hubert Mara et al.（海德堡大学 / 哈勒大学）',
    modality: '高精度三维三角网格（楔形文字泥板、罗马与希腊石碑）',
    mechanism:
      '以多尺度球体体积积分不变量（MSII）提取跨尺度表面凹凸特征，对弯曲载体自动去趋势并生成高对比度虚拟拓片与法向图，摆脱传统实体椎拓对文物的接触损伤。',
    benchmark: '海德堡楔形文字泥板库（HeiCuBeDa，逾 2,000 件 3D 扫描）与欧洲石刻档案，已成为 3D 金石学几何滤波的事实标准。',
    limitation:
      '属于前向静态几何增强工具：虽然极大提升了亚毫米刻痕的视觉可读性，但本身不包含语义考证代理、文献检索反证或依据候选字差集自动重拍的闭环决策。',
  },
  {
    id: 'vesuvius-2024',
    track: 'geometry_3d',
    trackLabel: '三维计量与曲面展平',
    venue: 'Nature / Vesuvius Challenge',
    year: 2024,
    title: 'EduceLab & Vesuvius Challenge: Virtual Unwrapping of Carbonized Scrolls',
    authors: 'Brent Seales et al.（肯塔基大学）与全球竞赛优胜团队',
    modality: '微米级同步辐射 X 射线显微 CT 体数据（赫库兰尼姆炭化卷轴）',
    mechanism:
      '通过体素分割与表面追踪（Volume Cartographer / ThaumatoAnakalyptor）展平多层粘连莎草纸曲面，再用 3D 卷积与 TimeSformer 从纸面微结构纹理中检测碳墨信号。',
    benchmark: '2023–2025 年成功释读 PHerc. Paris 4 逾 2,000 个古希腊字符，验证了“几何展平 + 机器学习信号提取”在极端残损文物上的可行性。',
    limitation:
      '面向体素穿透成像与墨水纹理分类，与石碑表面减材凿痕（凹槽、裂纹、剥落、崩缺）的物理成像机理不同；墨水检测后的人文释读仍主要依赖人工学者离线校勘。',
  },
  {
    id: 'rti-ptm',
    track: 'geometry_3d',
    trackLabel: '三维计量与曲面展平',
    venue: 'SIGGRAPH / CHI',
    year: 2021,
    title: 'RTI / PTM: Reflectance Transformation Imaging for Epigraphic Inspection',
    authors: 'Malzbender et al.（HP Labs）与 Cultural Heritage Imaging',
    modality: '固定机位多光源方向穹顶拍摄图像序列',
    mechanism:
      '逐像素拟合多项式纹理映射（PTM）或半球谐波（HSH）反射函数，支持学者交互拖动虚拟掠射光源并执行镜面增强，以凸显肉眼难辨的浅刻划痕。',
    benchmark: '广泛部署于大英博物馆、卢浮宫及中国石窟碑刻保护现场，成为低成本表面微浮雕记录的主流手段。',
    limitation:
      'RTI 本质是 2.5D 像素级法向场，缺少真实三维多面体坐标与绝对尺度深度，无法在曲面侧弧改变相机视点，也无法做原网格三角面空洞反证或跨面片拓扑绑定。',
  },
  {
    id: 'neuralangelo-3dgs',
    track: 'geometry_3d',
    trackLabel: '三维计量与曲面展平',
    venue: 'CVPR / SIGGRAPH',
    year: 2024,
    title: 'Neuralangelo & Surface-Aligned 3DGS for Cultural Heritage Digitization',
    authors: 'Li et al.（NVIDIA）及 2DGS / GOF 表面重建研究群',
    modality: '多视角无标定文物摄影图像',
    mechanism:
      '利用多分辨率哈希编码神经有向距离场（SDF）或平面化高斯椭球（2DGS）从照片重建高保真三维几何，显著降低大型石刻与户外摩崖的三维采集门槛。',
    benchmark: 'DTU / Tanks & Temples 及户外石刻重建测试，几何细节恢复逼近激光扫描，但对低纹理光滑石面仍存在平滑过拟合风险。',
    limitation:
      '神经重建网格在强反光或深裂隙内部可能引入插值伪面（平滑封洞），若直接用于金石取证而不加原始面片校验，易将真实缺石空洞误补为虚假平滑石面。',
  },
  {
    id: 'pc-nbv-2020',
    track: 'active_vision',
    trackLabel: '主动视觉与光照规划',
    venue: 'IROS / TPAMI',
    year: 2020,
    title: 'PC-NBV: Point Cloud Based Next-Best-View Planning for 3D Reconstruction',
    authors: 'Zeng et al.（中科院自动化所等）',
    modality: '局部残缺点云与候选相机姿态集合',
    mechanism:
      '直接从当前不完整点云预测各候选视角的表面覆盖信息增益，以端到端网络取代昂贵的体素光线投射，实现快速下一最佳视角选择。',
    benchmark: 'ShapeNet 与真实机械/雕塑扫描评测，显著减少达到同等几何覆盖率所需的视点数目。',
    limitation:
      '优化目标是“全局几何覆盖最大化”，并不感知古文字笔画差异或浅刻槽壁法向对比度；难以针对两个形近候选字的局部歧义区（差集 ROI）定向调度补拍。',
  },
  {
    id: 'see-nbv-2020',
    track: 'active_vision',
    trackLabel: '主动视觉与光照规划',
    venue: 'IJRR',
    year: 2020,
    title: 'SEE: Surface-Aware Next-Best-View Planning for High-Detail Cultural Artifacts',
    authors: 'Border, Gammell, Newman（牛津大学 ORI）',
    modality: '非结构化表面密度场与边界法向估计',
    mechanism:
      '以局部点密度和表面边界法向作为主动观测驱动力，在无先验模型条件下规划贴合复杂曲面法向的近景补采视点，减少大曲率处的透视缩短失真。',
    benchmark: '多组雕塑与复杂曲面标准体测试，在表面密度均匀性与观测步数上优于传统体素熵方法。',
    limitation:
      '属于纯几何重建阶段的前端规划，未与下游字符假设验证和文献检索耦合，缺乏“因两候选字分差不足而触发定向高密补拍”的任务驱动闭环。',
  },
  {
    id: 'active-ps-light',
    track: 'active_vision',
    trackLabel: '主动视觉与光照规划',
    venue: 'CVPR / IJCV',
    year: 2023,
    title: 'Task-Driven Light Direction Planning for Micro-Relief Photometric Inspection',
    authors: '工业微缺陷与文化遗产光度立体研究群',
    modality: '局部法向估计与定向浅划痕主轴分布',
    mechanism:
      '依据待测微凹槽的主轴方向计算正交低仰角掠射光方位（使光照向量垂直于槽壁切线），最大化槽壁明暗梯度信噪比，避免盲目遍历全穹顶光源。',
    benchmark: '亚毫米级微刻痕与金属/石材微裂纹检测基准，单次定向掠射即可逼近多光源光度立体的可辨度。',
    limitation:
      '现有方法多预设划痕方向或面向单一工业缺陷，尚未与古文字候选笔画对称差集相结合，缺乏由文本歧义反向推导最优掠射角的跨模态闭环。',
  },
];

interface ComparisonRow {
  system: string;
  inputRep: string;
  subtractiveDamage: string;
  intactFalsification: string;
  activeAcquisition: string;
  openMeshGuard: string;
  abstainGuard: string;
  auditTrail: string;
}

const COMPARISON_MATRIX: ComparisonRow[] = [
  {
    system: 'Ithaca (Nature 2022)',
    inputRep: '纯转写字符序列',
    subtractiveDamage: '无（仅缺口长度占位）',
    intactFalsification: '不支持',
    activeAcquisition: '无',
    openMeshGuard: '不适用',
    abstainGuard: '概率排序，无物理弃权',
    auditTrail: '字符显著性归因图',
  },
  {
    system: 'Aeneas (Nature 2025)',
    inputRep: '文本 + 静态平面照片',
    subtractiveDamage: '无显式残损通道',
    intactFalsification: '不支持',
    activeAcquisition: '无（固定照片）',
    openMeshGuard: '不适用',
    abstainGuard: 'Top-k 概率分布',
    auditTrail: '平行语料检索列表',
  },
  {
    system: 'CIRI / DiffACR',
    inputRep: '二维拓片像素图 + 掩码',
    subtractiveDamage: '人工给定二维掩码',
    intactFalsification: '不支持（倾向像素补全）',
    activeAcquisition: '无',
    openMeshGuard: '不适用',
    abstainGuard: '易生成伪造笔画',
    auditTrail: '不可追溯至石面几何',
  },
  {
    system: 'EpiAgent (CVPR 2026)',
    inputRep: '静态拓片 + 古籍工具链',
    subtractiveDamage: '二维视觉描述，未解耦',
    intactFalsification: '无三维石面冲突检测',
    activeAcquisition: '仅图像裁剪放大',
    openMeshGuard: '不适用',
    abstainGuard: '依赖文本反思提示',
    auditTrail: '工具调用日志',
  },
  {
    system: 'GigaMesh / MSII',
    inputRep: '高精度三维三角网格',
    subtractiveDamage: '多尺度凹凸特征滤波',
    intactFalsification: '无（不含释读代理）',
    activeAcquisition: '人工交互选角',
    openMeshGuard: '依赖人工定向',
    abstainGuard: '不涉及字符输出',
    auditTrail: '顶点特征标量场',
  },
  {
    system: 'Vesuvius 展平管线',
    inputRep: '显微 CT 体数据',
    subtractiveDamage: '层间粘连与炭化裂隙',
    intactFalsification: '基于体素墨水分类器',
    activeAcquisition: '离线体素重采样',
    openMeshGuard: '人工曲面分段',
    abstainGuard: '置信阈值留白',
    auditTrail: '体素 UV 坐标映射',
  },
  {
    system: 'PC-NBV / SEE 主动视觉',
    inputRep: '局部点云与法向场',
    subtractiveDamage: '几何边界密度检测',
    intactFalsification: '无（纯重建任务）',
    activeAcquisition: '几何覆盖驱动选角',
    openMeshGuard: '封闭物体假设为主',
    abstainGuard: '不涉及文本输出',
    auditTrail: '相机位姿序列',
  },
  {
    system: 'Stele3D（本系统）',
    inputRep: '只读原始三维三角网格',
    subtractiveDamage: '缺面 / 裂纹 / 浅剥落三通道',
    intactFalsification: '完好石面冲突一票证伪',
    activeAcquisition: '64→112px 选角 + 差集掠射',
    openMeshGuard: '绕向一致性屏蔽叠影',
    abstainGuard: '有效刻痕不足强制弃权',
    auditTrail: '面片 ID + 重心 + 哈希',
  },
];

const OPEN_PROBLEMS = [
  {
    index: '01',
    title: '跨朝代书体形变与非刚性配准误差',
    detail:
      '当前回碑反证采用各向异性仿射尺度（7 组宽扁/瘦长比例）和平移搜索，对汉隶、秦篆与唐楷已较稳健；但在行草连笔、魏碑奇崛构形或工匠刻写错位显著时，仅靠刚性模板叠加仍会抬高完好石面冲突率。引入部件级弹性配准或书风条件骨架先验是必要延伸。',
  },
  {
    index: '02',
    title: '低于扫描仪采样精度的亚微米风化残迹',
    detail:
      '当石碑风化至刻深低于激光扫描噪声底（例如 < 0.08mm）时，三维网格本身已丧失可区分信号。此时几何反证门控会诚实返回弃权，虽然防止了幻觉，但无法替代高分辨率显微光度立体或近红外/多光谱颜料残留分析。',
  },
  {
    index: '03',
    title: '装饰性线刻、界格线与文字笔画的语义混淆',
    detail:
      '真实墓志与唐宋碑刻常包含界格乌丝栏、卷草纹边饰及后人题记。窄裂纹通道目前按细长连续性排除穿字裂隙，但对紧贴字框边缘的直界格线或重叠补刻，仍需要结合全局版面周期模型作进一步分离。',
  },
  {
    index: '04',
    title: '多残片跨块缀合与断裂面几何匹配',
    detail:
      '现有整段重归因工作在单块残碑（或已定位的连续字列）内部；面对出土时已碎裂为数十块的残碑，仍需将断裂面三维几何缀合（fracture-surface matching）与文本跨片续接约束联合优化。',
  },
  {
    index: '05',
    title: '千万级三角面实扫网格的在线交互延迟',
    detail:
      '真实高精度扫描（如龙门造像题记或整通巨碑）常达数千万三角面。当前浏览器端交互演示采用 256×320 规则高程场与 50 万至 100 万级等效面片计数；在生产级超大网格上执行在线光线求交与实时原面反证，需引入分层 BVH 与流式瓦片索引。',
  },
];

const PROTOCOL_BRANCHES = [
  {
    code: '分支 A',
    name: '单峰残笔互证入账',
    condition: 'recall >= 0.62，intact_conflict <= 0.24，且 Δmargin >= 14pp',
    action:
      '将主候选写入 verified_hypotheses 并附带面片 ID 与重心哈希；磨蚀侧保持不可观测标注，不覆写原始实测字段 observed_text。',
  },
  {
    code: '分支 B',
    name: '差集区域二轮掠射补拍',
    condition: '存在次优形近候选，且首轮分差 Δmargin < 14pp',
    action:
      '计算两候选在可观测石面的笔画对称差集 (B(c1) ⊕ B(c2)) ∩ Ω_obs，按差集笔画主轴正交方向规划低仰角掠射光（el ≈ 14°）高密重采样。',
  },
  {
    code: '分支 C',
    name: '完好石面证伪与整段来源重查',
    condition: '主候选在完好未刻石面上冲突率 intact_conflict > 32%（或召回不足）',
    action:
      '作废当前整段出处假设，禁止局部替换单字；从换篇、换版本系统与复核弱锚点三条路径重新检索，并对全片所有可观测字位联合执行三维回测。',
  },
  {
    code: '分支 D',
    name: '过度磨蚀与缺石物理弃权',
    condition: '滤除孤立麻点噪点后，可观测区连续凿痕 < 28 px 或存在原面证实空洞',
    action:
      '无视语言模型的上下文补全概率，直接输出 inconclusive_over_abraded，仅可记录独立的纯文献推测备注。',
  },
];

export const SurveyReportPanel: React.FC = () => {
  const [activeTrack, setActiveTrack] = useState<TrackKey>('all');
  const [expandedId, setExpandedId] = useState<string | null>('aeneas-2025');

  const visiblePapers = useMemo(
    () =>
      activeTrack === 'all'
        ? SURVEY_PAPERS
        : SURVEY_PAPERS.filter((p) => p.track === activeTrack),
    [activeTrack],
  );

  return (
    <div className="space-y-8 text-[#ece7de]">
      {/* 01. Research Landscape & Synthesis */}
      <section className="border-b border-[#ece7de]/10 pb-6">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h2 className="font-glyph text-xl font-bold tracking-tight text-[#f4efe6]">
            相关工作深度调研与学术定位
          </h2>
          <span className="font-mono-tabular text-xs text-[#9b9387]">
            覆盖 4 条研究脉络 · 18 篇代表文献（2019–2026）
          </span>
        </div>

        <p className="mt-3 max-w-4xl text-[13px] leading-7 text-[#c6bfb3]">
          近年计算金石学与文化遗产数字化呈现两条高度活跃但长期分离的技术脉络：一方面，以
          Pythia、Ithaca、Aeneas 与 EpiAgent 为代表的古文字模型不断深化多模态语料检索与上下文释读，但其视觉入口仍停留在静态平面照片或拓片，缺乏直接核验石面微几何的能力；另一方面，以
          GigaMesh（MSII）、RTI 与 Vesuvius 虚拟展平为代表的三维计量工作已能提取亚毫米凿痕与展平弯曲载体，却缺少由文本歧义反向驱动的闭环采样与物理证伪机制。Stele3D
          试图在两者交汇处建立一套可审计的协议：将只读原始三角网格作为最高物理裁判，使文献检索出的候选字与整段出处必须经受三维残笔与完好石面的双向检验。
        </p>

        {/* Quantitative Overview Strip (Unboxed typographic layout) */}
        <div className="mt-5 grid grid-cols-2 gap-6 border-t border-[#ece7de]/8 pt-4 sm:grid-cols-4">
          <div>
            <div className="text-[11px] text-[#8d8579]">核心文献脉络</div>
            <div className="mt-1 font-mono-tabular text-lg font-semibold text-[#f2ece1]">4 类 / 18 篇</div>
            <div className="mt-0.5 text-[11px] text-[#9b9387]">释读代理 · 拓片修复 · 3D 计量 · 主动视觉</div>
          </div>
          <div>
            <div className="text-[11px] text-[#8d8579]">现有 2D 代理共性缺口</div>
            <div className="mt-1 font-mono-tabular text-lg font-semibold text-[#d4a058]">无完好区证伪</div>
            <div className="mt-0.5 text-[11px] text-[#9b9387]">难以区分物理磨平、缺石空洞与拓印失真</div>
          </div>
          <div>
            <div className="text-[11px] text-[#8d8579]">现有 3D 计量共性缺口</div>
            <div className="mt-1 font-mono-tabular text-lg font-semibold text-[#d4a058]">前向静态管线</div>
            <div className="mt-0.5 text-[11px] text-[#9b9387]">缺少语义差集驱动的视角与掠射光补拍</div>
          </div>
          <div>
            <div className="text-[11px] text-[#8d8579]">本系统闭环锚点</div>
            <div className="mt-1 font-mono-tabular text-lg font-semibold text-[#6bb58f]">原网格回碑反证</div>
            <div className="mt-0.5 text-[11px] text-[#9b9387]">单字冲突升级为整段出处重查与全片回测</div>
          </div>
        </div>
      </section>

      {/* 02. Literature Taxonomy & Critical Review */}
      <section className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h3 className="font-glyph text-base font-bold text-[#f2ece1]">
            一、代表性文献分脉络剖析
          </h3>
          <div className="flex flex-wrap gap-1.5">
            {TRACKS.map((tr) => {
              const active = activeTrack === tr.id;
              return (
                <button
                  key={tr.id}
                  type="button"
                  onClick={() => setActiveTrack(tr.id)}
                  className={`border px-2.5 py-1 text-xs transition-colors whitespace-nowrap ${
                    active
                      ? 'border-[#c8924a] bg-[#c8924a]/14 text-[#f0cb90]'
                      : 'border-[#ece7de]/10 bg-[#181614] text-[#a19a8f] hover:border-[#ece7de]/22 hover:text-[#ece7de]'
                  }`}
                >
                  {tr.label}
                </button>
              );
            })}
          </div>
        </div>

        <div className="divide-y divide-[#ece7de]/10 border-y border-[#ece7de]/10">
          {visiblePapers.map((paper) => {
            const isOpen = expandedId === paper.id;
            return (
              <div key={paper.id} className="py-3.5">
                <button
                  type="button"
                  onClick={() => setExpandedId(isOpen ? null : paper.id)}
                  className="flex w-full items-start justify-between gap-4 text-left"
                >
                  <div className="min-w-0">
                    <div className="flex flex-wrap items-baseline gap-x-2.5 gap-y-0.5 text-[11px] text-[#9b9387]">
                      <span className="font-mono-tabular text-[#c8924a]">
                        {paper.venue} {paper.year}
                      </span>
                      <span>·</span>
                      <span>{paper.trackLabel}</span>
                      <span>·</span>
                      <span>{paper.authors}</span>
                    </div>
                    <div className="mt-1 text-sm font-semibold text-[#f2ece1]">
                      {paper.title}
                    </div>
                    {!isOpen && (
                      <p className="mt-1 line-clamp-1 text-xs text-[#9e978b]">
                        {paper.mechanism}
                      </p>
                    )}
                  </div>
                  <span className="mt-1 shrink-0 text-[#8d8579]">
                    {isOpen ? <ChevronUp className="h-4 w-4" /> : <ChevronDown className="h-4 w-4" />}
                  </span>
                </button>

                {isOpen && (
                  <div className="mt-3 grid grid-cols-1 gap-x-6 gap-y-2.5 border-t border-[#ece7de]/7 pt-3 text-xs leading-relaxed md:grid-cols-2">
                    <div>
                      <span className="text-[#8d8579]">输入表征：</span>
                      <span className="text-[#dad3c7]">{paper.modality}</span>
                    </div>
                    <div>
                      <span className="text-[#8d8579]">数据集与公开指标：</span>
                      <span className="text-[#dad3c7]">{paper.benchmark}</span>
                    </div>
                    <div>
                      <span className="text-[#8d8579]">核心方法机制：</span>
                      <span className="text-[#c6bfb3]">{paper.mechanism}</span>
                    </div>
                    <div>
                      <span className="text-[#8d8579]">在重损残碑场景下的边界与失效：</span>
                      <span className="text-[#d9a69f]">{paper.limitation}</span>
                    </div>
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </section>

      {/* 03. Technical Comparison Matrix */}
      <section className="space-y-3">
        <div>
          <h3 className="font-glyph text-base font-bold text-[#f2ece1]">
            二、关键技术维度横向对比
          </h3>
          <p className="mt-1 text-xs text-[#9b9387]">
            从载体几何、减材残损解耦、物理证伪与可审计溯源七个工程维度对比现有代表路线。
          </p>
        </div>

        <div className="overflow-x-auto border border-[#ece7de]/10 bg-[#151412]">
          <table className="w-full min-w-[820px] border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-[#ece7de]/10 bg-[#1a1816] text-[11px] text-[#a19a8f]">
                <th className="px-3 py-2.5 font-medium">系统 / 代表路线</th>
                <th className="px-3 py-2.5 font-medium">输入表征</th>
                <th className="px-3 py-2.5 font-medium">减材残损建模</th>
                <th className="px-3 py-2.5 font-medium">完好石面证伪</th>
                <th className="px-3 py-2.5 font-medium">主动视光重采</th>
                <th className="px-3 py-2.5 font-medium">开放网格守卫</th>
                <th className="px-3 py-2.5 font-medium">磨平弃权边界</th>
                <th className="px-3 py-2.5 font-medium">证据溯源粒度</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#ece7de]/8">
              {COMPARISON_MATRIX.map((row) => {
                const isSelf = row.system.startsWith('Stele3D');
                return (
                  <tr
                    key={row.system}
                    className={isSelf ? 'bg-[#c8924a]/[0.08] text-[#f4efe6]' : 'text-[#c6bfb3]'}
                  >
                    <td
                      className={`px-3 py-2.5 font-medium whitespace-nowrap ${
                        isSelf ? 'text-[#e8ba78]' : 'text-[#ece7de]'
                      }`}
                    >
                      {row.system}
                    </td>
                    <td className="px-3 py-2.5">{row.inputRep}</td>
                    <td className="px-3 py-2.5">{row.subtractiveDamage}</td>
                    <td className="px-3 py-2.5">{row.intactFalsification}</td>
                    <td className="px-3 py-2.5">{row.activeAcquisition}</td>
                    <td className="px-3 py-2.5">{row.openMeshGuard}</td>
                    <td className="px-3 py-2.5">{row.abstainGuard}</td>
                    <td className="px-3 py-2.5">{row.auditTrail}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* 04. Formal 4-Branch Protocol Specification */}
      <section className="space-y-3">
        <div>
          <h3 className="font-glyph text-base font-bold text-[#f2ece1]">
            三、四分支有界闭环协议定义
          </h3>
          <p className="mt-1 text-xs text-[#9b9387]">
            所有外部典籍检索或模型生成的候选均受宿主确定性几何门控约束，按以下四分支进入终态或二次采样。
          </p>
        </div>

        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          {PROTOCOL_BRANCHES.map((br) => (
            <div
              key={br.code}
              className="border border-[#ece7de]/10 bg-[#151412] p-4"
            >
              <div className="flex items-baseline justify-between gap-2">
                <span className="text-sm font-semibold text-[#f2ece1]">{br.name}</span>
                <span className="font-mono-tabular text-[11px] text-[#c8924a]">{br.code}</span>
              </div>
              <div className="mt-1.5 font-mono-tabular text-[11px] text-[#9b9387]">
                触发条件：{br.condition}
              </div>
              <p className="mt-2 text-xs leading-6 text-[#c6bfb3]">{br.action}</p>
            </div>
          ))}
        </div>
      </section>

      {/* 05. Open Problems & Honest System Limitations */}
      <section className="space-y-3 border-t border-[#ece7de]/10 pt-6">
        <div>
          <h3 className="font-glyph text-base font-bold text-[#f2ece1]">
            四、开放研究问题与当前方法局限
          </h3>
          <p className="mt-1 text-xs text-[#9b9387]">
            以下五类问题在现有二维与三维金石计算方法中仍未彻底解决，亦构成 Stele3D 后续演进的主要边界。
          </p>
        </div>

        <div className="divide-y divide-[#ece7de]/8 border-y border-[#ece7de]/10">
          {OPEN_PROBLEMS.map((item) => (
            <div key={item.index} className="grid grid-cols-1 gap-2 py-3.5 md:grid-cols-12">
              <div className="md:col-span-4">
                <span className="mr-2 font-mono-tabular text-xs text-[#c8924a]">{item.index}</span>
                <span className="text-sm font-medium text-[#f2ece1]">{item.title}</span>
              </div>
              <p className="text-xs leading-6 text-[#b5aea2] md:col-span-8">{item.detail}</p>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
};
