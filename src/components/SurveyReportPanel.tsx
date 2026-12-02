import { useState } from 'react';
import {
  BookMarked,
  CheckCircle2,
  Compass,
  GitBranch,
  Layers,
  ShieldCheck,
} from 'lucide-react';

type PaperTrack = 'all' | 'agent_llm' | 'restoration_2d' | 'geometry_3d';

interface VenuePaper {
  id: string;
  yearVenue: string;
  title: string;
  org: string;
  track: Exclude<PaperTrack, 'all'>;
  method: string;
  limitationVsStele3D: string;
  highlight?: boolean;
}

const TOP_VENUE_PAPERS: VenuePaper[] = [
  {
    id: 'epiagent',
    yearVenue: 'CVPR 2026',
    title: 'EpiAgent: An Agent-Centric System for Ancient Inscription Restoration',
    org: '东南大学 & 南京大学 (Shipeng Zhu, Hui Xue 等)',
    track: 'agent_llm',
    method:
      '提出 LLM 中央规划器，遵循 Observe–Conceive–Execute–Reevaluate 闭环，协同古籍辞典、多模态推理与专用 CV 工具完成残损碑刻修复。',
    limitationVsStele3D:
      '目前最接近的同行工作，但完全运行在 2D 拓片/照片空间；无原始 3D 三角网格在线重采样，缺少「完好光滑石面一票否决」与差集 ROI 掠射角主动补拍。',
    highlight: true,
  },
  {
    id: 'aeneas',
    yearVenue: 'Nature 2025',
    title: 'Aeneas: Contextualising ancient texts with generative neural networks',
    org: 'Google DeepMind + 牛津 / 诺丁汉 / 华威 / AUEB',
    track: 'agent_llm',
    method:
      '基于 17.6 万条拉丁铭文数据集（LED），首次结合铭文图像与文本进行历史平行文本检索、地理归属与不定长缺文修复（专家置信度 +44%）。',
    limitationVsStele3D:
      '单向开环预测与检索，不回原 3D 表面校验物理残痕；遇到碑刻异文或完全磨平空位时缺少三维硬几何否决机制。',
    highlight: true,
  },
  {
    id: 'oraclefusion',
    yearVenue: 'ICCV 2025',
    title: 'OracleFusion: Semantic Typography & Spatial Awareness Reasoning',
    org: 'CVF / 甲骨文多模态释读团队',
    track: 'agent_llm',
    method:
      '两阶段语义字形框架，借助 MLLM 的空间感知推理（SAR）解构古文字部首并生成结构受限矢量字形辅助考释。',
    limitationVsStele3D:
      '聚焦 2D 矢量形态与偏旁推导，未接入真实 3D 表面深度场与减材磨蚀区切分。',
  },
  {
    id: 'pdobs',
    yearVenue: 'EMNLP 2026 (Findings)',
    title: 'Interpretable OBS Decipherment via Progressive Glyph Analysis (PD-OBS)',
    org: 'ACL Anthology / 古文字 LVLM 团队',
    track: 'agent_llm',
    method:
      '提出渐进式字形分析 LVLM 框架与 PD-OBS 数据集，建立视觉部首到辞典释义的可解释推理链。',
    limitationVsStele3D:
      '依赖静态 2D 图像输入，缺乏主动重拍、裂纹解耦与物理磨蚀边界锁定。',
  },
  {
    id: 'alphaoracle',
    yearVenue: 'The Innovation 2026',
    title: 'AlphaOracle: Expert-Workflow Decipherment System',
    org: '古文字智能研究团队',
    track: 'agent_llm',
    method:
      '模拟人类专家「字形—语境—文献」考释链路，在大规模数字化拓片语料上显著提速甲骨文研判。',
    limitationVsStele3D:
      '属于 2D 拓片/文本工作流，未建立 3D 原网格残笔与完好石面的量化冲突判据。',
  },
  {
    id: 'mchdoc',
    yearVenue: 'CVPR 2026',
    title: 'MCHDoc: Multi-Carrier Chinese Historical Documents Benchmark',
    org: '历史文档视觉理解基准团队',
    track: 'restoration_2d',
    method:
      '覆盖碑刻拓片、简帛、古籍等多载体的历史文档视觉识别与结构一致性评测基准。',
    limitationVsStele3D:
      '纯 2D 图像评测基准，不包含原始三角面、深度剖面与空洞 validity 通道。',
  },
  {
    id: 'ciri',
    yearVenue: 'ACM MM 2024',
    title: 'Reproducing the Past: Chinese Inscription Rubbing Image (CIRI)',
    org: '东南大学 (Shipeng Zhu, Hui Xue, Na Nie 等)',
    track: 'restoration_2d',
    method:
      '构建大规模中文碑刻拓片修复数据集 CIRI，提出「完好—退化」配对合成管线与全局/局部扩散修复基线。',
    limitationVsStele3D:
      '扩散生成容易在重度磨蚀区画出视觉逼真但无物理凿痕依据的“幻觉笔画”，无法区分物理缺失与原本留白。',
  },
  {
    id: 'diffacr',
    yearVenue: 'AAAI',
    title: 'DiffACR & ARMCD: Automated Chinese Ancient Character Restoration',
    org: 'Honglei Li 等',
    track: 'restoration_2d',
    method:
      '构建多朝代拓片/写本单字数据集 ARMCD，以冷扩散模型提取侵蚀先验恢复残缺古汉字笔画。',
    limitationVsStele3D:
      '单字 2D 图像修复，缺少上下文文献联网互证与 3D 源表面残笔校准。',
  },
  {
    id: 'obsd',
    yearVenue: 'ACL 2024',
    title: 'OBSD: Oracle Bone Script Decipherment via Conditional Diffusion',
    org: '古文字扩散释读团队',
    track: 'restoration_2d',
    method:
      '首次引入条件扩散生成古文字向现代汉字演进的视觉线索，辅助冷僻字考释。',
    limitationVsStele3D:
      '生成线索无三维几何硬约束，不能对错误语料候选实施物理证伪。',
  },
  {
    id: 'vesuvius',
    yearVenue: '2023–2025 · 开放科学里程碑',
    title: 'Vesuvius Challenge (Volume Cartographer / Thaumato Anakalyptor)',
    org: '肯塔基大学 EduceLab & 全球开源社区',
    track: 'geometry_3d',
    method:
      '微米级 X 射线 CT 扫描碳化赫库兰尼姆卷轴 → 自动曲面分割虚拟展平 → 3D U-Net / 3D ViT 检测碳墨体素信号。',
    limitationVsStele3D:
      '攻克体数据层间展平与墨迹检测，尚未与 LLM 文献检索及回溯几何反证 Agent 闭环耦合。',
  },
  {
    id: '3dgs_neus',
    yearVenue: '2024–2026 · 图形学与文保',
    title: '3D Gaussian Splatting (FUNES .sog) & Neural Implicit Surfaces (NeuS)',
    org: '数字遗产神经渲染与计量研究社区',
    track: 'geometry_3d',
    method:
      '3DGS 保留石碑高频微纹理并支持 WebGL 实时浏览；计量级铭文分析结合 NeuS/Neuralangelo 提取水密网格与法向图。',
    limitationVsStele3D:
      '聚焦上游三维重建与展示，未集成有界取证状态机、裂纹/剥落独立通道与多轮释读闭环。',
  },
  {
    id: 'gigamesh_rti',
    yearVenue: '持续演进 · 文保标杆',
    title: 'GigaMesh (MSII 多尺度积分不变量) / 蓝光扫描虚拟拓片 / RTI 光度立体',
    org: '海德堡大学 (Mara 等) & 国内外碑林/文保机构',
    track: 'geometry_3d',
    method:
      '0.05–0.15mm 无损扫描或半球打光求解法向，用 MSII 曲率与局部去趋势拟合抑制风化噪点、生成高对比度电子虚拟拓片。',
    limitationVsStele3D:
      '典型上游单向开环：一旦输出静态 2D 虚拟拓片便停止使用三维几何，下游 AI 无法回碑按需重拍与证伪。',
  },
];

const HEAD_TO_HEAD = [
  {
    dim: '输入真相源',
    aeneas: '2D 照片 + 文本转写',
    epiagent: '2D 碑刻拓片 / 图像',
    stele3d: '原始 3D 三角网格（面片 ID + 重心 + 浮点深度）',
  },
  {
    dim: '减材物理区辨（刻痕/光滑/磨平/空洞）',
    aeneas: '无（仅 2D 外观）',
    epiagent: '2D 视觉分割（难分浅刻与石噪）',
    stele3d: '三区物理切分 + 裂纹掩码解耦 + validity 空洞反证',
  },
  {
    dim: '形近字歧义处理（如「張」vs「弘」）',
    aeneas: '输出概率排序即结束',
    epiagent: '图像级自评估（无新增物理观测）',
    stele3d: '计算笔画差集 ROI，主动调度垂直掠射角二轮 3D 补拍',
  },
  {
    dim: '异文与通行本冲突（如「仄」vs「昃」）',
    aeneas: '强语料先验易偏向通行本',
    epiagent: '依赖辞典与通行本修复先验',
    stele3d: '完好光滑石面一票否决通行本 → 触发二轮异文检索',
  },
  {
    dim: '全字磨平无字时的防幻觉底线',
    aeneas: '仍可能给出高概率语言补全',
    epiagent: '扩散修复存在补画假笔画风险',
    stele3d: '留存凿痕低于阈值强制 inconclusive_over_abraded 弃权',
  },
  {
    dim: '证据可审计性与账本边界',
    aeneas: '置信度 + 平行文献列表',
    epiagent: '修复图 + Agent 规划日志',
    stele3d: 'observed_text 与 verified_hypotheses 永久隔离 + 四色反证图',
  },
];

export function SurveyReportPanel() {
  const [track, setTrack] = useState<PaperTrack>('all');

  const visiblePapers =
    track === 'all' ? TOP_VENUE_PAPERS : TOP_VENUE_PAPERS.filter((p) => p.track === track);

  return (
    <div className="space-y-6">
      {/* Executive Answer — Direct & Honest 2026 Positioning */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        <div className="rounded border border-white/[0.08] bg-[#141920] p-4">
          <div className="flex items-center gap-2 text-xs font-semibold text-[#e6b364]">
            <Layers className="h-4 w-4" />
            1. 2023–2026 顶会与 3D 路线做到哪一步了？
          </div>
          <p className="mt-2 text-xs leading-relaxed text-slate-300">
            <strong className="text-slate-100">两条线都在爆发，但彼此割裂：</strong>
            一方面，2D 铭文 AI 已演进到 Agent 与多模态检索（<strong className="text-slate-100">EpiAgent, CVPR 2026</strong>；<strong className="text-slate-100">Aeneas, Nature 2025</strong>；CIRI, ACM MM 2024；OracleFusion, ICCV 2025）；另一方面，3D 路线聚焦上游重建与展平（蓝光虚拟拓片、GigaMesh MSII、Vesuvius CT 展平、3DGS/NeuS）。
          </p>
        </div>

        <div className="rounded border border-[#d99b43]/35 bg-[#161b23] p-4">
          <div className="flex items-center gap-2 text-xs font-semibold text-[#f1c47b]">
            <Compass className="h-4 w-4" />
            2. 对比 EpiAgent (CVPR 2026)，我们还是空白吗？
          </div>
          <p className="mt-2 text-xs leading-relaxed text-slate-300">
            <strong className="text-slate-100">纯 2D 碑帖 Agent 已不再是空白，但「3D 源网格闭环反证 Agent」仍是明确空白：</strong>
            EpiAgent 与 Aeneas 都工作在静态 2D 图像空间，看不到原石深度与完好光滑石面。我们把检索候选直接投影回<strong className="text-slate-100">原始 3D 网格</strong>做物理证伪，并在形近歧义时触发<strong className="text-slate-100">差集 ROI 二轮主动补拍</strong>，切中了 2D Agent 与 3D 计量之间的交叉真空。
          </p>
        </div>

        <div className="rounded border border-emerald-500/30 bg-emerald-500/[0.05] p-4">
          <div className="flex items-center gap-2 text-xs font-semibold text-emerald-300">
            <ShieldCheck className="h-4 w-4" />
            3. 细化后的 v2 多轮 Loop 解决了什么痛点？
          </div>
          <p className="mt-2 text-xs leading-relaxed text-slate-300">
            升级后的闭环不只是“搜一次→算一次重合”，而是具备<strong className="text-slate-100">四分支自适应能力</strong>：① 多尺度配准+3D 脊线方向对齐；② 形近字分差过小时自动计算差集 ROI 触发二轮掠射补拍；③ 完好石面否决通行本并触发二轮异文检索；④ 裂纹掩码解耦与全磨平诚实弃权。
          </p>
        </div>
      </div>

      {/* Head-to-Head Comparison vs EpiAgent (CVPR 2026) & Aeneas (Nature 2025) */}
      <div className="rounded border border-white/[0.08] bg-[#141920] p-5">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.07] pb-3">
          <div className="flex items-center gap-2 text-sm font-semibold text-slate-100">
            <BookMarked className="h-4 w-4 text-[#d99b43]" />
            核心对标矩阵：Stele3D 闭环 Agent vs. Aeneas (Nature 2025) vs. EpiAgent (CVPR 2026)
          </div>
          <span className="font-mono text-[11px] text-slate-500">
            完整文献详表见 docs/SURVEY_3D_EPIGRAPHY_LOOP.md
          </span>
        </div>

        <div className="mt-3 overflow-x-auto">
          <table className="w-full min-w-[760px] border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-white/10 text-[11px] text-slate-400">
                <th className="py-2.5 pr-3 font-medium">关键科学问题 / 能力维度</th>
                <th className="px-3 py-2.5 font-medium">Aeneas (Nature 2025)</th>
                <th className="px-3 py-2.5 font-medium">EpiAgent (CVPR 2026)</th>
                <th className="bg-[#d99b43]/10 px-3 py-2.5 font-semibold text-[#f1c47b]">
                  Stele3D v2 闭环 Agent（本项目）
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/[0.06]">
              {HEAD_TO_HEAD.map((row) => (
                <tr key={row.dim}>
                  <td className="py-2.5 pr-3 font-medium text-slate-200">{row.dim}</td>
                  <td className="px-3 py-2.5 text-slate-400">{row.aeneas}</td>
                  <td className="px-3 py-2.5 text-slate-300">{row.epiagent}</td>
                  <td className="bg-[#d99b43]/[0.07] px-3 py-2.5 font-medium text-emerald-300">
                    {row.stele3d}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Filterable 2023-2026 Top-Venue Literature Map */}
      <div className="rounded border border-white/[0.08] bg-[#141920] p-5">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/[0.07] pb-3.5">
          <div>
            <div className="text-[11px] font-mono uppercase tracking-[0.14em] text-[#d99b43]">
              2023–2026 Top-Venue & Frontier Literature Survey (12 Key Works)
            </div>
            <h2 className="mt-0.5 text-sm font-semibold text-slate-100">
              近三年顶会（CVPR / ICCV / ACM MM / AAAI / ACL / EMNLP / Nature）与 3D 路线全景梳理
            </h2>
          </div>

          <div className="inline-flex border border-white/10 bg-[#0e1115] p-0.5 text-[11px]">
            {(
              [
                { id: 'all', label: `全部 (${TOP_VENUE_PAPERS.length})` },
                { id: 'agent_llm', label: 'Agent 与多模态释读' },
                { id: 'restoration_2d', label: '2D 拓片/古字修复' },
                { id: 'geometry_3d', label: '3D 几何与虚拟展平' },
              ] as { id: PaperTrack; label: string }[]
            ).map((t) => (
              <button
                key={t.id}
                type="button"
                onClick={() => setTrack(t.id)}
                className={`px-2.5 py-1 transition-colors whitespace-nowrap ${
                  track === t.id
                    ? 'bg-[#222833] font-medium text-[#f8fafc]'
                    : 'text-[#8b96a6] hover:text-[#e6eaf0]'
                }`}
              >
                {t.label}
              </button>
            ))}
          </div>
        </div>

        <div className="mt-4 grid grid-cols-1 gap-3 md:grid-cols-2">
          {visiblePapers.map((p) => (
            <div
              key={p.id}
              className={`rounded border p-3.5 ${
                p.highlight
                  ? 'border-[#d99b43]/40 bg-[#171c25]'
                  : 'border-white/[0.07] bg-[#0f1319]'
              }`}
            >
              <div className="flex items-start justify-between gap-2">
                <h3 className="text-xs font-semibold leading-snug text-slate-100">{p.title}</h3>
                <span className="shrink-0 font-mono text-[10px] font-medium text-[#e6b364]">
                  {p.yearVenue}
                </span>
              </div>
              <div className="mt-1 text-[10px] text-slate-500">{p.org}</div>
              <div className="mt-2 space-y-1.5 text-[11px] leading-relaxed">
                <p className="text-slate-300">
                  <span className="text-slate-500">核心做法：</span>
                  {p.method}
                </p>
                <p className="text-amber-300/90">
                  <span className="text-slate-500">与我们的边界差异：</span>
                  {p.limitationVsStele3D}
                </p>
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* 4-Branch Multi-Round Agent Loop Architecture */}
      <div className="rounded border border-white/[0.08] bg-[#141920] p-5">
        <div className="flex items-center gap-2 text-sm font-semibold text-slate-100">
          <GitBranch className="h-4 w-4 text-[#d99b43]" />
          Stele3D v2 四分支自适应多轮闭环协议（Read → Retrieve → 3D Falsify → Active Re-sample）
        </div>
        <div className="mt-3.5 grid grid-cols-1 gap-3 md:grid-cols-2 lg:grid-cols-4">
          {[
            {
              tag: '分支 A · 单峰互证',
              cond: 'Δmargin ≥ 0.14 且 冲突 ≤ 24%',
              action:
                '留存区 3D 残笔召回与方向梯度一致性达标，直接写入 verified_hypotheses，磨蚀区显式保持不可观测。',
            },
            {
              tag: '分支 B · 差集主动二轮补拍',
              cond: '形近字歧义 Δmargin < 0.14',
              action:
                '自动计算前两名候选笔画对称差集 (B₁⊕B₂)∩Ω_obs，规划垂直于差异笔画的低仰角掠射光二轮高密重拍破局。',
            },
            {
              tag: '分支 C · 异文纠偏二轮检索',
              cond: '通行本完好石面冲突 > 32%',
              action:
                '原碑完好光滑石面一票否决通行本（如「昃」→「仄」），生成负约束触发二轮异文检索并回碑 3D 复验。',
            },
            {
              tag: '分支 D · 裂纹解耦与弃权',
              cond: '去裂纹后留存刻痕不足阈值',
              action:
                '先剥离 narrow_grooves 裂纹掩码防误认笔画；若整字已磨平，无视高语料置信度强制输出 inconclusive_over_abraded。',
            },
          ].map((b) => (
            <div key={b.tag} className="rounded border border-white/[0.07] bg-[#0f1319] p-3.5">
              <div className="flex items-center gap-1.5 text-xs font-semibold text-[#f1c47b]">
                <CheckCircle2 className="h-3.5 w-3.5 shrink-0" />
                <span>{b.tag}</span>
              </div>
              <div className="mt-1 font-mono text-[10px] text-slate-400">{b.cond}</div>
              <p className="mt-2 text-[11px] leading-relaxed text-slate-300">{b.action}</p>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
