import { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowRight,
  BookOpen,
  CheckCircle2,
  ExternalLink,
  GitBranch,
  Globe,
  Layers,
  Loader2,
  Play,
  Plus,
  RefreshCw,
  RotateCcw,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
} from 'lucide-react';
import {
  CALIBRATED_SPECIMENS_36,
  type CalibratedSpecimenSpec,
} from '../engine/calibratedDataset36';
import {
  reattributePassageClientLocal,
  searchClientCorpusLocal,
} from '../engine/clientCorpus';
import type { SteleField } from '../engine/steleField';
import type {
  ExemplarTrajectory,
  GlyphSlot,
  HypothesisVerificationResult,
  PassageAttributionHypothesis,
  PassageBacktestResult,
  ReattributionHypothesisKind,
  ScenarioId,
} from '../engine/types';
import {
  buildObservedFragmentContext,
  planNextLoopDecision,
  renderSlotReliefCanvas,
  renderSlotZonesCanvas,
  renderVerificationOverlayCanvas,
  verifyCandidateOnSteleField,
  verifyPassageAttributionOnSteleField,
} from '../engine/hypothesisLoop';
import { EXEMPLAR_TRAJECTORIES } from '../engine/exemplarTrajectories';

interface RetrievedCandidateItem {
  char: string;
  role: 'primary_corpus' | 'variant_or_radical' | 'distractor_control' | 'user_custom';
  rationale: string;
  sourceTitle: string;
}

interface CorpusDocHit {
  id: string;
  title: string;
  edition: string;
  url: string;
  snippet: string;
  score: number;
  matchedChar: string | null;
  authority: string;
}

interface GroundingLink {
  title: string;
  uri: string;
}

interface HypothesisLoopPanelProps {
  field: SteleField;
  scenarioId: ScenarioId;
  activeBenchmarkSpec?: CalibratedSpecimenSpec | null;
  onSwitchScenario: (id: ScenarioId) => void;
  onSelectSpecimen?: (spec: CalibratedSpecimenSpec | null) => void;
  onFocusGlyphIn3D: (glyph: GlyphSlot) => void;
  onLaunchTrajectory: (traj: ExemplarTrajectory) => void;
}

const DEFAULT_CANDIDATES_BY_SLOT: Record<string, RetrievedCandidateItem[]> = {
  g_00016: [
    {
      char: '張',
      role: 'primary_corpus',
      rationale: '《千字文》「辰宿列張」正字；左部「弓」对应留存 3D 残痕，右部「長」落入物理磨蚀区。',
      sourceTitle: '智永真草千字文（关中本）',
    },
    {
      char: '弘',
      role: 'variant_or_radical',
      rationale: '同「弓」部形近字对照：右部「厶」体量较窄，测试左半「弓」比例与中缝差集 ROI 补拍。',
      sourceTitle: '同偏旁形近对照',
    },
    {
      char: '強',
      role: 'variant_or_radical',
      rationale: '同「弓」部高频字对照：左「弓」偏窄且中缝结构与原碑残笔存在偏差。',
      sourceTitle: '同偏旁形近对照',
    },
    {
      char: '馳',
      role: 'distractor_control',
      rationale: '反证测试字（左「馬」非「弓」）：检验 3D 完好光滑石面是否直接物理证伪并触发整段来源重查。',
      sourceTitle: '误归因对照假说',
    },
  ],
  g_00008: [
    {
      char: '荒',
      role: 'primary_corpus',
      rationale: '《千字文》「宇宙洪荒」正字；上部「艹」与留存 3D 残笔吻合，下部「巟」落入磨蚀区。',
      sourceTitle: '智永真草千字文（关中本）',
    },
    {
      char: '茫',
      role: 'variant_or_radical',
      rationale: '同「艹」字头形近字对照：上部结构接近，检验「艹」落点与宽幅分差。',
      sourceTitle: '同偏旁形近对照',
    },
    {
      char: '草',
      role: 'variant_or_radical',
      rationale: '同「艹」字头对照：中段「日」上缘延伸入上半完好光滑石面，引发冲突。',
      sourceTitle: '同偏旁形近对照',
    },
    {
      char: '流',
      role: 'distractor_control',
      rationale: '反证测试字（无「艹」字头）：上半笔画与完好光滑石面严重冲突，应触发整段归因重查。',
      sourceTitle: '误归因对照假说',
    },
  ],
};

const REATTRIB_KIND_LABEL: Record<
  ReattributionHypothesisKind,
  { label: string; badgeClass: string }
> = {
  different_source_text: {
    label: '轴 ① · 换碑 / 换篇重归因',
    badgeClass: 'border-[#d99b43]/50 bg-[#d99b43]/12 text-[#f2c376]',
  },
  alternate_edition_recension: {
    label: '轴 ② · 换版本 / 写本系统',
    badgeClass: 'border-sky-500/45 bg-sky-500/12 text-sky-300',
  },
  anchor_misread_correction: {
    label: '轴 ③ · 修正弱锚点误读',
    badgeClass: 'border-violet-500/45 bg-violet-500/12 text-violet-300',
  },
};

function verdictMeta(verdict: HypothesisVerificationResult['verdict']) {
  switch (verdict) {
    case 'supported_partial_residue':
      return {
        label: '3D 残笔互证通过',
        color: 'text-emerald-300',
        border: 'border-emerald-500/35 bg-emerald-500/10',
        Icon: ShieldCheck,
      };
    case 'weak_partial_match':
      return {
        label: '弱兼容 · 建议二轮补拍',
        color: 'text-amber-300',
        border: 'border-amber-500/35 bg-amber-500/10',
        Icon: AlertTriangle,
      };
    case 'rejected_intact_conflict':
      return {
        label: '完好石面证伪 → 触发整段重查',
        color: 'text-rose-300',
        border: 'border-rose-500/35 bg-rose-500/10',
        Icon: ShieldAlert,
      };
    case 'inconclusive_over_abraded':
      return {
        label: '磨蚀过重 · 诚实弃权',
        color: 'text-slate-300',
        border: 'border-slate-500/35 bg-slate-500/10',
        Icon: AlertTriangle,
      };
  }
}

export function HypothesisLoopPanel({
  field,
  scenarioId,
  activeBenchmarkSpec,
  onSwitchScenario,
  onSelectSpecimen,
  onFocusGlyphIn3D,
  onLaunchTrajectory,
}: HypothesisLoopPanelProps) {
  const targetSlots = useMemo(() => {
    if (activeBenchmarkSpec) {
      const target = field.glyphs.find((g) => g.id === activeBenchmarkSpec.targetGlyphId);
      if (target) return [target];
    }
    const half = field.glyphs.filter((g) => g.condition === 'half_abraded');
    if (half.length > 0) return half;
    const alt = field.glyphs.filter(
      (g) => g.condition === 'abraded_blank' || g.condition === 'weathered_shallow' || g.condition === 'chipped_loss',
    );
    return alt.length > 0 ? alt : field.glyphs.slice(0, 2);
  }, [field, activeBenchmarkSpec]);

  const [selectedSlotId, setSelectedSlotId] = useState<string>(
    activeBenchmarkSpec?.targetGlyphId ?? targetSlots[0]?.id ?? 'g_00016',
  );

  useEffect(() => {
    if (activeBenchmarkSpec) {
      setSelectedSlotId(activeBenchmarkSpec.targetGlyphId);
      return;
    }
    if (!targetSlots.some((g) => g.id === selectedSlotId)) {
      setSelectedSlotId(targetSlots[0]?.id ?? field.glyphs[0].id);
    }
  }, [targetSlots, selectedSlotId, field, activeBenchmarkSpec]);

  const activeSlotIdx = useMemo(() => {
    const idx = field.glyphs.findIndex((g) => g.id === selectedSlotId);
    return idx >= 0 ? idx : 0;
  }, [field, selectedSlotId]);

  const activeSlot = field.glyphs[activeSlotIdx] ?? targetSlots[0];

  const [candidates, setCandidates] = useState<RetrievedCandidateItem[]>(
    DEFAULT_CANDIDATES_BY_SLOT['g_00016'],
  );
  const [selectedChar, setSelectedChar] = useState<string>('張');
  const [customChar, setCustomChar] = useState<string>('');
  const [showDiffRoi, setShowDiffRoi] = useState<boolean>(true);
  const [currentSourceTitle, setCurrentSourceTitle] = useState<string>('智永真草千字文（关中本）');
  const [simulatedWrongPassage, setSimulatedWrongPassage] = useState<PassageAttributionHypothesis | null>(
    null,
  );
  const [retrievalProvider, setRetrievalProvider] = useState<
    'preset' | 'local_approved_corpus' | 'gemini_google_search' | 'simulated_misattribution'
  >('preset');
  const [retrievalSummary, setRetrievalSummary] = useState<string>(
    '默认载入《千字文》半残多候选队列；点击「模拟残片误归出处」可直观体验回测报错后推翻整段出处、重查来源并全片 16 字位逐字 3D 验证的新闭环。',
  );
  const [corpusDocs, setCorpusDocs] = useState<CorpusDocHit[]>([]);
  const [groundingLinks, setGroundingLinks] = useState<GroundingLink[]>([]);
  const [loadingMode, setLoadingMode] = useState<
    'corpus' | 'gemini' | 'reattrib_corpus' | 'reattrib_gemini' | null
  >(null);
  const [apiError, setApiError] = useState<string | null>(null);

  // Passage-level Source Re-Attribution state
  const [reattribDiagnosis, setReattribDiagnosis] = useState<string | null>(null);
  const [reattribHypotheses, setReattribHypotheses] = useState<PassageAttributionHypothesis[]>([]);
  const [reattribLinks, setReattribLinks] = useState<GroundingLink[]>([]);
  const [reattribProvider, setReattribProvider] = useState<string | null>(null);

  useEffect(() => {
    if (!activeSlot) return;

    if (activeBenchmarkSpec) {
      const specCandidates: RetrievedCandidateItem[] = activeBenchmarkSpec.candidates.map(
        (ch, idx) => ({
          char: ch,
          role:
            activeBenchmarkSpec.track === 'track6_passage_reattribution' ||
            activeBenchmarkSpec.track === 'track2_falsify'
              ? 'distractor_control'
              : idx === 0
                ? 'primary_corpus'
                : 'variant_or_radical',
          rationale:
            activeBenchmarkSpec.track === 'track6_passage_reattribution'
              ? `初轮误归《${activeBenchmarkSpec.initialMisattributedSource ?? '错误出处'}》推出「${ch}」，正接受原碑 3D 完好石面物理证伪。`
              : `${activeBenchmarkSpec.id}（${activeBenchmarkSpec.sourceText}）标定候选字 · ${activeBenchmarkSpec.visibleRadicalHint}`,
          sourceTitle:
            activeBenchmarkSpec.initialMisattributedSource ?? activeBenchmarkSpec.sourceText,
        }),
      );
      setCandidates(specCandidates);
      setSelectedChar(specCandidates[0]?.char ?? '張');
      setCurrentSourceTitle(
        activeBenchmarkSpec.initialMisattributedSource ?? activeBenchmarkSpec.sourceText,
      );
      if (
        activeBenchmarkSpec.track === 'track6_passage_reattribution' &&
        activeBenchmarkSpec.initialMisattributedPassage16
      ) {
        setSimulatedWrongPassage({
          id: `wrong_${activeBenchmarkSpec.id.toLowerCase()}`,
          sourceTitle:
            activeBenchmarkSpec.initialMisattributedSource ?? '初轮误配出处',
          edition: 'Track 6 真实跨碑误归案（将被 3D 全片回测推翻）',
          reattributionKind: 'different_source_text',
          revisedPassage: activeBenchmarkSpec.initialMisattributedPassage16,
          targetChar: activeBenchmarkSpec.candidates[0] ?? '',
          changedAnchorNotes: [activeBenchmarkSpec.calibrationNote],
          rationale: activeBenchmarkSpec.visibleRadicalHint,
        });
        setRetrievalProvider('simulated_misattribution');
        setRetrievalSummary(
          `已载入 ${activeBenchmarkSpec.id} · ${activeBenchmarkSpec.name}：点击下方「本地多碑/多版本整段重查」即可观看 Loop v4 推翻错误出处并执行 16 字位 3D 回测。`,
        );
      } else {
        setSimulatedWrongPassage(null);
        setRetrievalProvider('preset');
        setRetrievalSummary(
          `已载入馆藏标定碑刻 ${activeBenchmarkSpec.id} · ${activeBenchmarkSpec.name}（${activeBenchmarkSpec.provenance.museumOrSite} · ${activeBenchmarkSpec.provenance.carvingYear}）。`,
        );
      }
      setCorpusDocs([]);
      setGroundingLinks([]);
      setReattribDiagnosis(null);
      setReattribHypotheses([]);
      setReattribLinks([]);
      setReattribProvider(null);
      setApiError(null);
      return;
    }

    const preset = DEFAULT_CANDIDATES_BY_SLOT[activeSlot.id] ?? [
      {
        char: activeSlot.trueChar || '收',
        role: 'primary_corpus',
        rationale: '当前槽位基准测试候选字。',
        sourceTitle: '槽位对照',
      },
      {
        char: '馳',
        role: 'distractor_control',
        rationale: '反证对照字。',
        sourceTitle: '反证测试',
      },
    ];
    setCandidates(preset);
    setSelectedChar(preset[0].char);
    setCurrentSourceTitle(preset[0].sourceTitle);
    setSimulatedWrongPassage(null);
    setRetrievalProvider('preset');
    setCorpusDocs([]);
    setGroundingLinks([]);
    setReattribDiagnosis(null);
    setReattribHypotheses([]);
    setReattribLinks([]);
    setReattribProvider(null);
    setApiError(null);
  }, [activeSlot?.id, scenarioId, activeBenchmarkSpec]);

  const fragmentCtx = useMemo(
    () => buildObservedFragmentContext(field, activeSlotIdx),
    [field, activeSlotIdx],
  );

  // Run v4 real-time 3D geometric verification (with anisotropic scale registration) for every candidate
  const verifications = useMemo(() => {
    if (!activeSlot) return [];
    return candidates.map((item) => ({
      item,
      result: verifyCandidateOnSteleField(field, activeSlot, item.char, 96, 'v4'),
    }));
  }, [field, activeSlot, candidates]);

  // Run upgraded 4-branch adaptive loop decision gate (Branch C = reattribute_passage_source)
  const loopDecision = useMemo(
    () =>
      planNextLoopDecision(
        verifications.map((v) => v.result),
        0.14,
        {
          failedSlotId: activeSlot?.id,
          observedFragmentTemplate: fragmentCtx.observedFragmentTemplate,
          softAnchorSlotIds: fragmentCtx.softAnchorSlotIds,
        },
      ),
    [verifications, activeSlot?.id, fragmentCtx],
  );

  const activeVerification = useMemo(() => {
    const hit = verifications.find((v) => v.item.char === selectedChar);
    return hit ?? verifications[0] ?? null;
  }, [verifications, selectedChar]);

  // Live full-fragment 3D back-testing for every re-attributed passage hypothesis (and rejected baseline if simulated)
  const rejectedPassageBacktest: PassageBacktestResult | null = useMemo(() => {
    if (!simulatedWrongPassage) return null;
    return verifyPassageAttributionOnSteleField(field, activeSlotIdx, simulatedWrongPassage, 56);
  }, [field, activeSlotIdx, simulatedWrongPassage]);

  const passageBacktests: PassageBacktestResult[] = useMemo(() => {
    if (reattribHypotheses.length === 0) return [];
    return reattribHypotheses
      .map((hyp) => verifyPassageAttributionOnSteleField(field, activeSlotIdx, hyp, 56))
      .sort((a, b) => b.passageScore - a.passageScore);
  }, [field, activeSlotIdx, reattribHypotheses]);

  const reliefCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const zonesCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    if (!activeSlot || !activeVerification) return;
    if (reliefCanvasRef.current) {
      renderSlotReliefCanvas(reliefCanvasRef.current, field, activeSlot);
    }
    if (zonesCanvasRef.current) {
      renderSlotZonesCanvas(zonesCanvasRef.current, activeVerification.result);
    }
    if (overlayCanvasRef.current) {
      renderVerificationOverlayCanvas(
        overlayCanvasRef.current,
        activeVerification.result,
        showDiffRoi ? loopDecision.discriminatingBboxRel : undefined,
      );
    }
  }, [field, activeSlot, activeVerification, showDiffRoi, loopDecision.discriminatingBboxRel]);

  const contextTemplate =
    activeSlot?.contextTemplate ??
    (activeSlot?.id === 'g_00006' ? '冬重張露龍□讓律' : '日月盈昃辰宿列□');

  const handleSimulateWrongSourceAttribution = () => {
    const wrongChar = activeSlot?.id === 'g_00008' ? '流' : '馳';
    const wrongSource =
      activeSlot?.id === 'g_00008'
        ? '《周易·丰卦》并出句误归（错按「天地盈虚」系谱对齐）'
        : '《唐代天文残碑·误归他篇》初轮误配出处';
    const wrongPassage =
      activeSlot?.id === 'g_00008'
        ? '日中則昃月盈則流天地盈虛與時消息'
        : '日中則昃月盈則食日月盈昃辰宿列馳';

    setCandidates([
      {
        char: wrongChar,
        role: 'distractor_control',
        rationale: `初轮检索仅凭局部残片误归至 ${wrongSource}，推出该槽位应为「${wrongChar}」——现回测原碑 3D 石面！`,
        sourceTitle: wrongSource,
      },
    ]);
    setSelectedChar(wrongChar);
    setCurrentSourceTitle(wrongSource);
    setSimulatedWrongPassage({
      id: 'wrong_initial_source',
      sourceTitle: wrongSource,
      edition: '初轮错误归因假设（将被 3D 全片回测推翻）',
      reattributionKind: 'different_source_text',
      revisedPassage: wrongPassage,
      targetChar: wrongChar,
      changedAnchorNotes: ['初轮短残片误匹配他篇典籍'],
      rationale: '展示单槽位冲突如何暴露整段文献出处归因错误。',
    });
    setRetrievalProvider('simulated_misattribution');
    setRetrievalSummary(
      `已注入典型「短残片误归出处」场景：${wrongSource} 推出「${wrongChar}」，但在 3D 完好光滑石面上直接发生物理冲突！决策门已拒绝单字打补丁，强制切入「分支 C · 整段来源归因重查」。`,
    );
    setReattribDiagnosis(null);
    setReattribHypotheses([]);
    setReattribLinks([]);
    setApiError(null);
  };

  const handleResetDefaultCandidates = () => {
    if (!activeSlot) return;
    const preset = DEFAULT_CANDIDATES_BY_SLOT[activeSlot.id] ?? DEFAULT_CANDIDATES_BY_SLOT['g_00016'];
    setCandidates(preset);
    setSelectedChar(preset[0].char);
    setCurrentSourceTitle(preset[0].sourceTitle);
    setSimulatedWrongPassage(null);
    setRetrievalProvider('preset');
    setReattribDiagnosis(null);
    setReattribHypotheses([]);
    setReattribLinks([]);
    setApiError(null);
  };

  const handleLocalCorpusLookup = async () => {
    setLoadingMode('corpus');
    setApiError(null);
    const applyLocalResult = (data: {
      documents?: CorpusDocHit[];
      candidates?: RetrievedCandidateItem[];
      provider?: string;
    }) => {
      setCorpusDocs(data.documents ?? []);
      setGroundingLinks([]);
      setRetrievalProvider('local_approved_corpus');
      setRetrievalSummary(
        `典籍库（${data.provider ?? 'local_approved_corpus'}）命中 ${(data.documents ?? []).length} 份历代碑刻文献（authority = untrusted_source_text），已自动送回 3D 原网格完成 Loop v4 各向异性与脊线反证。`,
      );
      if (Array.isArray(data.candidates) && data.candidates.length > 0) {
        setCurrentSourceTitle(data.candidates[0].sourceTitle || currentSourceTitle);
        const merged: RetrievedCandidateItem[] = [...data.candidates];
        const fallback = DEFAULT_CANDIDATES_BY_SLOT[activeSlot.id] ?? [];
        for (const f of fallback) {
          if (!merged.some((m) => m.char === f.char)) merged.push(f);
        }
        setCandidates(merged.slice(0, 5));
        setSelectedChar(merged[0].char);
      }
    };

    try {
      if (typeof window !== 'undefined' && window.location.protocol === 'file:') {
        applyLocalResult(searchClientCorpusLocal(contextTemplate, 4));
        return;
      }
      const res = await fetch('/api/epigraphy/corpus', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ contextTemplate }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      applyLocalResult(data);
    } catch {
      // Seamless offline / static-host fallback (zero backend required!)
      applyLocalResult(searchClientCorpusLocal(contextTemplate, 4));
    } finally {
      setLoadingMode(null);
    }
  };

  const handleGeminiWebSearch = async () => {
    setLoadingMode('gemini');
    setApiError(null);
    if (typeof window !== 'undefined' && window.location.protocol === 'file:') {
      setApiError(
        '当前处于纯离线单文件 HTML 模式（file://），无 Node 后端代理；请使用左侧「本地典籍库检索」（已内置全部 36 碑多版本典籍，零网络完整运行），或启动 Express 服务后启用 Gemini 联网检索。',
      );
      setLoadingMode(null);
      return;
    }
    try {
      const res = await fetch('/api/epigraphy/retrieve', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          contextTemplate,
          visibleRadicalHint: activeSlot?.visibleHint ?? '局部石面存在亚毫米残余刻痕',
          abradedSideHint:
            activeSlot?.halfAbrasion === 'right_half'
              ? '字框右半部已物理磨蚀光滑（约52%不可观测）'
              : activeSlot?.halfAbrasion === 'bottom_half'
                ? '字框下半部已物理剥蚀磨平（约54%不可观测）'
                : '局部风化磨蚀',
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || `联网检索请求失败 (${res.status})`);
      setRetrievalProvider('gemini_google_search');
      setRetrievalSummary(
        data.summary ||
          `Gemini (${data.model}) 通过 Google Search 实时召回 ${(data.candidates ?? []).length} 个候选字，并已自动投影回原 3D 碑面完成 Loop v4 物理反证。`,
      );
      setGroundingLinks(data.groundingLinks ?? []);
      setCorpusDocs([]);
      if (Array.isArray(data.candidates) && data.candidates.length > 0) {
        setCurrentSourceTitle(data.candidates[0].sourceTitle || currentSourceTitle);
        setCandidates(data.candidates);
        setSelectedChar(data.candidates[0].char);
      }
    } catch (err: unknown) {
      setApiError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoadingMode(null);
    }
  };

  const handlePassageReattribution = async (mode: 'corpus' | 'gemini') => {
    const failedCandidate =
      verifications.find((v) => v.result.verdict === 'rejected_intact_conflict') ??
      activeVerification;
    const rejectedChar = failedCandidate?.item.char ?? selectedChar;
    const conflictPct = (failedCandidate?.result.intactConflict ?? 0.5) * 100;

    setLoadingMode(mode === 'gemini' ? 'reattrib_gemini' : 'reattrib_corpus');
    setApiError(null);

    const runOfflineReattrib = () => {
      const localRes = reattributePassageClientLocal({
        observedFragment: fragmentCtx.observedFragmentTemplate,
        failedSlotIdx: activeSlotIdx,
        failedSlotId: activeSlot?.id ?? 'g_00016',
        rejectedChar,
        rejectedSourceTitle: currentSourceTitle,
        conflictPct,
        softAnchorIndices: fragmentCtx.softAnchorIndices,
      });
      setReattribProvider(localRes.provider);
      setReattribDiagnosis(localRes.diagnosis);
      setReattribHypotheses(localRes.hypotheses);
      setReattribLinks([]);
    };

    if (typeof window !== 'undefined' && window.location.protocol === 'file:') {
      if (mode === 'gemini') {
        setApiError(
          '当前为离线单文件 HTML 模式，Gemini 联网接口需后端运行；已为您提示改用「本地多碑/多版本整段重查」（内置全部 36 碑跨碑重归因与 16 字位 3D 回测）。',
        );
      } else {
        runOfflineReattrib();
      }
      setLoadingMode(null);
      return;
    }

    try {
      const res = await fetch('/api/epigraphy/reattribute', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          mode,
          observedFragment: fragmentCtx.observedFragmentTemplate,
          failedSlotIdx: activeSlotIdx,
          failedSlotId: activeSlot?.id ?? 'g_00016',
          rejectedChar,
          rejectedSourceTitle: currentSourceTitle,
          conflictPct,
          survivingRadicalHint: activeSlot?.visibleHint ?? '留存区可见亚毫米凿痕凹槽',
          softAnchorIndices: fragmentCtx.softAnchorIndices,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || `整段来源归因重查失败 (${res.status})`);
      setReattribProvider(data.provider || mode);
      setReattribDiagnosis(data.diagnosis || null);
      setReattribHypotheses(Array.isArray(data.hypotheses) ? data.hypotheses : []);
      setReattribLinks(Array.isArray(data.groundingLinks) ? data.groundingLinks : []);
    } catch (err: unknown) {
      if (mode === 'corpus') {
        // Transparent fallback for GitHub Pages / static HTML hosts
        runOfflineReattrib();
      } else {
        setApiError(err instanceof Error ? err.message : String(err));
      }
    } finally {
      setLoadingMode(null);
    }
  };

  const handleAdoptReattributedPassage = (bt: PassageBacktestResult) => {
    const hyp = bt.hypothesis;
    setCurrentSourceTitle(`${hyp.sourceTitle}（${hyp.edition}）`);
    setCandidates((prev) => {
      const filtered = prev.filter((p) => p.char !== hyp.targetChar);
      const adopted: RetrievedCandidateItem = {
        char: hyp.targetChar,
        role: 'primary_corpus',
        rationale: `整段重归因采纳《${hyp.sourceTitle}》：全片 ${bt.confirmedSlots}/${bt.evaluatedSlots} 槽位 3D 回测一致（${(bt.passageAgreementRate * 100).toFixed(0)}%）。`,
        sourceTitle: hyp.sourceTitle,
      };
      return [adopted, ...filtered].slice(0, 5);
    });
    setSelectedChar(hyp.targetChar);
    setRetrievalSummary(
      `已完成整段归因切换 → 《${hyp.sourceTitle}》（全片 3D 一致率 ${(bt.passageAgreementRate * 100).toFixed(0)}%，目标位「${hyp.targetChar}」与上下文全部通过原碑核验）。`,
    );
  };

  const handleAddCustomChar = () => {
    const chars = [...customChar.trim()];
    if (chars.length === 0) return;
    const ch = chars[0];
    if (!candidates.some((c) => c.char === ch)) {
      setCandidates((prev) => [
        ...prev,
        {
          char: ch,
          role: 'user_custom',
          rationale: '用户手动注入的单字假设：若在完好石面上证伪，将自动建议升级为整段来源归因重查。',
          sourceTitle: '人工自定义证伪测试',
        },
      ]);
    }
    setSelectedChar(ch);
    setCustomChar('');
  };

  const isHalfAbradedScenario = scenarioId === 'half_abraded_loop';
  const vMeta = activeVerification ? verdictMeta(activeVerification.result.verdict) : null;
  const hasAnyConflict =
    loopDecision.action === 'reattribute_passage_source' ||
    activeVerification?.result.verdict === 'rejected_intact_conflict';

  const branchBadgeStyle =
    loopDecision.action === 'commit_supported_hypothesis'
      ? 'border-emerald-500/40 bg-emerald-500/10 text-emerald-300'
      : loopDecision.action === 'active_discriminating_resample'
        ? 'border-sky-500/40 bg-sky-500/10 text-sky-300'
        : loopDecision.action === 'reattribute_passage_source'
          ? 'border-rose-500/50 bg-rose-500/12 text-rose-200'
          : 'border-slate-500/40 bg-slate-500/10 text-slate-300';

  return (
    <div className="h-full overflow-y-auto bg-[#0e1115] px-6 py-5">
      <div className="mx-auto max-w-[1440px] space-y-5">
        {/* Header */}
        <div className="flex flex-wrap items-end justify-between gap-4 border-b border-white/[0.08] pb-4">
          <div>
            <div className="text-[11px] font-mono uppercase tracking-[0.16em] text-[#d99b43]">
              Stele3D Loop v4 · Fragment-Level Source Attribution Re-Evaluation Loop
            </div>
            <h1 className="mt-1 font-['Plus_Jakarta_Sans','Noto_Serif_SC',sans-serif] text-xl font-semibold text-slate-100">
              半字磨蚀闭环工作台 · 回测出错触发「整段文献来源归因重查」与全片 3D 联合验证
            </h1>
            <p className="mt-1 max-w-4xl text-xs leading-relaxed text-slate-400">
              新版闭环升级核心规则：当候选字在原碑完好光滑石面上发生物理证伪冲突时，
              <strong className="font-medium text-slate-200">
                严禁只局部改一个字了事
              </strong>
              ——系统立即作废当前整段出处假设，从<strong className="font-medium text-[#f2c376]">① 换碑/换篇 · ② 换版本系统 · ③ 复核弱锚点误读</strong>三轴重查整段文字来源，并将整段所有可观测字位同时投影回原 3D 石面逐字验证。
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            {simulatedWrongPassage ? (
              <button
                type="button"
                onClick={handleResetDefaultCandidates}
                className="flex items-center gap-1.5 border border-white/15 bg-[#19202a] px-3 py-2 text-xs font-medium text-slate-200 transition-colors hover:border-white/30"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                恢复正常对照队列
              </button>
            ) : (
              <button
                type="button"
                onClick={handleSimulateWrongSourceAttribution}
                className="flex items-center gap-1.5 border border-rose-500/50 bg-rose-500/15 px-3.5 py-2 text-xs font-medium text-rose-200 transition-colors hover:bg-rose-500/25"
              >
                <ShieldAlert className="h-3.5 w-3.5" />
                模拟：残片误归出处 → 触发整段重查
              </button>
            )}
            {!isHalfAbradedScenario && !activeBenchmarkSpec && (
              <button
                type="button"
                onClick={() => onSwitchScenario('half_abraded_loop')}
                className="flex items-center gap-2 border border-[#d99b43]/50 bg-[#d99b43]/15 px-3.5 py-2 text-xs font-medium text-[#f1c47b] transition-colors hover:bg-[#d99b43]/25"
              >
                <RefreshCw className="h-3.5 w-3.5" />
                切换到千字文半残碑
              </button>
            )}
          </div>
        </div>

        {/* 36-Stele Interactive Dataset Switcher Bar */}
        {onSelectSpecimen && (
          <div className="flex flex-wrap items-center justify-between gap-3 border border-white/[0.08] bg-[#141920] px-4 py-3">
            <div className="flex flex-wrap items-center gap-2.5">
              <span className="text-xs font-semibold text-[#d99b43] whitespace-nowrap">
                切换测试碑刻（36 份历代馆藏碑刻）：
              </span>
              <select
                value={activeBenchmarkSpec?.id ?? '__default__'}
                onChange={(e) => {
                  if (e.target.value === '__default__') {
                    onSelectSpecimen(null);
                    onSwitchScenario('half_abraded_loop');
                    return;
                  }
                  const found = CALIBRATED_SPECIMENS_36.find((s) => s.id === e.target.value);
                  if (found) onSelectSpecimen(found);
                }}
                className="h-8 max-w-[360px] border border-white/15 bg-[#0e1115] px-2.5 text-xs text-slate-100 focus:border-[#d99b43] focus:outline-none"
              >
                <option value="__default__">默认演示 · 关中千字文双半残碑（張 / 荒）</option>
                {CALIBRATED_SPECIMENS_36.map((sp) => (
                  <option key={sp.id} value={sp.id}>
                    {sp.id} · [{sp.trackLabel}] {sp.name}
                  </option>
                ))}
              </select>
              {/* Quick-jump featured museum steles */}
              <div className="flex flex-wrap items-center gap-1.5">
                {(['S25', 'S26', 'S28', 'S09', 'S23', 'S30'] as const).map((sid) => {
                  const sp = CALIBRATED_SPECIMENS_36.find((x) => x.id === sid);
                  if (!sp) return null;
                  const active = activeBenchmarkSpec?.id === sid;
                  const shortTag =
                    sid === 'S25'
                      ? 'S25 MIA元谧实扫'
                      : sid === 'S26'
                        ? 'S26 秦峄山重归因'
                        : sid === 'S28'
                          ? 'S28 爨宝子重归因'
                          : sid === 'S09'
                            ? 'S09 敦煌异文仄'
                            : sid === 'S23'
                              ? 'S23 0.14mm始平公'
                              : 'S30 柳公权神策军';
                  return (
                    <button
                      key={sid}
                      type="button"
                      onClick={() => onSelectSpecimen(sp)}
                      className={`border px-2 py-1 text-[11px] font-medium transition-colors whitespace-nowrap ${
                        active
                          ? 'border-[#d99b43] bg-[#d99b43]/18 text-[#f2c376]'
                          : 'border-white/10 bg-[#0e1115] text-slate-400 hover:border-white/25 hover:text-slate-200'
                      }`}
                    >
                      {shortTag}
                    </button>
                  );
                })}
              </div>
            </div>
            {activeBenchmarkSpec && (
              <div className="font-mono text-[10px] text-slate-400">
                {activeBenchmarkSpec.provenance.museumOrSite} ·{' '}
                {activeBenchmarkSpec.provenance.carvingYear}
              </div>
            )}
          </div>
        )}

        {/* Live 4-Branch Decision Gate Banner */}
        <div className={`border px-4 py-3 ${branchBadgeStyle}`}>
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-start gap-2.5">
              <GitBranch className="mt-0.5 h-4 w-4 shrink-0" />
              <div>
                <div className="text-xs font-semibold">
                  实时闭环决策门（plan_next_loop_action） · {loopDecision.action}
                </div>
                <p className="mt-0.5 text-xs opacity-90">{loopDecision.summary}</p>
              </div>
            </div>
            <div className="flex flex-wrap items-center gap-4 font-mono text-[11px] tabular-nums">
              <span>
                当前整段出处: <strong className="font-sans">{currentSourceTitle}</strong>
              </span>
              <span>
                Δmargin: <strong>{(loopDecision.margin * 100).toFixed(1)}pp</strong>
              </span>
              {loopDecision.recommendedLight && (
                <span>
                  二轮掠射光:{' '}
                  <strong>
                    az {loopDecision.recommendedLight.azimuthDeg}° / el{' '}
                    {loopDecision.recommendedLight.elevationDeg}°
                  </strong>
                </span>
              )}
            </div>
          </div>
        </div>

        {/* Passage-Level Source Attribution Re-Evaluation Panel (Highlighted on Conflict or Always Triggerable) */}
        <section
          className={`border p-4 transition-colors ${
            hasAnyConflict
              ? 'border-rose-500/45 bg-[#191318]'
              : 'border-white/[0.08] bg-[#141920]'
          }`}
        >
          <div className="flex flex-wrap items-start justify-between gap-4 border-b border-white/[0.08] pb-3.5">
            <div>
              <div className="flex items-center gap-2">
                <Layers className="h-4 w-4 text-[#d99b43]" />
                <span className="text-xs font-semibold text-slate-100">
                  分支 C · 整段文献来源归因重查与全片 3D 联合回测（Passage-Level Re-Attribution）
                </span>
                {hasAnyConflict && (
                  <span className="border border-rose-500/50 bg-rose-500/20 px-2 py-0.5 font-mono text-[10px] font-semibold text-rose-200">
                    已触发整段出处重审
                  </span>
                )}
              </div>
              <p className="mt-1 text-[11px] leading-relaxed text-slate-400">
                全片实测观测序列（共 {field.glyphs.length} 位）：
                <span className="ml-1 font-['Noto_Serif_SC',serif] text-xs tracking-widest text-slate-200">
                  {fragmentCtx.observedFragmentTemplate}
                </span>
                {fragmentCtx.softAnchorSlotIds.length > 0 && (
                  <span className="ml-2 font-mono text-[10px] text-amber-300/90">
                    （可复核弱锚点：{fragmentCtx.softAnchorSlotIds.join(', ')}）
                  </span>
                )}
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                disabled={loadingMode !== null}
                onClick={() => handlePassageReattribution('corpus')}
                className="flex items-center gap-1.5 border border-[#d99b43]/50 bg-[#d99b43]/15 px-3 py-1.5 text-xs font-medium text-[#f5ca82] transition-colors hover:bg-[#d99b43]/25 disabled:opacity-50"
              >
                {loadingMode === 'reattrib_corpus' ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <BookOpen className="h-3.5 w-3.5" />
                )}
                本地多碑/多版本整段重查
              </button>
              <button
                type="button"
                disabled={loadingMode !== null}
                onClick={() => handlePassageReattribution('gemini')}
                className="flex items-center gap-1.5 border border-sky-500/45 bg-sky-500/12 px-3 py-1.5 text-xs font-medium text-sky-200 transition-colors hover:bg-sky-500/22 disabled:opacity-50"
              >
                {loadingMode === 'reattrib_gemini' ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Globe className="h-3.5 w-3.5" />
                )}
                Gemini 联网整段来源考证
              </button>
            </div>
          </div>

          {/* 3 Re-Attribution Diagnostic Axes */}
          <div className="mt-3 grid grid-cols-1 gap-2.5 md:grid-cols-3">
            <div className="border border-white/[0.06] bg-[#0e1115] p-2.5 text-[11px]">
              <div className="font-medium text-[#f2c376]">① 换碑 / 换篇重归因</div>
              <p className="mt-0.5 text-slate-400">
                检查短残片是否因套语（如「日月盈…」「君諱…」）张冠李戴错配了另一方碑刻或典源并出句。
              </p>
            </div>
            <div className="border border-white/[0.06] bg-[#0e1115] p-2.5 text-[11px]">
              <div className="font-medium text-sky-300">② 换版本 / 写本系统</div>
              <p className="mt-0.5 text-slate-400">
                跳出单一通行本，整段切换至敦煌写本、北魏石刻俗字或唐碑异文系统并重查全片用字。
              </p>
            </div>
            <div className="border border-white/[0.06] bg-[#0e1115] p-2.5 text-[11px]">
              <div className="font-medium text-violet-300">③ 复核风化弱锚点误读</div>
              <p className="mt-0.5 text-slate-400">
                解除浅刻/半残邻字的硬锚点锁定，允许重查阶段推翻邻近误读字并整段重新对齐 3D 碑面。
              </p>
            </div>
          </div>

          {/* Rejected Old Passage Full-Fragment 3D Audit (if simulated wrong source is active) */}
          {rejectedPassageBacktest && (
            <div className="mt-3 border border-rose-500/40 bg-rose-500/[0.06] p-3">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                <div className="flex items-center gap-2">
                  <ShieldAlert className="h-4 w-4 text-rose-400" />
                  <span className="font-semibold text-rose-200">
                    原假设整段出处已作废：{rejectedPassageBacktest.hypothesis.sourceTitle}
                  </span>
                </div>
                <span className="font-mono text-[11px] text-rose-300">
                  全片 3D 一致 {rejectedPassageBacktest.confirmedSlots}/
                  {rejectedPassageBacktest.evaluatedSlots}（冲突{' '}
                  {rejectedPassageBacktest.falsifiedSlots} 槽位 · 判定{' '}
                  {rejectedPassageBacktest.verdict}）
                </span>
              </div>
              <div className="mt-2 grid grid-cols-8 gap-1 sm:grid-cols-16">
                {rejectedPassageBacktest.slotAudits.map((sa) => (
                  <div
                    key={sa.glyphId}
                    title={`${sa.glyphId}: 提案「${sa.proposedChar}」 · ${sa.verdict} · 冲突 ${(sa.intactConflict * 100).toFixed(0)}%`}
                    className={`border px-1 py-1 text-center font-['Noto_Serif_SC',serif] text-xs ${
                      sa.verdict === 'supported_partial_residue'
                        ? 'border-emerald-500/40 bg-emerald-500/15 text-emerald-200'
                        : sa.verdict === 'rejected_intact_conflict'
                          ? 'border-rose-500/60 bg-rose-500/20 text-rose-200'
                          : 'border-slate-600/40 bg-slate-700/20 text-slate-400'
                    } ${sa.isTargetSlot ? 'ring-1 ring-[#d99b43]' : ''}`}
                  >
                    <div>{sa.proposedChar}</div>
                    <div className="font-mono text-[9px] opacity-80">
                      {sa.verdict === 'supported_partial_residue'
                        ? '✓'
                        : sa.verdict === 'rejected_intact_conflict'
                          ? '✕'
                          : '·'}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Re-Attributed Competing Passage Hypotheses with Live Full-Fragment 3D Back-Testing */}
          {reattribDiagnosis && (
            <div className="mt-3 border-t border-white/[0.08] pt-3">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                <span className="font-medium text-slate-200">
                  <span className="mr-1.5 font-mono text-[10px] text-[#d99b43]">
                    [{reattribProvider}]
                  </span>
                  {reattribDiagnosis}
                </span>
              </div>

              {passageBacktests.length > 0 && (
                <div className="mt-3 space-y-2.5">
                  {passageBacktests.map((bt) => {
                    const kindMeta = REATTRIB_KIND_LABEL[bt.hypothesis.reattributionKind];
                    const isConfirmed = bt.verdict === 'passage_confirmed';
                    const isFalsified = bt.verdict === 'passage_falsified';
                    return (
                      <div
                        key={bt.hypothesis.id}
                        className={`border p-3 ${
                          isConfirmed
                            ? 'border-emerald-500/45 bg-emerald-500/[0.07]'
                            : isFalsified
                              ? 'border-rose-500/35 bg-rose-500/[0.05]'
                              : 'border-amber-500/35 bg-amber-500/[0.05]'
                        }`}
                      >
                        <div className="flex flex-wrap items-start justify-between gap-3">
                          <div>
                            <div className="flex flex-wrap items-center gap-2">
                              <span
                                className={`border px-1.5 py-0.5 font-mono text-[10px] ${kindMeta.badgeClass}`}
                              >
                                {kindMeta.label}
                              </span>
                              <span className="text-xs font-semibold text-slate-100">
                                {bt.hypothesis.sourceTitle}
                              </span>
                              <span className="text-[11px] text-slate-400">
                                {bt.hypothesis.edition}
                              </span>
                            </div>
                            <p className="mt-1 text-[11px] text-slate-300">
                              {bt.hypothesis.rationale}
                            </p>
                            {bt.hypothesis.changedAnchorNotes.length > 0 && (
                              <div className="mt-1 font-mono text-[10px] text-violet-300">
                                锚点修正：{bt.hypothesis.changedAnchorNotes.join(' · ')}
                              </div>
                            )}
                          </div>

                          <div className="flex items-center gap-3 shrink-0">
                            <div className="text-right font-mono text-[11px] tabular-nums">
                              <div
                                className={
                                  isConfirmed
                                    ? 'font-semibold text-emerald-300'
                                    : isFalsified
                                      ? 'font-semibold text-rose-300'
                                      : 'font-semibold text-amber-300'
                                }
                              >
                                全片一致 {bt.confirmedSlots}/{bt.evaluatedSlots} (
                                {(bt.passageAgreementRate * 100).toFixed(0)}%)
                              </div>
                              <div className="text-[10px] text-slate-400">
                                冲突 {bt.falsifiedSlots} 位 · 整段分{' '}
                                {(bt.passageScore * 100).toFixed(1)}
                              </div>
                            </div>
                            <button
                              type="button"
                              onClick={() => handleAdoptReattributedPassage(bt)}
                              className="border border-emerald-500/50 bg-emerald-500/15 px-2.5 py-1.5 text-[11px] font-medium text-emerald-200 transition-colors hover:bg-emerald-500/25 whitespace-nowrap"
                            >
                              采纳整段归因（目标位「{bt.hypothesis.targetChar}」）
                            </button>
                          </div>
                        </div>

                        {/* Live 16-Slot Fragment 3D Back-Test Strip */}
                        <div className="mt-2.5 grid grid-cols-8 gap-1 sm:grid-cols-16">
                          {bt.slotAudits.map((sa) => (
                            <div
                              key={sa.glyphId}
                              title={`${sa.glyphId}: 「${sa.proposedChar}」 · ${sa.verdict} · 召回 ${(sa.residueRecall * 100).toFixed(0)}% / 冲突 ${(sa.intactConflict * 100).toFixed(0)}%`}
                              className={`border px-1 py-1 text-center font-['Noto_Serif_SC',serif] text-xs ${
                                sa.verdict === 'supported_partial_residue'
                                  ? 'border-emerald-500/40 bg-emerald-500/15 text-emerald-200'
                                  : sa.verdict === 'rejected_intact_conflict'
                                    ? 'border-rose-500/55 bg-rose-500/20 text-rose-200'
                                    : sa.verdict === 'weak_partial_match'
                                      ? 'border-amber-500/45 bg-amber-500/15 text-amber-200'
                                      : 'border-slate-600/40 bg-slate-700/20 text-slate-400'
                              } ${sa.isTargetSlot ? 'ring-1 ring-[#d99b43]' : ''}`}
                            >
                              <div>{sa.proposedChar}</div>
                              <div className="font-mono text-[9px] opacity-80">
                                {sa.verdict === 'supported_partial_residue'
                                  ? '✓'
                                  : sa.verdict === 'rejected_intact_conflict'
                                    ? '✕'
                                    : sa.verdict === 'weak_partial_match'
                                      ? '~'
                                      : '·'}
                              </div>
                            </div>
                          ))}
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}

              {reattribLinks.length > 0 && (
                <div className="mt-2.5 flex flex-wrap gap-2">
                  {reattribLinks.map((link, idx) => (
                    <a
                      key={`${link.uri}-${idx}`}
                      href={link.uri}
                      target="_blank"
                      rel="noreferrer"
                      className="inline-flex items-center gap-1 border border-emerald-500/30 bg-emerald-500/10 px-2 py-1 text-[10px] text-emerald-200 hover:border-emerald-400"
                    >
                      <span className="max-w-[220px] truncate">{link.title}</span>
                      <ExternalLink className="h-3 w-3 shrink-0" />
                    </a>
                  ))}
                </div>
              )}
            </div>
          )}
        </section>

        {/* Main 2-Column Workbench */}
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
          {/* LEFT 7 COLS */}
          <div className="space-y-4 lg:col-span-7">
            {/* Slot Switcher */}
            <div className="border border-white/[0.08] bg-[#141920] p-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <div className="text-[11px] uppercase tracking-wider text-slate-400">
                    选择半字磨蚀待验证字位（或切到「磨蚀无字对照」验证诚实弃权）
                  </div>
                  <div className="mt-2 flex flex-wrap gap-2">
                    {targetSlots.map((slot) => {
                      const isSelected = slot.id === activeSlot?.id;
                      const sideLabel =
                        slot.halfAbrasion === 'right_half'
                          ? '右半磨平 · 留左「弓」'
                          : slot.halfAbrasion === 'bottom_half'
                            ? '下半磨平 · 留上「艹」'
                            : slot.condition === 'abraded_blank'
                              ? '整字磨平（0.00mm 弃权测试）'
                              : '风化浅刻槽位';
                      return (
                        <button
                          key={slot.id}
                          type="button"
                          onClick={() => setSelectedSlotId(slot.id)}
                          className={`border px-3 py-1.5 text-left text-xs transition-colors ${
                            isSelected
                              ? 'border-[#d99b43] bg-[#d99b43]/15 text-slate-100'
                              : 'border-white/[0.08] bg-[#0f1319] text-slate-400 hover:border-white/20 hover:text-slate-200'
                          }`}
                        >
                          <div className="flex items-center gap-2">
                            <span className="font-mono text-[11px] text-[#d99b43]">{slot.id}</span>
                            <span className="font-medium">
                              {slot.contextTemplate ? slot.contextTemplate.slice(-4) : `槽位 ${slot.id}`}
                            </span>
                          </div>
                          <div className="mt-0.5 text-[10px] text-slate-400">{sideLabel}</div>
                        </button>
                      );
                    })}
                  </div>
                </div>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => setShowDiffRoi((v) => !v)}
                    className={`border px-2.5 py-1.5 text-[11px] transition-colors ${
                      showDiffRoi
                        ? 'border-sky-500/50 bg-sky-500/15 text-sky-300'
                        : 'border-white/15 bg-white/[0.04] text-slate-400'
                    }`}
                  >
                    {showDiffRoi ? '已显示差集 ROI 框' : '显示差集 ROI 框'}
                  </button>
                  {activeSlot && (
                    <button
                      type="button"
                      onClick={() => onFocusGlyphIn3D(activeSlot)}
                      className="border border-white/15 bg-white/[0.04] px-3 py-1.5 text-xs text-slate-200 transition-colors hover:border-[#d99b43]/50 hover:text-[#f0c070]"
                    >
                      三维视口定位
                    </button>
                  )}
                </div>
              </div>
            </div>

            {/* 3 Synchronized Canvases */}
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
              <div className="border border-white/[0.08] bg-[#141920] p-3">
                <div className="flex items-center justify-between text-xs font-medium text-slate-200">
                  <span>① 原网格局部浮雕</span>
                  <span className="font-mono text-[10px] text-slate-500">relief_local</span>
                </div>
                <div className="mt-2 aspect-square overflow-hidden border border-white/10 bg-[#0b0e12]">
                  <canvas
                    ref={reliefCanvasRef}
                    className="h-full w-full object-contain [image-rendering:pixelated]"
                  />
                </div>
                <p className="mt-2 text-[11px] leading-relaxed text-slate-400">
                  真实减材 3D 表面采样：留存侧可见亚毫米凿痕凹槽，磨蚀侧石皮下凹光滑无字。
                </p>
              </div>

              <div className="border border-white/[0.08] bg-[#141920] p-3">
                <div className="flex items-center justify-between text-xs font-medium text-slate-200">
                  <span>② 四区切分 + 护边带</span>
                  <span className="font-mono text-[10px] text-slate-500">partition v3</span>
                </div>
                <div className="mt-2 aspect-square overflow-hidden border border-white/10 bg-[#0b0e12]">
                  <canvas
                    ref={zonesCanvasRef}
                    className="h-full w-full object-contain [image-rendering:pixelated]"
                  />
                </div>
                <div className="mt-2 space-y-1 text-[10px] text-slate-400">
                  <div className="flex items-center gap-1.5">
                    <span className="h-2 w-2 bg-[#e0a244]" />
                    <span>琥珀金：去点蚀后 3D 残笔刻痕</span>
                  </div>
                  <div className="flex items-center gap-1.5">
                    <span className="h-2 w-2 bg-[#1a2028] ring-1 ring-white/25" />
                    <span>深石板：完好光滑石面（证伪依据）</span>
                  </div>
                  <div className="flex items-center gap-1.5">
                    <span className="h-2 w-2 bg-[#38626c]" />
                    <span>暗青灰：2px 剥蚀护边带 / 不可观测区</span>
                  </div>
                </div>
              </div>

              <div className="border border-white/[0.08] bg-[#141920] p-3">
                <div className="flex items-center justify-between text-xs font-medium text-slate-200">
                  <span>③ 候选「{activeVerification?.item.char ?? '?'}」回碑反证</span>
                  <span className="font-mono text-[10px] text-[#d99b43]">v3 overlay</span>
                </div>
                <div className="mt-2 aspect-square overflow-hidden border border-white/10 bg-[#0b0e12]">
                  <canvas
                    ref={overlayCanvasRef}
                    className="h-full w-full object-contain [image-rendering:pixelated]"
                  />
                </div>
                <div className="mt-2 space-y-1 text-[10px] text-slate-400">
                  <div className="flex items-center gap-1.5">
                    <span className="h-2 w-2 bg-[#22c580]" />
                    <span>翡翠绿：笔画命中 3D 残笔</span>
                  </div>
                  <div className="flex items-center gap-1.5">
                    <span className="h-2 w-2 bg-[#f43f5e]" />
                    <span>亮红：冲突完好石面 → 推翻整段出处</span>
                  </div>
                  <div className="flex items-center gap-1.5">
                    <span className="h-2 w-2 border border-dashed border-sky-400" />
                    <span>天蓝虚框：Top-2 差集二轮补拍 ROI</span>
                  </div>
                </div>
              </div>
            </div>

            {/* Active Candidate Quantitative Verdict */}
            {activeVerification && vMeta && (
              <div className={`border p-4 ${vMeta.border}`}>
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div className="flex items-center gap-2.5">
                    <div className="flex h-11 w-11 items-center justify-center border border-white/15 bg-[#0e1115] font-['Noto_Serif_SC',serif] text-2xl font-bold text-slate-100">
                      {activeVerification.item.char}
                    </div>
                    <div>
                      <div className={`flex items-center gap-1.5 text-sm font-semibold ${vMeta.color}`}>
                        <vMeta.Icon className="h-4 w-4" />
                        <span>{vMeta.label}</span>
                      </div>
                      <p className="mt-0.5 text-xs text-slate-300">{activeVerification.result.note}</p>
                    </div>
                  </div>
                  <div className="text-right font-mono">
                    <div className="text-[10px] uppercase tracking-wider text-slate-400">
                      v3 综合分 · {activeVerification.result.bestScale.toFixed(2)}×
                    </div>
                    <div className="text-xl font-semibold tabular-nums text-slate-100">
                      {(activeVerification.result.compositeScore * 100).toFixed(1)}
                    </div>
                  </div>
                </div>

                {/* 5 Metric Bars */}
                <div className="mt-4 grid grid-cols-2 gap-2.5 sm:grid-cols-5">
                  {[
                    {
                      label: '残笔召回',
                      val: activeVerification.result.residueRecall,
                      barClass: 'bg-emerald-400',
                    },
                    {
                      label: '笔画精度',
                      val: activeVerification.result.strokePrecision,
                      barClass: 'bg-sky-400',
                    },
                    {
                      label: '3D 脊线对齐',
                      val: activeVerification.result.ridgeAlignment,
                      barClass: 'bg-violet-400',
                    },
                    {
                      label: '完好石面冲突',
                      val: activeVerification.result.intactConflict,
                      barClass:
                        activeVerification.result.intactConflict > 0.32
                          ? 'bg-rose-500'
                          : 'bg-amber-400',
                    },
                    {
                      label: '磨蚀不可观测',
                      val: activeVerification.result.abradedFraction,
                      barClass: 'bg-slate-400',
                    },
                  ].map((m) => (
                    <div key={m.label} className="bg-[#0e1115]/80 p-2">
                      <div className="flex items-center justify-between text-[10px] text-slate-400">
                        <span>{m.label}</span>
                        <span className="font-mono font-medium tabular-nums text-slate-100">
                          {(m.val * 100).toFixed(0)}%
                        </span>
                      </div>
                      <div className="mt-1.5 h-1.5 w-full overflow-hidden bg-white/10">
                        <div
                          className={`h-full ${m.barClass}`}
                          style={{ width: `${Math.min(100, Math.round(m.val * 100))}%` }}
                        />
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>

          {/* RIGHT 5 COLS */}
          <div className="space-y-4 lg:col-span-5">
            {/* Step 2 Retrieval Controls */}
            <div className="border border-white/[0.08] bg-[#141920] p-4">
              <div className="flex items-center justify-between">
                <div className="text-xs font-semibold text-slate-100">
                  初轮文献知识库 / Gemini 联网检索
                </div>
                <span className="font-mono text-[10px] text-slate-500">
                  anchor: {contextTemplate}
                </span>
              </div>

              <div className="mt-3 grid grid-cols-1 gap-2 sm:grid-cols-2">
                <button
                  type="button"
                  disabled={loadingMode !== null}
                  onClick={handleLocalCorpusLookup}
                  className="flex items-center justify-center gap-2 border border-white/15 bg-[#19202a] px-3 py-2 text-xs font-medium text-slate-100 transition-colors hover:border-[#d99b43]/60 hover:bg-[#1e2632] disabled:opacity-50"
                >
                  {loadingMode === 'corpus' ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin text-[#d99b43]" />
                  ) : (
                    <BookOpen className="h-3.5 w-3.5 text-[#d99b43]" />
                  )}
                  本地受控典籍库检索
                </button>
                <button
                  type="button"
                  disabled={loadingMode !== null}
                  onClick={handleGeminiWebSearch}
                  className="flex items-center justify-center gap-2 border border-[#d99b43]/50 bg-[#d99b43]/15 px-3 py-2 text-xs font-medium text-[#f5ca82] transition-colors hover:bg-[#d99b43]/25 disabled:opacity-50"
                >
                  {loadingMode === 'gemini' ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <Globe className="h-3.5 w-3.5" />
                  )}
                  Gemini 联网检索 (Search)
                </button>
              </div>

              <p className="mt-2.5 text-[11px] leading-relaxed text-slate-400">
                <span className="mr-1.5 font-mono text-[10px] text-slate-500">
                  [{retrievalProvider}]
                </span>
                {retrievalSummary}
              </p>

              {apiError && (
                <div className="mt-2.5 border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">
                  {apiError}
                </div>
              )}

              {groundingLinks.length > 0 && (
                <div className="mt-3 border border-emerald-500/25 bg-emerald-500/[0.06] p-2.5">
                  <div className="flex items-center gap-1.5 text-[11px] font-medium text-emerald-300">
                    <Sparkles className="h-3.5 w-3.5" />
                    Google Search 实时文献溯源链接
                  </div>
                  <div className="mt-1.5 space-y-1">
                    {groundingLinks.map((link, idx) => (
                      <a
                        key={`${link.uri}-${idx}`}
                        href={link.uri}
                        target="_blank"
                        rel="noreferrer"
                        className="flex items-center justify-between gap-2 bg-[#0e1115]/70 px-2 py-1 text-[11px] text-slate-300 hover:text-[#f0c070]"
                      >
                        <span className="truncate">{link.title}</span>
                        <ExternalLink className="h-3 w-3 shrink-0 text-slate-500" />
                      </a>
                    ))}
                  </div>
                </div>
              )}

              {corpusDocs.length > 0 && (
                <div className="mt-3 space-y-1.5">
                  {corpusDocs.slice(0, 2).map((doc) => (
                    <div
                      key={doc.id}
                      className="border border-white/[0.06] bg-[#0f1319] p-2 text-[11px]"
                    >
                      <div className="flex items-center justify-between text-slate-200">
                        <span className="font-medium">{doc.title}</span>
                        <span className="font-mono text-[10px] text-[#d99b43]">
                          命中：{doc.matchedChar ?? '—'} · score {doc.score}
                        </span>
                      </div>
                      <div className="mt-0.5 font-['Noto_Serif_SC',serif] text-xs text-slate-300">
                        …{doc.snippet}…
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>

            {/* Candidate Scoreboard */}
            <div className="border border-white/[0.08] bg-[#141920] p-4">
              <div className="flex items-center justify-between">
                <div className="text-xs font-semibold text-slate-100">
                  候选字 3D 原网格反证对比表
                </div>
                <span className="text-[11px] text-slate-500">点击切换四色叠加图</span>
              </div>

              <div className="mt-3 space-y-2">
                {verifications.map(({ item, result }) => {
                  const isSel = activeVerification?.item.char === item.char;
                  const meta = verdictMeta(result.verdict);
                  return (
                    <button
                      key={item.char}
                      type="button"
                      onClick={() => setSelectedChar(item.char)}
                      className={`w-full border p-2.5 text-left transition-colors ${
                        isSel
                          ? 'border-[#d99b43] bg-[#1c232e]'
                          : 'border-white/[0.07] bg-[#10141b] hover:border-white/20'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <div className="flex items-center gap-2.5">
                          <span className="flex h-8 w-8 shrink-0 items-center justify-center border border-white/10 bg-[#0b0e12] font-['Noto_Serif_SC',serif] text-lg font-bold text-slate-100">
                            {item.char}
                          </span>
                          <div>
                            <div className="flex items-center gap-2">
                              <span className={`text-xs font-medium ${meta.color}`}>
                                {meta.label}
                              </span>
                              <span className="font-mono text-[10px] text-slate-500">
                                {result.bestScale.toFixed(2)}× · 脊线 {(result.ridgeAlignment * 100).toFixed(0)}%
                              </span>
                            </div>
                            <div className="mt-0.5 line-clamp-1 text-[11px] text-slate-400">
                              {item.rationale}
                            </div>
                          </div>
                        </div>
                        <div className="shrink-0 text-right font-mono text-[11px] tabular-nums">
                          <div className="text-emerald-300">
                            召回 {(result.residueRecall * 100).toFixed(0)}%
                          </div>
                          <div
                            className={
                              result.intactConflict > 0.32 ? 'text-rose-400' : 'text-slate-400'
                            }
                          >
                            冲突 {(result.intactConflict * 100).toFixed(0)}%
                          </div>
                        </div>
                      </div>
                    </button>
                  );
                })}
              </div>

              <div className="mt-3.5 border-t border-white/[0.08] pt-3">
                <div className="flex gap-2">
                  <input
                    type="text"
                    maxLength={2}
                    value={customChar}
                    onChange={(e) => setCustomChar(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter') handleAddCustomChar();
                    }}
                    placeholder="输入任意汉字测试 3D 物理反证（如：引、弦、仄、澤）"
                    className="w-full border border-white/15 bg-[#0c0f14] px-3 py-1.5 text-xs text-slate-100 placeholder:text-slate-600 focus:border-[#d99b43] focus:outline-none"
                  />
                  <button
                    type="button"
                    onClick={handleAddCustomChar}
                    className="flex shrink-0 items-center gap-1 border border-[#d99b43]/50 bg-[#d99b43]/15 px-3 py-1.5 text-xs font-medium text-[#f2c376] hover:bg-[#d99b43]/25"
                  >
                    <Plus className="h-3.5 w-3.5" />
                    回碑验证
                  </button>
                </div>
              </div>
            </div>
          </div>
        </div>

        {/* 6 Exemplar Multi-Round Trajectories Showcase Strip */}
        <div className="border border-white/[0.08] bg-[#141920] p-4">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.07] pb-3">
            <div>
              <div className="text-[11px] font-mono uppercase tracking-[0.14em] text-[#d99b43]">
                6 Exemplar Multi-Round Agent Trajectories (Interactive 3D Replay)
              </div>
              <h2 className="mt-0.5 text-sm font-semibold text-slate-100">
                六条典型多轮闭环示例轨迹（含整段来源归因重查 T3 / 残片误归纠偏 T6）
              </h2>
            </div>
            <span className="text-[11px] text-slate-500">
              单峰互证 · 二轮掠射补拍 · 整段版本重归因 · 裂纹解耦 · 诚实弃权 · 跨碑误归纠偏
            </span>
          </div>

          <div className="mt-3.5 grid grid-cols-1 gap-3 md:grid-cols-2 lg:grid-cols-3">
            {EXEMPLAR_TRAJECTORIES.map((traj) => (
              <div
                key={traj.id}
                className="flex flex-col justify-between border border-white/[0.08] bg-[#0f1319] p-3 transition-colors hover:border-[#d99b43]/50"
              >
                <div>
                  <div className="flex items-center justify-between gap-1.5">
                    <span className="font-mono text-xs font-bold text-[#e6b364]">{traj.code}</span>
                    <span className="font-mono text-[10px] text-slate-400">{traj.branchTag}</span>
                  </div>
                  <div className="mt-1.5 text-xs font-semibold leading-snug text-slate-100">
                    {traj.shortLabel}
                  </div>
                  <div className="mt-1 font-mono text-[10px] text-slate-500">
                    {traj.contextTemplate} · {traj.steps.length} 步
                  </div>
                  <p className="mt-1.5 text-[11px] leading-relaxed text-slate-400">
                    {traj.summary}
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => onLaunchTrajectory(traj)}
                  className="mt-3 flex w-full items-center justify-center gap-1.5 border border-[#d99b43]/40 bg-[#d99b43]/12 py-1.5 text-[11px] font-medium text-[#f2c376] transition-colors hover:bg-[#d99b43]/25"
                >
                  <Play className="h-3 w-3 fill-current" />
                  <span>三维回放此轨迹</span>
                  <ArrowRight className="h-3 w-3" />
                </button>
              </div>
            ))}
          </div>

          <div className="mt-3 flex items-center gap-2 text-[11px] text-slate-400">
            <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-[#d99b43]" />
            <span>
              也可以随时切到顶部「有界循环」页签，在 3D 视口右侧栏一键切换 T1–T6 轨迹并逐步审查每步的视角、光照、聚焦框与三角面绑定哈希。
            </span>
          </div>
        </div>
      </div>
    </div>
  );
}
