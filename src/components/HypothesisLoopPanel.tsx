import { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowRight,
  BookOpen,
  ExternalLink,
  GitBranch,
  Globe,
  Loader2,
  Play,
  Plus,
  RefreshCw,
  RotateCcw,
  ShieldAlert,
  ShieldCheck,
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

const DEFAULT_CANDIDATES_BY_KEY: Record<string, RetrievedCandidateItem[]> = {
  'half_abraded_loop:g_00016': [
    {
      char: '張',
      role: 'primary_corpus',
      rationale: '《千字文》「辰宿列張」正字；左部「弓」对应留存三维残痕，右部「長」落入物理磨蚀区。',
      sourceTitle: '智永真草千字文（关中本）',
    },
    {
      char: '弘',
      role: 'variant_or_radical',
      rationale: '同「弓」部形近对照：右部「厶」体量较窄，测试左半「弓」比例与中缝差集补拍。',
      sourceTitle: '同偏旁形近对照',
    },
    {
      char: '強',
      role: 'variant_or_radical',
      rationale: '同「弓」部高频对照：左「弓」偏窄且中缝结构与原碑残笔存在偏差。',
      sourceTitle: '同偏旁形近对照',
    },
    {
      char: '馳',
      role: 'distractor_control',
      rationale: '反证对照字（左「馬」非「弓」）：检验完好光滑石面是否直接证伪并触发整段来源重查。',
      sourceTitle: '误归因对照假说',
    },
  ],
  'half_abraded_loop:g_00008': [
    {
      char: '荒',
      role: 'primary_corpus',
      rationale: '《千字文》「宇宙洪荒」正字；上部「艹」与留存三维残笔吻合，下部「巟」落入磨蚀区。',
      sourceTitle: '智永真草千字文（关中本）',
    },
    {
      char: '茫',
      role: 'variant_or_radical',
      rationale: '同「艹」字头形近对照：上部结构接近，检验落点与宽幅分差。',
      sourceTitle: '同偏旁形近对照',
    },
    {
      char: '草',
      role: 'variant_or_radical',
      rationale: '同「艹」字头对照：中段「日」上缘延伸入上半完好光滑石面，产生冲突。',
      sourceTitle: '同偏旁形近对照',
    },
    {
      char: '流',
      role: 'distractor_control',
      rationale: '反证对照字（无「艹」字头）：上半笔画与完好光滑石面冲突，触发整段归因重查。',
      sourceTitle: '误归因对照假说',
    },
  ],
  'severe_compound_damage:g_00012': [
    {
      char: '初',
      role: 'primary_corpus',
      rationale: '《兰亭序》「暮春之初」正字；上部「衤」「刀」起笔吻合留存残痕，下部被阶梯起皮剥落截断。',
      sourceTitle: '兰亭序（定武刻本系）',
    },
    {
      char: '制',
      role: 'variant_or_radical',
      rationale: '形近对照字：上部竖横分布较密，检验起皮盆地上缘完好石面的冲突率。',
      sourceTitle: '形近对照',
    },
    {
      char: '時',
      role: 'distractor_control',
      rationale: '文意相近但字形不符（左「日」非「衤」）：用于验证完好石面物理证伪。',
      sourceTitle: '误归因对照假说',
    },
  ],
  'severe_compound_damage:g_00016': [
    {
      char: '陰',
      role: 'primary_corpus',
      rationale: '《兰亭序》「會于山陰」正字；左部「阝」与留存三维刻痕吻合，右半落入右下裂带剥蚀区。',
      sourceTitle: '兰亭序（定武刻本系）',
    },
    {
      char: '陽',
      role: 'variant_or_radical',
      rationale: '同「阝」旁形近对照：左部接近但右上部横折延伸入未剥蚀边缘，检验差集区分度。',
      sourceTitle: '同偏旁形近对照',
    },
    {
      char: '水',
      role: 'distractor_control',
      rationale: '反证对照字（无「阝」旁）：与左半完好石面及既有刻槽不吻合，应被物理证伪。',
      sourceTitle: '误归因对照假说',
    },
  ],
};

const REATTRIB_KIND_LABEL: Record<
  ReattributionHypothesisKind,
  { label: string; colorClass: string }
> = {
  different_source_text: {
    label: '轴 ① · 换碑或换篇',
    colorClass: 'text-[#e9c080]',
  },
  alternate_edition_recension: {
    label: '轴 ② · 换版本或写本系',
    colorClass: 'text-[#9fc2df]',
  },
  anchor_misread_correction: {
    label: '轴 ③ · 复核弱锚点误读',
    colorClass: 'text-[#c4b5df]',
  },
};

function verdictMeta(verdict: HypothesisVerificationResult['verdict']) {
  switch (verdict) {
    case 'supported_partial_residue':
      return {
        label: '三维残笔互证通过',
        color: 'text-[#7ec7a0]',
        border: 'border-[#5ea680]/35 bg-[#5ea680]/8',
        Icon: ShieldCheck,
      };
    case 'weak_partial_match':
      return {
        label: '弱兼容 · 建议二轮补拍',
        color: 'text-[#e9c080]',
        border: 'border-[#c8924a]/35 bg-[#c8924a]/8',
        Icon: AlertTriangle,
      };
    case 'rejected_intact_conflict':
      return {
        label: '完好石面证伪 · 触发整段重查',
        color: 'text-[#df8f86]',
        border: 'border-[#c96256]/40 bg-[#c96256]/8',
        Icon: ShieldAlert,
      };
    case 'inconclusive_over_abraded':
      return {
        label: '磨蚀过重 · 保持弃权',
        color: 'text-[#b8b0a3]',
        border: 'border-[#ece7de]/18 bg-[#1d1b18]',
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
    DEFAULT_CANDIDATES_BY_KEY['half_abraded_loop:g_00016'],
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
    '默认载入当前半残槽位的文献候选队列；可点击「模拟残片误归出处」测试完好石面证伪后的整段来源重查与 16 字位联合回测。',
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
              ? `初轮误归《${activeBenchmarkSpec.initialMisattributedSource ?? '错误出处'}》推出「${ch}」，正接受原碑三维完好石面核验。`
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
          edition: '跨碑误归对照（由三维全片回测检验）',
          reattributionKind: 'different_source_text',
          revisedPassage: activeBenchmarkSpec.initialMisattributedPassage16,
          targetChar: activeBenchmarkSpec.candidates[0] ?? '',
          changedAnchorNotes: [activeBenchmarkSpec.calibrationNote],
          rationale: activeBenchmarkSpec.visibleRadicalHint,
        });
        setRetrievalProvider('simulated_misattribution');
        setRetrievalSummary(
          `已载入 ${activeBenchmarkSpec.id} · ${activeBenchmarkSpec.name}：点击下方「本地多碑与多版本整段重查」可执行跨碑重查与 16 字位三维回测。`,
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

    const key = `${scenarioId}:${activeSlot.id}`;
    const preset = DEFAULT_CANDIDATES_BY_KEY[key] ?? [
      {
        char: activeSlot.trueChar || '收',
        role: 'primary_corpus',
        rationale: '当前字位基准候选字。',
        sourceTitle: '当前碑刻录文',
      },
      {
        char: '馳',
        role: 'distractor_control',
        rationale: '反证对照字：用于检验完好石面冲突门控。',
        sourceTitle: '反证对照',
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

  const verifications = useMemo(() => {
    if (!activeSlot) return [];
    return candidates.map((item) => ({
      item,
      result: verifyCandidateOnSteleField(field, activeSlot, item.char, 96, 'v4'),
    }));
  }, [field, activeSlot, candidates]);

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
    const isLanting = scenarioId === 'severe_compound_damage';
    const wrongChar = isLanting ? '時' : activeSlot?.id === 'g_00008' ? '流' : '馳';
    const wrongSource = isLanting
      ? '《唐代纪游残碑·误归他篇》初轮误配出处'
      : activeSlot?.id === 'g_00008'
        ? '《周易·丰卦》并出句误归（错按「天地盈虚」系谱对齐）'
        : '《唐代天文残碑·误归他篇》初轮误配出处';
    const wrongPassage = isLanting
      ? '永和九年歲在癸丑暮春之時會于山陽'
      : activeSlot?.id === 'g_00008'
        ? '日中則昃月盈則流天地盈虛與時消息'
        : '日中則昃月盈則食日月盈昃辰宿列馳';

    setCandidates([
      {
        char: wrongChar,
        role: 'distractor_control',
        rationale: `初轮检索仅凭局部残片误归至 ${wrongSource}，推出该槽位为「${wrongChar}」，正送回原碑三维石面核验。`,
        sourceTitle: wrongSource,
      },
    ]);
    setSelectedChar(wrongChar);
    setCurrentSourceTitle(wrongSource);
    setSimulatedWrongPassage({
      id: 'wrong_initial_source',
      sourceTitle: wrongSource,
      edition: '初轮错误归因假设（由三维全片回测检验）',
      reattributionKind: 'different_source_text',
      revisedPassage: wrongPassage,
      targetChar: wrongChar,
      changedAnchorNotes: ['初轮短残片误匹配他篇典籍'],
      rationale: '展示单槽位冲突如何暴露整段文献出处归因偏差。',
    });
    setRetrievalProvider('simulated_misattribution');
    setRetrievalSummary(
      `已注入短残片误归场景：${wrongSource} 推出「${wrongChar}」，在三维完好光滑石面上发生物理冲突。决策门已拒绝单字修补，切入分支 C 整段来源归因重查。`,
    );
    setReattribDiagnosis(null);
    setReattribHypotheses([]);
    setReattribLinks([]);
    setApiError(null);
  };

  const handleResetDefaultCandidates = () => {
    if (!activeSlot) return;
    const key = `${scenarioId}:${activeSlot.id}`;
    const preset = DEFAULT_CANDIDATES_BY_KEY[key] ?? DEFAULT_CANDIDATES_BY_KEY['half_abraded_loop:g_00016'];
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
        `本地受控典籍库命中 ${(data.documents ?? []).length} 份碑刻文献（来源权威度标记为非信任外部文本），已自动投影回三维原网格完成各向异性与脊线反证。`,
      );
      if (Array.isArray(data.candidates) && data.candidates.length > 0) {
        setCurrentSourceTitle(data.candidates[0].sourceTitle || currentSourceTitle);
        const merged: RetrievedCandidateItem[] = [...data.candidates];
        const fallback = DEFAULT_CANDIDATES_BY_KEY[`${scenarioId}:${activeSlot.id}`] ?? [];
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
        '当前处于纯离线单文件模式，无后端代理；请使用左侧本地受控典籍库检索，或在服务端运行后启用联网检索。',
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
          `联网检索召回 ${(data.candidates ?? []).length} 个候选字，并已自动投影回原三维碑面完成物理反证。`,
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
          '当前为离线单文件模式，联网检索接口需要后端服务；请使用本地多碑与多版本整段重查。',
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
        rationale: `整段重归因采纳《${hyp.sourceTitle}》：全片 ${bt.confirmedSlots}/${bt.evaluatedSlots} 槽位三维回测一致（${(bt.passageAgreementRate * 100).toFixed(0)}%）。`,
        sourceTitle: hyp.sourceTitle,
      };
      return [adopted, ...filtered].slice(0, 5);
    });
    setSelectedChar(hyp.targetChar);
    setRetrievalSummary(
      `已切换整段文献归因至《${hyp.sourceTitle}》（全片三维一致率 ${(bt.passageAgreementRate * 100).toFixed(0)}%，目标位「${hyp.targetChar}」与上下文通过原碑核验）。`,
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
          rationale: '手动注入的单字假设：若在完好石面上发生冲突，决策门将提示升级为整段来源重查。',
          sourceTitle: '自定义证伪测试',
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

  const branchBannerStyle =
    loopDecision.action === 'commit_supported_hypothesis'
      ? 'border-[#5ea680]/35 bg-[#5ea680]/8 text-[#bce3ce]'
      : loopDecision.action === 'active_discriminating_resample'
        ? 'border-[#6b9ac0]/35 bg-[#6b9ac0]/8 text-[#c3dbee]'
        : loopDecision.action === 'reattribute_passage_source'
          ? 'border-[#c96256]/45 bg-[#c96256]/10 text-[#efc2bc]'
          : 'border-[#ece7de]/15 bg-[#1b1916] text-[#d5cec2]';

  const actionZhLabel =
    loopDecision.action === 'commit_supported_hypothesis'
      ? '分支 A · 单峰残笔互证入账'
      : loopDecision.action === 'active_discriminating_resample'
        ? '分支 B · 笔画差集主动重拍'
        : loopDecision.action === 'reattribute_passage_source'
          ? '分支 C · 整段文献来源重归因'
          : '分支 D · 过磨蚀诚实弃权';

  return (
    <div className="h-full overflow-y-auto bg-[#11100f] px-6 py-5">
      <div className="mx-auto max-w-[1440px] space-y-5">
        {/* Header */}
        <div className="flex flex-wrap items-end justify-between gap-4 border-b border-[#ece7de]/10 pb-4">
          <div>
            <div className="text-xs font-medium text-[#c8924a]">
              半字残笔回碑反证与整段归因重审工作台
            </div>
            <h1 className="mt-1 font-display text-xl font-semibold text-[#f4efe6]">
              残笔几何互证、差集主动补拍与跨碑整段重归因
            </h1>
            <p className="mt-1 max-w-4xl text-xs leading-relaxed text-[#a59d90]">
              当候选字在原碑完好光滑石面上出现物理冲突时，系统拒绝仅做单字修补，而是作废当前整段出处假设，沿
              <span className="text-[#e9c080]"> ① 换碑换篇、② 换版本写本系、③ 复核弱锚点误读 </span>
              三条路径重查整段文字来源，并将全部可观测字位同时投影回三维石面逐字校验。
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            {simulatedWrongPassage ? (
              <button
                type="button"
                onClick={handleResetDefaultCandidates}
                className="flex items-center gap-1.5 border border-[#ece7de]/16 bg-[#1f1c19] px-3 py-2 text-xs font-medium text-[#ece7de] transition-colors hover:border-[#ece7de]/30"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                恢复默认候选队列
              </button>
            ) : (
              <button
                type="button"
                onClick={handleSimulateWrongSourceAttribution}
                className="flex items-center gap-1.5 border border-[#c96256]/45 bg-[#c96256]/12 px-3.5 py-2 text-xs font-medium text-[#efc2bc] transition-colors hover:bg-[#c96256]/22"
              >
                <ShieldAlert className="h-3.5 w-3.5" />
                模拟残片误归出处
              </button>
            )}
            {!isHalfAbradedScenario && !activeBenchmarkSpec && (
              <button
                type="button"
                onClick={() => onSwitchScenario('half_abraded_loop')}
                className="flex items-center gap-2 border border-[#c8924a]/45 bg-[#c8924a]/14 px-3.5 py-2 text-xs font-medium text-[#f0cb90] transition-colors hover:bg-[#c8924a]/24"
              >
                <RefreshCw className="h-3.5 w-3.5" />
                切换至千字文半残碑
              </button>
            )}
          </div>
        </div>

        {/* 36-Stele Interactive Dataset Switcher Bar */}
        {onSelectSpecimen && (
          <div className="flex flex-wrap items-center justify-between gap-3 border border-[#ece7de]/10 bg-[#171513] px-4 py-3">
            <div className="flex flex-wrap items-center gap-2.5">
              <span className="text-xs font-medium text-[#d8a762] whitespace-nowrap">
                馆藏标定碑刻（36 通）：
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
                className="h-8 max-w-[360px] border border-[#ece7de]/14 bg-[#11100f] px-2.5 text-xs text-[#f0ebe2] focus:border-[#c8924a] focus:outline-none"
              >
                <option value="__default__">主样本 · 关中千字文双半残碑（張 / 荒）</option>
                {CALIBRATED_SPECIMENS_36.map((sp) => (
                  <option key={sp.id} value={sp.id}>
                    {sp.id} · [{sp.trackLabel}] {sp.name}
                  </option>
                ))}
              </select>
              <div className="flex flex-wrap items-center gap-1.5">
                {(['S25', 'S26', 'S28', 'S09', 'S23', 'S30'] as const).map((sid) => {
                  const sp = CALIBRATED_SPECIMENS_36.find((x) => x.id === sid);
                  if (!sp) return null;
                  const active = activeBenchmarkSpec?.id === sid;
                  const shortTag =
                    sid === 'S25'
                      ? 'S25 元谧实扫'
                      : sid === 'S26'
                        ? 'S26 秦峄山重归因'
                        : sid === 'S28'
                          ? 'S28 爨宝子重归因'
                          : sid === 'S09'
                            ? 'S09 敦煌异文'
                            : sid === 'S23'
                              ? 'S23 0.14mm始平公'
                              : 'S30 神策军碑';
                  return (
                    <button
                      key={sid}
                      type="button"
                      onClick={() => onSelectSpecimen(sp)}
                      className={`border px-2 py-1 text-[11px] font-medium transition-colors whitespace-nowrap ${
                        active
                          ? 'border-[#c8924a] bg-[#c8924a]/18 text-[#f0cb90]'
                          : 'border-[#ece7de]/10 bg-[#11100f] text-[#9b9387] hover:border-[#ece7de]/24 hover:text-[#ece7de]'
                      }`}
                    >
                      {shortTag}
                    </button>
                  );
                })}
              </div>
            </div>
            {activeBenchmarkSpec && (
              <div className="font-mono-tabular text-[10px] text-[#9b9387]">
                {activeBenchmarkSpec.provenance.museumOrSite} ·{' '}
                {activeBenchmarkSpec.provenance.carvingYear}
              </div>
            )}
          </div>
        )}

        {/* Live 4-Branch Decision Gate Banner */}
        <div className={`border px-4 py-3 ${branchBannerStyle}`}>
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-start gap-2.5">
              <GitBranch className="mt-0.5 h-4 w-4 shrink-0" />
              <div>
                <div className="text-xs font-semibold">
                  当前四分支决策门：{actionZhLabel}
                </div>
                <p className="mt-0.5 text-xs opacity-90">{loopDecision.summary}</p>
              </div>
            </div>
            <div className="flex flex-wrap items-center gap-4 font-mono-tabular text-[11px]">
              <span>
                整段出处: <strong className="font-sans font-medium">{currentSourceTitle}</strong>
              </span>
              <span>
                分差 Δ: <strong>{(loopDecision.margin * 100).toFixed(1)}pp</strong>
              </span>
              {loopDecision.recommendedLight && (
                <span>
                  二轮掠射光:{' '}
                  <strong>
                    方位 {loopDecision.recommendedLight.azimuthDeg}° / 仰角{' '}
                    {loopDecision.recommendedLight.elevationDeg}°
                  </strong>
                </span>
              )}
            </div>
          </div>
        </div>

        {/* Passage-Level Source Attribution Re-Evaluation Panel */}
        <section
          className={`border p-4 transition-colors ${
            hasAnyConflict
              ? 'border-[#c96256]/45 bg-[#1b1514]'
              : 'border-[#ece7de]/10 bg-[#171513]'
          }`}
        >
          <div className="flex flex-wrap items-start justify-between gap-4 border-b border-[#ece7de]/10 pb-3.5">
            <div>
              <div className="flex flex-wrap items-baseline gap-2.5">
                <span className="text-xs font-semibold text-[#f0ebe2]">
                  分支 C · 整段文献来源归因重查与全片三维联合回测
                </span>
                {hasAnyConflict && (
                  <span className="font-mono-tabular text-[11px] font-medium text-[#df8f86]">
                    当前已触发整段出处重审
                  </span>
                )}
              </div>
              <p className="mt-1 text-[11px] leading-relaxed text-[#a59d90]">
                全片实测观测序列（共 {field.glyphs.length} 位）：
                <span className="ml-1 font-glyph text-xs tracking-widest text-[#ece7de]">
                  {fragmentCtx.observedFragmentTemplate}
                </span>
                {fragmentCtx.softAnchorSlotIds.length > 0 && (
                  <span className="ml-2 font-mono-tabular text-[10px] text-[#e9c080]">
                    可复核弱锚点：{fragmentCtx.softAnchorSlotIds.join(', ')}
                  </span>
                )}
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                disabled={loadingMode !== null}
                onClick={() => handlePassageReattribution('corpus')}
                className="flex items-center gap-1.5 border border-[#c8924a]/45 bg-[#c8924a]/14 px-3 py-1.5 text-xs font-medium text-[#f0cb90] transition-colors hover:bg-[#c8924a]/24 disabled:opacity-50"
              >
                {loadingMode === 'reattrib_corpus' ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <BookOpen className="h-3.5 w-3.5" />
                )}
                本地多碑与多版本整段重查
              </button>
              <button
                type="button"
                disabled={loadingMode !== null}
                onClick={() => handlePassageReattribution('gemini')}
                className="flex items-center gap-1.5 border border-[#6b9ac0]/40 bg-[#6b9ac0]/12 px-3 py-1.5 text-xs font-medium text-[#c3dbee] transition-colors hover:bg-[#6b9ac0]/22 disabled:opacity-50"
              >
                {loadingMode === 'reattrib_gemini' ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Globe className="h-3.5 w-3.5" />
                )}
                联网整段来源考证
              </button>
            </div>
          </div>

          {/* 3 Re-Attribution Diagnostic Axes */}
          <div className="mt-3 grid grid-cols-1 gap-2.5 md:grid-cols-3">
            <div className="border border-[#ece7de]/8 bg-[#121110] p-2.5 text-[11px]">
              <div className="font-medium text-[#e9c080]">一、换碑或换篇重归因</div>
              <p className="mt-0.5 text-[#a59d90]">
                核查短残片是否因高频套语误配至另一通碑刻或典源并出句。
              </p>
            </div>
            <div className="border border-[#ece7de]/8 bg-[#121110] p-2.5 text-[11px]">
              <div className="font-medium text-[#9fc2df]">二、换版本或写本系统</div>
              <p className="mt-0.5 text-[#a59d90]">
                跳出单一通行本，切换至敦煌写本、北朝石刻俗字或唐碑异文系统重查全片。
              </p>
            </div>
            <div className="border border-[#ece7de]/8 bg-[#121110] p-2.5 text-[11px]">
              <div className="font-medium text-[#c4b5df]">三、复核风化弱锚点误读</div>
              <p className="mt-0.5 text-[#a59d90]">
                解除浅刻与半残邻字的硬锚点锁定，允许重查阶段推翻邻近误读并整体重对齐。
              </p>
            </div>
          </div>

          {/* Rejected Old Passage Full-Fragment 3D Audit */}
          {rejectedPassageBacktest && (
            <div className="mt-3 border border-[#c96256]/40 bg-[#c96256]/[0.07] p-3">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                <span className="font-semibold text-[#efc2bc]">
                  原假设整段出处已作废：{rejectedPassageBacktest.hypothesis.sourceTitle}
                </span>
                <span className="font-mono-tabular text-[11px] text-[#df8f86]">
                  全片三维一致 {rejectedPassageBacktest.confirmedSlots}/
                  {rejectedPassageBacktest.evaluatedSlots} · 冲突{' '}
                  {rejectedPassageBacktest.falsifiedSlots} 位
                </span>
              </div>
              <div className="mt-2 grid grid-cols-8 gap-1 sm:grid-cols-16">
                {rejectedPassageBacktest.slotAudits.map((sa) => (
                  <div
                    key={sa.glyphId}
                    title={`${sa.glyphId}: 「${sa.proposedChar}」 · 冲突 ${(sa.intactConflict * 100).toFixed(0)}%`}
                    className={`border px-1 py-1 text-center font-glyph text-xs ${
                      sa.verdict === 'supported_partial_residue'
                        ? 'border-[#5ea680]/40 bg-[#5ea680]/14 text-[#b7e2ca]'
                        : sa.verdict === 'rejected_intact_conflict'
                          ? 'border-[#c96256]/55 bg-[#c96256]/18 text-[#efc2bc]'
                          : 'border-[#ece7de]/12 bg-[#1c1a17] text-[#9b9387]'
                    } ${sa.isTargetSlot ? 'ring-1 ring-[#c8924a]' : ''}`}
                  >
                    <div>{sa.proposedChar}</div>
                    <div className="font-mono-tabular text-[9px] opacity-80">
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

          {/* Re-Attributed Competing Passage Hypotheses */}
          {reattribDiagnosis && (
            <div className="mt-3 border-t border-[#ece7de]/10 pt-3">
              <div className="text-xs text-[#d5cec2]">
                <span className="mr-1.5 font-mono-tabular text-[10px] text-[#c8924a]">
                  [{reattribProvider}]
                </span>
                {reattribDiagnosis}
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
                            ? 'border-[#5ea680]/40 bg-[#5ea680]/[0.07]'
                            : isFalsified
                              ? 'border-[#c96256]/35 bg-[#c96256]/[0.05]'
                              : 'border-[#c8924a]/35 bg-[#c8924a]/[0.05]'
                        }`}
                      >
                        <div className="flex flex-wrap items-start justify-between gap-3">
                          <div>
                            <div className="flex flex-wrap items-baseline gap-2">
                              <span className={`font-mono-tabular text-[11px] font-medium ${kindMeta.colorClass}`}>
                                {kindMeta.label}
                              </span>
                              <span className="text-xs font-semibold text-[#f0ebe2]">
                                {bt.hypothesis.sourceTitle}
                              </span>
                              <span className="text-[11px] text-[#9b9387]">
                                {bt.hypothesis.edition}
                              </span>
                            </div>
                            <p className="mt-1 text-[11px] text-[#cfc8bc]">
                              {bt.hypothesis.rationale}
                            </p>
                            {bt.hypothesis.changedAnchorNotes.length > 0 && (
                              <div className="mt-1 font-mono-tabular text-[10px] text-[#c4b5df]">
                                锚点修正：{bt.hypothesis.changedAnchorNotes.join(' · ')}
                              </div>
                            )}
                          </div>

                          <div className="flex items-center gap-3 shrink-0">
                            <div className="text-right font-mono-tabular text-[11px]">
                              <div
                                className={
                                  isConfirmed
                                    ? 'font-semibold text-[#7ec7a0]'
                                    : isFalsified
                                      ? 'font-semibold text-[#df8f86]'
                                      : 'font-semibold text-[#e9c080]'
                                }
                              >
                                全片一致 {bt.confirmedSlots}/{bt.evaluatedSlots} (
                                {(bt.passageAgreementRate * 100).toFixed(0)}%)
                              </div>
                              <div className="text-[10px] text-[#9b9387]">
                                冲突 {bt.falsifiedSlots} 位 · 整段分{' '}
                                {(bt.passageScore * 100).toFixed(1)}
                              </div>
                            </div>
                            <button
                              type="button"
                              onClick={() => handleAdoptReattributedPassage(bt)}
                              className="border border-[#5ea680]/45 bg-[#5ea680]/14 px-2.5 py-1.5 text-[11px] font-medium text-[#b7e2ca] transition-colors hover:bg-[#5ea680]/24 whitespace-nowrap"
                            >
                              采纳归因（目标位「{bt.hypothesis.targetChar}」）
                            </button>
                          </div>
                        </div>

                        <div className="mt-2.5 grid grid-cols-8 gap-1 sm:grid-cols-16">
                          {bt.slotAudits.map((sa) => (
                            <div
                              key={sa.glyphId}
                              title={`${sa.glyphId}: 「${sa.proposedChar}」 · 召回 ${(sa.residueRecall * 100).toFixed(0)}% / 冲突 ${(sa.intactConflict * 100).toFixed(0)}%`}
                              className={`border px-1 py-1 text-center font-glyph text-xs ${
                                sa.verdict === 'supported_partial_residue'
                                  ? 'border-[#5ea680]/40 bg-[#5ea680]/14 text-[#b7e2ca]'
                                  : sa.verdict === 'rejected_intact_conflict'
                                    ? 'border-[#c96256]/50 bg-[#c96256]/18 text-[#efc2bc]'
                                    : sa.verdict === 'weak_partial_match'
                                      ? 'border-[#c8924a]/45 bg-[#c8924a]/14 text-[#f0cb90]'
                                      : 'border-[#ece7de]/12 bg-[#1c1a17] text-[#9b9387]'
                              } ${sa.isTargetSlot ? 'ring-1 ring-[#c8924a]' : ''}`}
                            >
                              <div>{sa.proposedChar}</div>
                              <div className="font-mono-tabular text-[9px] opacity-80">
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
                      className="inline-flex items-center gap-1 border border-[#5ea680]/30 bg-[#5ea680]/10 px-2 py-1 text-[10px] text-[#b7e2ca] hover:border-[#5ea680]"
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
            <div className="border border-[#ece7de]/10 bg-[#171513] p-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <div className="text-xs text-[#9b9387]">
                    待核验半残或退化字位
                  </div>
                  <div className="mt-2 flex flex-wrap gap-2">
                    {targetSlots.map((slot) => {
                      const isSelected = slot.id === activeSlot?.id;
                      const sideLabel =
                        slot.visibleHint ??
                        (slot.halfAbrasion === 'right_half'
                          ? '右半磨平'
                          : slot.halfAbrasion === 'bottom_half'
                            ? '下半剥落'
                            : slot.condition === 'abraded_blank'
                              ? '整字磨平（0.00mm 弃权对照）'
                              : '风化浅刻槽位');
                      return (
                        <button
                          key={slot.id}
                          type="button"
                          onClick={() => setSelectedSlotId(slot.id)}
                          className={`border px-3 py-1.5 text-left text-xs transition-colors ${
                            isSelected
                              ? 'border-[#c8924a] bg-[#c8924a]/15 text-[#f4efe6]'
                              : 'border-[#ece7de]/10 bg-[#121110] text-[#9b9387] hover:border-[#ece7de]/22 hover:text-[#ece7de]'
                          }`}
                        >
                          <div className="flex items-center gap-2">
                            <span className="font-mono-tabular text-[11px] text-[#c8924a]">{slot.id}</span>
                            <span className="font-medium">
                              {slot.contextTemplate ? slot.contextTemplate.slice(-4) : `槽位 ${slot.id}`}
                            </span>
                          </div>
                          <div className="mt-0.5 text-[10px] text-[#9b9387]">{sideLabel}</div>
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
                        ? 'border-[#6b9ac0]/50 bg-[#6b9ac0]/14 text-[#b8d3e8]'
                        : 'border-[#ece7de]/14 bg-[#1c1a17] text-[#9b9387]'
                    }`}
                  >
                    {showDiffRoi ? '隐藏差集补拍框' : '显示差集补拍框'}
                  </button>
                  {activeSlot && (
                    <button
                      type="button"
                      onClick={() => onFocusGlyphIn3D(activeSlot)}
                      className="border border-[#ece7de]/14 bg-[#1c1a17] px-3 py-1.5 text-xs text-[#ece7de] transition-colors hover:border-[#c8924a]/50 hover:text-[#f0cb90]"
                    >
                      三维视口定位
                    </button>
                  )}
                </div>
              </div>
            </div>

            {/* 3 Synchronized Canvases */}
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
              <div className="border border-[#ece7de]/10 bg-[#171513] p-3">
                <div className="flex items-center justify-between text-xs font-medium text-[#ece7de]">
                  <span>一、原网格局部浮雕</span>
                  <span className="font-mono-tabular text-[10px] text-[#847c70]">去趋势采样</span>
                </div>
                <div className="mt-2 aspect-square overflow-hidden border border-[#ece7de]/10 bg-[#100f0e]">
                  <canvas
                    ref={reliefCanvasRef}
                    className="h-full w-full object-contain [image-rendering:pixelated]"
                  />
                </div>
                <p className="mt-2 text-[11px] leading-relaxed text-[#9b9387]">
                  原网格表面采样：留存侧可见亚毫米凿痕凹槽，磨蚀或起皮侧石皮下凹无刻痕。
                </p>
              </div>

              <div className="border border-[#ece7de]/10 bg-[#171513] p-3">
                <div className="flex items-center justify-between text-xs font-medium text-[#ece7de]">
                  <span>二、四区切分与护边带</span>
                  <span className="font-mono-tabular text-[10px] text-[#847c70]">抗噪分割</span>
                </div>
                <div className="mt-2 aspect-square overflow-hidden border border-[#ece7de]/10 bg-[#100f0e]">
                  <canvas
                    ref={zonesCanvasRef}
                    className="h-full w-full object-contain [image-rendering:pixelated]"
                  />
                </div>
                <div className="mt-2 space-y-1 text-[10px] text-[#9b9387]">
                  <div className="flex items-center gap-1.5">
                    <span className="h-2 w-2 bg-[#e0a244]" />
                    <span>琥珀：去点蚀后三维残笔刻痕</span>
                  </div>
                  <div className="flex items-center gap-1.5">
                    <span className="h-2 w-2 bg-[#1a2028] ring-1 ring-[#ece7de]/25" />
                    <span>深底：完好光滑石面（证伪区）</span>
                  </div>
                  <div className="flex items-center gap-1.5">
                    <span className="h-2 w-2 bg-[#38626c]" />
                    <span>青灰：2px 剥蚀护边带与不可观测区</span>
                  </div>
                </div>
              </div>

              <div className="border border-[#ece7de]/10 bg-[#171513] p-3">
                <div className="flex items-center justify-between text-xs font-medium text-[#ece7de]">
                  <span>三、候选「{activeVerification?.item.char ?? '?'}」回碑叠加</span>
                  <span className="font-mono-tabular text-[10px] text-[#c8924a]">四色反证</span>
                </div>
                <div className="mt-2 aspect-square overflow-hidden border border-[#ece7de]/10 bg-[#100f0e]">
                  <canvas
                    ref={overlayCanvasRef}
                    className="h-full w-full object-contain [image-rendering:pixelated]"
                  />
                </div>
                <div className="mt-2 space-y-1 text-[10px] text-[#9b9387]">
                  <div className="flex items-center gap-1.5">
                    <span className="h-2 w-2 bg-[#22c580]" />
                    <span>青绿：候选笔画命中三维残笔</span>
                  </div>
                  <div className="flex items-center gap-1.5">
                    <span className="h-2 w-2 bg-[#f43f5e]" />
                    <span>朱红：落入完好光滑石面构成冲突</span>
                  </div>
                  <div className="flex items-center gap-1.5">
                    <span className="h-2 w-2 border border-dashed border-[#6b9ac0]" />
                    <span>虚框：前列候选笔画差集补拍区</span>
                  </div>
                </div>
              </div>
            </div>

            {/* Active Candidate Quantitative Verdict */}
            {activeVerification && vMeta && (
              <div className={`border p-4 ${vMeta.border}`}>
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div className="flex items-center gap-2.5">
                    <div className="flex h-11 w-11 items-center justify-center border border-[#ece7de]/16 bg-[#11100f] font-glyph text-2xl font-bold text-[#f4efe6]">
                      {activeVerification.item.char}
                    </div>
                    <div>
                      <div className={`flex items-center gap-1.5 text-sm font-semibold ${vMeta.color}`}>
                        <vMeta.Icon className="h-4 w-4" />
                        <span>{vMeta.label}</span>
                      </div>
                      <p className="mt-0.5 text-xs text-[#cfc8bc]">{activeVerification.result.note}</p>
                    </div>
                  </div>
                  <div className="text-right font-mono-tabular">
                    <div className="text-[10px] text-[#9b9387]">
                      综合分 · 尺度 {activeVerification.result.bestScale.toFixed(2)}×
                    </div>
                    <div className="text-xl font-semibold text-[#f4efe6]">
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
                      barClass: 'bg-[#5ea680]',
                    },
                    {
                      label: '笔画精度',
                      val: activeVerification.result.strokePrecision,
                      barClass: 'bg-[#6b9ac0]',
                    },
                    {
                      label: '脊线对齐',
                      val: activeVerification.result.ridgeAlignment,
                      barClass: 'bg-[#a08cc4]',
                    },
                    {
                      label: '石面冲突',
                      val: activeVerification.result.intactConflict,
                      barClass:
                        activeVerification.result.intactConflict > 0.32
                          ? 'bg-[#c96256]'
                          : 'bg-[#c8924a]',
                    },
                    {
                      label: '不可观测',
                      val: activeVerification.result.abradedFraction,
                      barClass: 'bg-[#847c70]',
                    },
                  ].map((m) => (
                    <div key={m.label} className="bg-[#121110]/85 p-2">
                      <div className="flex items-center justify-between text-[10px] text-[#9b9387]">
                        <span>{m.label}</span>
                        <span className="font-mono-tabular font-medium text-[#f0ebe2]">
                          {(m.val * 100).toFixed(0)}%
                        </span>
                      </div>
                      <div className="mt-1.5 h-1.5 w-full overflow-hidden bg-[#ece7de]/10">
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
            <div className="border border-[#ece7de]/10 bg-[#171513] p-4">
              <div className="flex items-center justify-between gap-2">
                <div className="text-xs font-semibold text-[#f0ebe2]">
                  初轮典籍检索与联网查证
                </div>
                <span className="font-mono-tabular text-[10px] text-[#8f877b] truncate">
                  锚文：{contextTemplate}
                </span>
              </div>

              <div className="mt-3 grid grid-cols-1 gap-2 sm:grid-cols-2">
                <button
                  type="button"
                  disabled={loadingMode !== null}
                  onClick={handleLocalCorpusLookup}
                  className="flex items-center justify-center gap-2 border border-[#ece7de]/14 bg-[#1f1c19] px-3 py-2 text-xs font-medium text-[#ece7de] transition-colors hover:border-[#c8924a]/50 hover:bg-[#27231e] disabled:opacity-50"
                >
                  {loadingMode === 'corpus' ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin text-[#c8924a]" />
                  ) : (
                    <BookOpen className="h-3.5 w-3.5 text-[#c8924a]" />
                  )}
                  本地受控典籍库检索
                </button>
                <button
                  type="button"
                  disabled={loadingMode !== null}
                  onClick={handleGeminiWebSearch}
                  className="flex items-center justify-center gap-2 border border-[#c8924a]/45 bg-[#c8924a]/14 px-3 py-2 text-xs font-medium text-[#f0cb90] transition-colors hover:bg-[#c8924a]/24 disabled:opacity-50"
                >
                  {loadingMode === 'gemini' ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <Globe className="h-3.5 w-3.5" />
                  )}
                  联网典籍检索
                </button>
              </div>

              <p className="mt-2.5 text-[11px] leading-relaxed text-[#a59d90]">
                <span className="mr-1.5 font-mono-tabular text-[10px] text-[#847c70]">
                  [{retrievalProvider}]
                </span>
                {retrievalSummary}
              </p>

              {apiError && (
                <div className="mt-2.5 border border-[#c96256]/40 bg-[#c96256]/10 px-3 py-2 text-xs text-[#efc2bc]">
                  {apiError}
                </div>
              )}

              {groundingLinks.length > 0 && (
                <div className="mt-3 border border-[#5ea680]/25 bg-[#5ea680]/[0.06] p-2.5">
                  <div className="text-[11px] font-medium text-[#8fd0ad]">
                    联网检索文献溯源链接
                  </div>
                  <div className="mt-1.5 space-y-1">
                    {groundingLinks.map((link, idx) => (
                      <a
                        key={`${link.uri}-${idx}`}
                        href={link.uri}
                        target="_blank"
                        rel="noreferrer"
                        className="flex items-center justify-between gap-2 bg-[#121110]/80 px-2 py-1 text-[11px] text-[#d5cec2] hover:text-[#f0cb90]"
                      >
                        <span className="truncate">{link.title}</span>
                        <ExternalLink className="h-3 w-3 shrink-0 text-[#847c70]" />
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
                      className="border border-[#ece7de]/8 bg-[#121110] p-2 text-[11px]"
                    >
                      <div className="flex items-center justify-between text-[#ece7de]">
                        <span className="font-medium">{doc.title}</span>
                        <span className="font-mono-tabular text-[10px] text-[#c8924a]">
                          命中：{doc.matchedChar ?? '—'} · score {doc.score}
                        </span>
                      </div>
                      <div className="mt-0.5 font-glyph text-xs text-[#cfc8bc]">
                        …{doc.snippet}…
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>

            {/* Candidate Scoreboard */}
            <div className="border border-[#ece7de]/10 bg-[#171513] p-4">
              <div className="flex items-center justify-between">
                <div className="text-xs font-semibold text-[#f0ebe2]">
                  候选字三维原网格反证对比
                </div>
                <span className="text-[11px] text-[#8f877b]">点击切换叠加图</span>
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
                          ? 'border-[#c8924a] bg-[#221f1b]'
                          : 'border-[#ece7de]/8 bg-[#121110] hover:border-[#ece7de]/20'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <div className="flex items-center gap-2.5">
                          <span className="flex h-8 w-8 shrink-0 items-center justify-center border border-[#ece7de]/12 bg-[#100f0e] font-glyph text-lg font-bold text-[#f4efe6]">
                            {item.char}
                          </span>
                          <div>
                            <div className="flex items-center gap-2">
                              <span className={`text-xs font-medium ${meta.color}`}>
                                {meta.label}
                              </span>
                              <span className="font-mono-tabular text-[10px] text-[#847c70]">
                                {result.bestScale.toFixed(2)}× · 脊线 {(result.ridgeAlignment * 100).toFixed(0)}%
                              </span>
                            </div>
                            <div className="mt-0.5 line-clamp-1 text-[11px] text-[#a59d90]">
                              {item.rationale}
                            </div>
                          </div>
                        </div>
                        <div className="shrink-0 text-right font-mono-tabular text-[11px]">
                          <div className="text-[#7ec7a0]">
                            召回 {(result.residueRecall * 100).toFixed(0)}%
                          </div>
                          <div
                            className={
                              result.intactConflict > 0.32 ? 'text-[#df8f86]' : 'text-[#9b9387]'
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

              <div className="mt-3.5 border-t border-[#ece7de]/10 pt-3">
                <div className="flex gap-2">
                  <input
                    type="text"
                    maxLength={2}
                    value={customChar}
                    onChange={(e) => setCustomChar(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter') handleAddCustomChar();
                    }}
                    placeholder="输入任意汉字测试三维物理反证（如：引、弦、仄、澤）"
                    className="w-full border border-[#ece7de]/14 bg-[#11100f] px-3 py-1.5 text-xs text-[#f0ebe2] placeholder:text-[#776f63] focus:border-[#c8924a] focus:outline-none"
                  />
                  <button
                    type="button"
                    onClick={handleAddCustomChar}
                    className="flex shrink-0 items-center gap-1 border border-[#c8924a]/45 bg-[#c8924a]/14 px-3 py-1.5 text-xs font-medium text-[#f0cb90] hover:bg-[#c8924a]/24"
                  >
                    <Plus className="h-3.5 w-3.5" />
                    回碑核验
                  </button>
                </div>
              </div>
            </div>
          </div>
        </div>

        {/* 10 Pinned Multi-Round Trajectories Showcase Strip */}
        <div className="border border-[#ece7de]/10 bg-[#171513] p-4">
          <div className="flex flex-wrap items-baseline justify-between gap-2 border-b border-[#ece7de]/10 pb-3">
            <div>
              <h2 className="text-sm font-semibold text-[#f0ebe2]">
                十条固定取证轨迹档案（T1–T10 · 三维视口逐步回放）
              </h2>
              <p className="mt-0.5 text-[11px] text-[#9b9387]">
                覆盖单峰互证、二轮差集补拍、整段版本重归因、裂纹解耦、过磨蚀弃权、跨碑误归纠偏、重度复合残碑多损伤分离、崩角原网格空洞反证、曲碑主动法向选角与开放网格背面防重。
              </p>
            </div>
          </div>

          <div className="mt-3.5 grid grid-cols-1 gap-3 md:grid-cols-2 lg:grid-cols-5">
            {EXEMPLAR_TRAJECTORIES.map((traj) => (
              <div
                key={traj.id}
                className="flex flex-col justify-between border border-[#ece7de]/10 bg-[#121110] p-3 transition-colors hover:border-[#c8924a]/50"
              >
                <div>
                  <div className="flex items-center justify-between gap-1.5">
                    <span className="font-mono-tabular text-xs font-bold text-[#c8924a]">
                      {traj.code}
                    </span>
                    <span className="font-mono-tabular text-[10px] text-[#8f877b] truncate">
                      {traj.branchTag}
                    </span>
                  </div>
                  <div className="mt-1.5 text-xs font-semibold leading-snug text-[#f0ebe2]">
                    {traj.shortLabel}
                  </div>
                  <div className="mt-1 font-mono-tabular text-[10px] text-[#847c70]">
                    {traj.contextTemplate} · {traj.steps.length} 步
                  </div>
                  <p className="mt-1.5 text-[11px] leading-relaxed text-[#a59d90]">
                    {traj.summary}
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => onLaunchTrajectory(traj)}
                  className="mt-3 flex w-full items-center justify-center gap-1.5 border border-[#c8924a]/40 bg-[#c8924a]/12 py-1.5 text-[11px] font-medium text-[#f0cb90] transition-colors hover:bg-[#c8924a]/24"
                >
                  <Play className="h-3 w-3 fill-current" />
                  <span>三维回放</span>
                  <ArrowRight className="h-3 w-3" />
                </button>
              </div>
            ))}
          </div>

          <p className="mt-3 text-[11px] text-[#8f877b]">
            在顶部「有界循环」页签中同样可直接切换 T1–T10 轨迹，逐步核查每一步的相机视角、侧光方位、聚焦框与原网格面片绑定记录。
          </p>
        </div>
      </div>
    </div>
  );
}
