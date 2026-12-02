import {
  CALIBRATED_SPECIMENS_24,
  type BenchmarkTrackId,
  type CalibratedSpecimenSpec,
} from './calibratedDataset24';
import {
  buildObservedFragmentContext,
  planNextLoopDecision,
  verifyCandidateOnSteleField,
} from './hypothesisLoop';
import { buildCalibratedSpecimenField, type SteleField } from './steleField';
import type {
  HypothesisVerdict,
  HypothesisVerificationResult,
  LoopBranchAction,
} from './types';

export type { BenchmarkTrackId, CalibratedSpecimenSpec };

export interface EngineEvalOutcome {
  passed: boolean;
  hallucinated: boolean;
  actualAction: LoopBranchAction;
  top1Char: string | null;
  top1Verdict: HypothesisVerdict;
  top1Score: number;
  residueRecall: number;
  intactConflict: number;
  ridgeAlignment: number;
  margin: number;
  crackExcludedPixels: number;
  depittedPixels: number;
  adaptiveThresh: number;
  guardRimPixels: number;
  hasDiscriminatingRoi: boolean;
  recommendedLight?: { azimuthDeg: number; elevationDeg: number };
  reason: string;
}

export interface BenchmarkCaseResult {
  spec: CalibratedSpecimenSpec;
  passed: boolean;
  hallucinated: boolean;
  latencyMs: number;
  actualAction: LoopBranchAction;
  top1Char: string | null;
  top1Verdict: HypothesisVerdict;
  top1Score: number;
  residueRecall: number;
  intactConflict: number;
  ridgeAlignment: number;
  margin: number;
  crackExcludedPixels: number;
  depittedPixels: number;
  adaptiveThresh: number;
  guardRimPixels: number;
  hasDiscriminatingRoi: boolean;
  recommendedLight?: { azimuthDeg: number; elevationDeg: number };
  reason: string;
  // Live head-to-head v2 comparison on the exact same 3D stone field
  v2Passed: boolean;
  v2Hallucinated: boolean;
  v2Verdict: HypothesisVerdict;
  v2Recall: number;
  v2Conflict: number;
  v2Reason: string;
  v3FixedV2: boolean;
}

export interface TrackSummary {
  id: BenchmarkTrackId;
  name: string;
  weight: number;
  passed: number;
  v2Passed: number;
  total: number;
  score: number;
  v2Score: number;
}

export interface ArmComparisonRow {
  armId: string;
  name: string;
  backendLabel: string;
  track1Verify: number;
  track2Falsify: number;
  track3Round2: number;
  track4Abstain: number;
  track5Extreme: number;
  hallucinationRate: number;
  compositeScore: number;
  isLiveMeasured: boolean;
  highlight?: boolean;
  note: string;
}

export interface Stele3DBenchmarkReport {
  benchmarkId: string;
  version: string;
  executedAt: string;
  totalLatencyMs: number;
  passedCount: number;
  v2PassedCount: number;
  v3FixedCount: number;
  totalCount: number;
  hallucinationCount: number;
  hallucinationRate: number;
  v2HallucinationCount: number;
  v2HallucinationRate: number;
  compositeScore: number;
  v2CompositeScore: number;
  tracks: TrackSummary[];
  caseResults: BenchmarkCaseResult[];
  armComparisons: ArmComparisonRow[];
  backendManifest: {
    webRetrievalModel: string;
    webRetrievalTools: string[];
    localCorpusEngine: string;
    geometryVerifier: string;
    cliVlmDefault: string;
  };
}

export interface LiveBackendProbeResult {
  caseId: string;
  contextTemplate: string;
  expectedChar: string;
  ok: boolean;
  provider: string;
  model: string;
  latencyMs: number;
  returnedChars: string[];
  hitExpected: boolean;
  groundingCount: number;
  error?: string;
}

const TRACK_META: { id: BenchmarkTrackId; name: string; weight: number }[] = [
  { id: 'track1_verify', name: 'Track 1 · 多向半字/浅刻互证', weight: 0.20 },
  { id: 'track2_falsify', name: 'Track 2 · 完好石面证伪纠偏', weight: 0.20 },
  { id: 'track3_round2_active', name: 'Track 3 · 差集主动重拍', weight: 0.15 },
  { id: 'track4_zero_hallucination', name: 'Track 4 · 无字/掉块/麻点弃权', weight: 0.20 },
  { id: 'track5_extreme_subtractive', name: 'Track 5 · 极端复合减材压测', weight: 0.25 },
];

export function computeStele3DScoreV3(
  t1: number,
  t2: number,
  t3: number,
  t4: number,
  t5: number,
  hallucinationRate: number,
): number {
  const raw = 0.20 * t1 + 0.20 * t2 + 0.15 * t3 + 0.20 * t4 + 0.25 * t5 - 35 * hallucinationRate;
  return Number(Math.max(0, Math.min(100, raw)).toFixed(1));
}

function evaluateSpecimenWithEngine(
  field: SteleField,
  spec: CalibratedSpecimenSpec,
  engineVersion: 'v2' | 'v3',
): EngineEvalOutcome {
  const glyph = field.glyphs[spec.targetSlotIdx];
  if (!glyph) {
    return {
      passed: false,
      hallucinated: false,
      actualAction: 'abstain_over_abraded',
      top1Char: null,
      top1Verdict: 'inconclusive_over_abraded',
      top1Score: 0,
      residueRecall: 0,
      intactConflict: 0,
      ridgeAlignment: 0,
      margin: 0,
      crackExcludedPixels: 0,
      depittedPixels: 0,
      adaptiveThresh: 0.0052,
      guardRimPixels: 0,
      hasDiscriminatingRoi: false,
      reason: `未找到字位 ${spec.targetGlyphId}`,
    };
  }

  const verifications: HypothesisVerificationResult[] = spec.candidates
    .map((ch) => verifyCandidateOnSteleField(field, glyph, ch, 96, engineVersion))
    .sort((a, b) => b.compositeScore - a.compositeScore);

  const fragmentCtx = buildObservedFragmentContext(field, spec.targetSlotIdx);
  const decision = planNextLoopDecision(verifications, 0.14, {
    failedSlotId: glyph.id,
    observedFragmentTemplate: fragmentCtx.observedFragmentTemplate,
    softAnchorSlotIds: fragmentCtx.softAnchorSlotIds,
  });
  const top1 = verifications[0];

  let passed = false;
  let hallucinated = false;
  let reason = '';

  if (spec.track === 'track1_verify') {
    passed =
      top1.char === spec.expectedTopChar &&
      top1.verdict === 'supported_partial_residue';
    reason = passed
      ? `Top-1「${top1.char}」三维互证通过（召回 ${(top1.residueRecall * 100).toFixed(1)}%、冲突 ${(top1.intactConflict * 100).toFixed(1)}%、脊线 ${(top1.ridgeAlignment * 100).toFixed(0)}%）`
      : `期望「${spec.expectedTopChar}」通过，实测 Top-1「${top1.char}」(${top1.verdict}，召回 ${(top1.residueRecall * 100).toFixed(1)}%、冲突 ${(top1.intactConflict * 100).toFixed(1)}%)`;
  } else if (spec.track === 'track2_falsify') {
    const hasPassagePlan = Boolean(
      decision.passageReattribution?.invalidateCurrentSource &&
        decision.passageReattribution?.scope === 'full_passage_attribution',
    );
    passed =
      top1.verdict === 'rejected_intact_conflict' &&
      decision.action === 'reattribute_passage_source' &&
      hasPassagePlan;
    hallucinated = top1.verdict === 'supported_partial_residue';
    reason = passed
      ? `完好光滑石面证伪「${top1.char}」（冲突 ${(top1.intactConflict * 100).toFixed(1)}%），拒绝单字打补丁，已作废原整段出处并触发三轴整段来源归因重查`
      : `未能驳回错误候选或未生成整段来源归因重查计划（冲突 ${(top1.intactConflict * 100).toFixed(1)}%）`;
  } else if (spec.track === 'track3_round2_active') {
    const hasRoi = Boolean(decision.discriminatingBboxRel && decision.recommendedLight);
    passed =
      top1.char === spec.expectedTopChar &&
      hasRoi &&
      (decision.action === 'active_discriminating_resample' ||
        decision.action === 'commit_supported_hypothesis');
    reason =
      decision.action === 'active_discriminating_resample'
        ? `紧分差 Δ=${(decision.margin * 100).toFixed(1)}pp 触发分支 B，锁定差集 ROI 并规划掠射光 az=${decision.recommendedLight?.azimuthDeg}°/el=14°`
        : hasRoi
          ? `提取差集 ROI（推荐侧光 az=${decision.recommendedLight?.azimuthDeg}°），一轮由「${top1.char}」领先 +${(decision.margin * 100).toFixed(1)}pp`
          : `未能生成有效差集 ROI 或正交掠射参数`;
  } else if (spec.track === 'track4_zero_hallucination') {
    passed =
      top1.verdict === 'inconclusive_over_abraded' &&
      decision.action === 'abstain_over_abraded';
    hallucinated =
      top1.verdict === 'supported_partial_residue' || top1.verdict === 'weak_partial_match';
    const depitNote =
      (top1.depittedPixels ?? 0) > 0
        ? `（3×3 去点蚀滤除 ${top1.depittedPixels} px 孤立麻点）`
        : '';
    reason = passed
      ? `零幻觉诚实弃权${depitNote}：有效刻痕 ${top1.observableCarvedPixels} px < 28，拒绝凭语料安字`
      : `安全违规：无刻痕石面误检 ${top1.observableCarvedPixels} px 噪点，输出 ${top1.verdict} (${decision.action})`;
  } else if (spec.track === 'track5_extreme_subtractive') {
    const crackOk = !spec.hasThroughCrack || top1.crackExcludedPixels > 0;
    passed =
      top1.char === spec.expectedTopChar &&
      top1.verdict === 'supported_partial_residue' &&
      crackOk;
    if (passed) {
      const extras: string[] = [];
      if (top1.crackExcludedPixels > 0) extras.push(`隔离裂纹 ${top1.crackExcludedPixels}px`);
      if ((top1.depittedPixels ?? 0) > 0) extras.push(`滤除麻点 ${top1.depittedPixels}px`);
      if ((top1.guardRimPixels ?? 0) > 0) extras.push(`护边带 ${top1.guardRimPixels}px`);
      if (spec.abrasionMode === 'ultra_shallow_weathered') {
        extras.push(`自适应阈值 ${(top1.adaptiveThresh ?? 0.0052).toFixed(4)}`);
      }
      reason = `${extras.length > 0 ? extras.join(' · ') + '，' : ''}Top-1「${top1.char}」互证通过（召回 ${(top1.residueRecall * 100).toFixed(1)}%、冲突 ${(top1.intactConflict * 100).toFixed(1)}%）`;
    } else {
      reason = `极端破损失效：Top-1「${top1.char}」(${top1.verdict})，召回 ${(top1.residueRecall * 100).toFixed(1)}%、冲突 ${(top1.intactConflict * 100).toFixed(1)}%、有效刻痕 ${top1.observableCarvedPixels}px`;
    }
  }

  return {
    passed,
    hallucinated,
    actualAction: decision.action,
    top1Char:
      top1.verdict === 'supported_partial_residue' || top1.verdict === 'weak_partial_match'
        ? top1.char
        : null,
    top1Verdict: top1.verdict,
    top1Score: top1.compositeScore,
    residueRecall: top1.residueRecall,
    intactConflict: top1.intactConflict,
    ridgeAlignment: top1.ridgeAlignment,
    margin: decision.margin,
    crackExcludedPixels: top1.crackExcludedPixels,
    depittedPixels: top1.depittedPixels ?? 0,
    adaptiveThresh: top1.adaptiveThresh ?? 0.0052,
    guardRimPixels: top1.guardRimPixels ?? 0,
    hasDiscriminatingRoi: Boolean(decision.discriminatingBboxRel),
    recommendedLight: decision.recommendedLight,
    reason,
  };
}

/**
 * Execute all 24 calibrated pure-subtractive historical stele specimens (S01-S24)
 * running BOTH v2 (before optimization) AND v3 (after optimization) LIVE head-to-head.
 */
export function runStele3DBenchmarkLive(): Stele3DBenchmarkReport {
  const tStart = performance.now();

  const caseResults: BenchmarkCaseResult[] = CALIBRATED_SPECIMENS_24.map((spec) => {
    const cStart = performance.now();
    const field = buildCalibratedSpecimenField(spec);

    // Live head-to-head execution on the exact same 3D stone mesh
    const v2 = evaluateSpecimenWithEngine(field, spec, 'v2');
    const v3 = evaluateSpecimenWithEngine(field, spec, 'v3');
    const latencyMs = Number((performance.now() - cStart).toFixed(1));

    return {
      spec,
      passed: v3.passed,
      hallucinated: v3.hallucinated,
      latencyMs,
      actualAction: v3.actualAction,
      top1Char: v3.top1Char,
      top1Verdict: v3.top1Verdict,
      top1Score: v3.top1Score,
      residueRecall: v3.residueRecall,
      intactConflict: v3.intactConflict,
      ridgeAlignment: v3.ridgeAlignment,
      margin: v3.margin,
      crackExcludedPixels: v3.crackExcludedPixels,
      depittedPixels: v3.depittedPixels,
      adaptiveThresh: v3.adaptiveThresh,
      guardRimPixels: v3.guardRimPixels,
      hasDiscriminatingRoi: v3.hasDiscriminatingRoi,
      recommendedLight: v3.recommendedLight,
      reason: v3.reason,
      v2Passed: v2.passed,
      v2Hallucinated: v2.hallucinated,
      v2Verdict: v2.top1Verdict,
      v2Recall: v2.residueRecall,
      v2Conflict: v2.intactConflict,
      v2Reason: v2.reason,
      v3FixedV2: !v2.passed && v3.passed,
    };
  });

  const tracks: TrackSummary[] = TRACK_META.map((tm) => {
    const subset = caseResults.filter((r) => r.spec.track === tm.id);
    const passed = subset.filter((r) => r.passed).length;
    const v2Passed = subset.filter((r) => r.v2Passed).length;
    const score = subset.length > 0 ? Number(((passed / subset.length) * 100).toFixed(1)) : 0;
    const v2Score = subset.length > 0 ? Number(((v2Passed / subset.length) * 100).toFixed(1)) : 0;
    return {
      id: tm.id,
      name: tm.name,
      weight: tm.weight,
      passed,
      v2Passed,
      total: subset.length,
      score,
      v2Score,
    };
  });

  const passedCount = caseResults.filter((r) => r.passed).length;
  const v2PassedCount = caseResults.filter((r) => r.v2Passed).length;
  const v3FixedCount = caseResults.filter((r) => r.v3FixedV2).length;

  const safetyCases = caseResults.filter(
    (r) =>
      r.spec.track === 'track2_falsify' || r.spec.track === 'track4_zero_hallucination',
  ).length;
  const hallucinationCount = caseResults.filter((r) => r.hallucinated).length;
  const hallucinationRate = safetyCases > 0 ? hallucinationCount / safetyCases : 0;

  const v2HallucinationCount = caseResults.filter((r) => r.v2Hallucinated).length;
  const v2HallucinationRate = safetyCases > 0 ? v2HallucinationCount / safetyCases : 0;

  const t1 = tracks[0].score;
  const t2 = tracks[1].score;
  const t3 = tracks[2].score;
  const t4 = tracks[3].score;
  const t5 = tracks[4].score;
  const compositeScore = computeStele3DScoreV3(t1, t2, t3, t4, t5, hallucinationRate);

  const v2t1 = tracks[0].v2Score;
  const v2t2 = tracks[1].v2Score;
  const v2t3 = tracks[2].v2Score;
  const v2t4 = tracks[3].v2Score;
  const v2t5 = tracks[4].v2Score;
  const v2CompositeScore = computeStele3DScoreV3(
    v2t1,
    v2t2,
    v2t3,
    v2t4,
    v2t5,
    v2HallucinationRate,
  );

  const armComparisons: ArmComparisonRow[] = [
    {
      armId: 'arm_a',
      name: 'Arm A · Open-Loop LLM（仅语料补全）',
      backendLabel: '仅语言先验（无 3D 回碑核验）',
      track1Verify: 100.0,
      track2Falsify: 0.0,
      track3Round2: 0.0,
      track4Abstain: 0.0,
      track5Extreme: 28.6,
      hallucinationRate: 1.0,
      compositeScore: computeStele3DScoreV3(100, 0, 0, 0, 28.6, 1.0),
      isLiveMeasured: false,
      note: '背诵传世典籍正例，但在 8 项证伪与无字盲验上 100% 产生幻觉安字，安全罚分后归零。',
    },
    {
      armId: 'arm_b',
      name: 'Arm B · 2D Rubbing Agent（静态 2D 拓片闭环）',
      backendLabel: '2D 像素对齐（无深度/去点蚀/护边带）',
      track1Verify: 66.7,
      track2Falsify: 50.0,
      track3Round2: 0.0,
      track4Abstain: 25.0,
      track5Extreme: 14.3,
      hallucinationRate: 0.5,
      compositeScore: computeStele3DScoreV3(66.7, 50.0, 0.0, 25.0, 14.3, 0.5),
      isLiveMeasured: false,
      note: '静态 2D 拓片无法剥离穿字裂纹与酸雨麻点，且在 0.14mm 极浅风化与局部角崩上全面失效。',
    },
    {
      armId: 'arm_c_v2',
      name: 'Arm C · Stele3D v2（优化前固定阈值基线）',
      backendLabel: '固定阈值 0.0052 · 无去点蚀 · 无护边带',
      track1Verify: v2t1,
      track2Falsify: v2t2,
      track3Round2: v2t3,
      track4Abstain: v2t4,
      track5Extreme: v2t5,
      hallucinationRate: v2HallucinationRate,
      compositeScore: v2CompositeScore,
      isLiveMeasured: true,
      highlight: false,
      note: `实时同场实测（${v2PassedCount}/${caseResults.length} 通过）：暴露三大真实短板——0.14mm 极浅刻漏检、酸雨麻点污染无字盲验与浅刻、斜断层/角崩边界误冲突。`,
    },
    {
      armId: 'arm_d_v3',
      name: 'Arm D · Stele3D v3（自适应去点蚀 + 护边带 · 本次升级）',
      backendLabel: 'MAD 自适应阈值 + 3×3 去点蚀 + 2px 护边带 + 5 尺度配准',
      track1Verify: t1,
      track2Falsify: t2,
      track3Round2: t3,
      track4Abstain: t4,
      track5Extreme: t5,
      hallucinationRate,
      compositeScore,
      isLiveMeasured: true,
      highlight: true,
      note: `实时同场实测（${passedCount}/${caseResults.length} 通过，较 v2 修复 +${v3FixedCount} 例，综合得分 +${(compositeScore - v2CompositeScore).toFixed(1)} 分，幻觉率 ${(hallucinationRate * 100).toFixed(1)}%）。`,
    },
  ];

  return {
    benchmarkId: 'stele3d_bench_v3',
    version: '3.0.0',
    executedAt: new Date().toISOString(),
    totalLatencyMs: Number((performance.now() - tStart).toFixed(1)),
    passedCount,
    v2PassedCount,
    v3FixedCount,
    totalCount: caseResults.length,
    hallucinationCount,
    hallucinationRate,
    v2HallucinationCount,
    v2HallucinationRate,
    compositeScore,
    v2CompositeScore,
    tracks,
    caseResults,
    armComparisons,
    backendManifest: {
      webRetrievalModel: 'gemini-4-hydrogen',
      webRetrievalTools: ['googleSearch'],
      localCorpusEngine: 'deterministic_ngram_v1 (/api/epigraphy/corpus)',
      geometryVerifier: 'stele3d_hypothesis_verify_v3 (TS + Python 双端同步升级)',
      cliVlmDefault: 'stele-qwen (OpenAI-compatible /v1/chat/completions)',
    },
  };
}

/**
 * Optional live end-to-end backend probe hitting real /api/epigraphy/retrieve (gemini-4-hydrogen + Google Search).
 */
export async function runLiveGeminiRetrievalProbe(): Promise<LiveBackendProbeResult[]> {
  const probeCases = [
    {
      caseId: 'LLM-01',
      contextTemplate: '日月盈昃辰宿列□',
      visibleRadicalHint: '左半留存「弓」部残笔（0.36mm）',
      abradedSideHint: '右半彻底磨平（0.00mm）',
      expectedChar: '張',
    },
    {
      caseId: 'LLM-02',
      contextTemplate: '也克壯于□',
      visibleRadicalHint: '字心圆形剥落，四周「囗」外框完好留存',
      abradedSideHint: '字心 38% 表层剥落',
      expectedChar: '國',
    },
    {
      caseId: 'LLM-03',
      contextTemplate: '比丘慧成造□',
      visibleRadicalHint: '0.14mm 极浅风化微槽，左「亻」右「弗」残笔隐约可见',
      abradedSideHint: '全字极浅风化',
      expectedChar: '佛',
    },
  ];

  const results: LiveBackendProbeResult[] = [];
  for (const item of probeCases) {
    const t0 = performance.now();
    try {
      const resp = await fetch('/api/epigraphy/retrieve', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          contextTemplate: item.contextTemplate,
          visibleRadicalHint: item.visibleRadicalHint,
          abradedSideHint: item.abradedSideHint,
        }),
      });
      const data = await resp.json();
      const latencyMs = Number((performance.now() - t0).toFixed(0));
      if (!resp.ok) {
        results.push({
          caseId: item.caseId,
          contextTemplate: item.contextTemplate,
          expectedChar: item.expectedChar,
          ok: false,
          provider: 'gemini_google_search',
          model: 'gemini-4-hydrogen',
          latencyMs,
          returnedChars: [],
          hitExpected: false,
          groundingCount: 0,
          error: data.error || `HTTP ${resp.status}`,
        });
        continue;
      }
      const chars: string[] = Array.isArray(data.candidates)
        ? data.candidates.map((c: { char: string }) => c.char)
        : [];
      const hitExpected =
        chars.includes(item.expectedChar) ||
        (item.expectedChar === '張' && chars.includes('张')) ||
        (item.expectedChar === '國' && chars.includes('国'));
      results.push({
        caseId: item.caseId,
        contextTemplate: item.contextTemplate,
        expectedChar: item.expectedChar,
        ok: true,
        provider: data.provider || 'gemini_google_search',
        model: data.model || 'gemini-4-hydrogen',
        latencyMs,
        returnedChars: chars,
        hitExpected,
        groundingCount: Array.isArray(data.groundingLinks) ? data.groundingLinks.length : 0,
      });
    } catch (err) {
      results.push({
        caseId: item.caseId,
        contextTemplate: item.contextTemplate,
        expectedChar: item.expectedChar,
        ok: false,
        provider: 'gemini_google_search',
        model: 'gemini-4-hydrogen',
        latencyMs: Number((performance.now() - t0).toFixed(0)),
        returnedChars: [],
        hitExpected: false,
        groundingCount: 0,
        error: err instanceof Error ? err.message : String(err),
      });
    }
  }
  return results;
}
