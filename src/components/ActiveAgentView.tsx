import React, { useEffect, useMemo, useState } from 'react';
import {
  Brain,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  ChevronUp,
  Cpu,
  FlaskConical,
  Landmark,
  Pause,
  Play,
  RefreshCw,
  RotateCcw,
  Terminal,
  X,
  ZoomIn,
} from 'lucide-react';
import {
  ACTIVE_TRAJECTORIES,
  type ActiveTrajectory,
  type ActiveTrajectoryImage,
  type ActiveTrajectoryStep,
} from '../engine/activeTrajectories';

const STATUS_STYLE: Record<string, string> = {
  resolved: 'border-[#5ea680]/45 bg-[#5ea680]/14 text-[#b7e2ca]',
  ambiguous: 'border-[#c8924a]/45 bg-[#c8924a]/14 text-[#f0cb90]',
  budget_exhausted: 'border-[#ece7de]/18 bg-[#1f1c19] text-[#c3b9aa]',
  falsified: 'border-[#c96f6f]/45 bg-[#c96f6f]/14 text-[#e7b0b0]',
  insufficient_mesh: 'border-[#ece7de]/18 bg-[#1f1c19] text-[#a59d90]',
};

const STATUS_LABEL: Record<string, string> = {
  resolved: '已解决',
  ambiguous: '保留歧义',
  budget_exhausted: '预算耗尽',
  falsified: '已证伪',
  insufficient_mesh: '网格不足',
};

const TRAJECTORY_ZH_NAME: Record<string, string> = {
  'lanting-full-loop': '完整闭环 · 兰亭序「永和九年」检索反证',
  'stele3d-full-loop': '完整闭环 · 看-量-猜-查文献-复看-反证',
  'qwen38-27b-search-loop': 'Qwen3.8-27B · 看-猜-查文献-复看闭环',
  'qwen38-27b-erased-loop': 'Qwen3.8-27B · 全碑六面闭环自纠',
  'qwen38-27b-corpus-loop': 'Qwen3.8-27B · 磨蚀字位多轮回环',
  'qwen38-27b-hypothesis-loop': 'Qwen3.8-27B · 局部量测与表面核验',
  'active-corpus01': 'Qwen4-35B · 假说-文献检索-浮雕反证',
  'active-curve01': 'Qwen4-35B · 曲面碑刻16字识读',
  'active-erase01': 'Qwen4-35B · 磨平残字反证轨迹',
  'active-plain01': 'Qwen4-35B · 多面凹槽量测轨迹',
  'active-corpus-demo': '标准示例 · 文献检索与反证',
  'active-geometry-demo': '标准示例 · 纯原生几何核验',
};

const TOOL_ZH_NAME: Record<string, string> = {
  inspect: '三维取证渲染',
  recall: '调取历史视图',
  measure_relief: '凹槽刻深量测',
  profile: '截面轮廓采样',
  trace_stroke: '笔画轨迹追踪',
  query_region: '区域几何查询',
  query_surface: '表面法线查询',
  query_topology: '网格拓扑查询',
  query_visibility: '可见性视角查询',
  compare_regions: '跨区域对比',
  propose_hypothesis: '提出候选假说',
  verify_hypothesis: '原生浮雕反证',
  search_text: '检索文献语料',
  execute_plan: '执行复合计划',
  register_findings: '登记字位结论',
  register_damage: '登记独立损伤',
  finish: '结束闭环调查',
};

const TOOL_TONE: Record<string, string> = {
  inspect: 'text-[#9adab4]',
  recall: 'text-[#9adab4]',
  measure_relief: 'text-[#e9c080]',
  profile: 'text-[#e9c080]',
  trace_stroke: 'text-[#e9c080]',
  query_region: 'text-[#8fb8d8]',
  query_surface: 'text-[#8fb8d8]',
  query_topology: 'text-[#8fb8d8]',
  query_visibility: 'text-[#8fb8d8]',
  compare_regions: 'text-[#8fb8d8]',
  propose_hypothesis: 'text-[#c9a6e0]',
  verify_hypothesis: 'text-[#7ec7a0]',
  search_text: 'text-[#8fb8d8]',
  execute_plan: 'text-[#8fb8d8]',
  register_findings: 'text-[#f0cb90]',
  register_damage: 'text-[#e7b0b0]',
  finish: 'text-[#f4efe6]',
};

type LoopPhaseId = 'perceive' | 'measure' | 'hypothesize' | 'retrieve' | 'verify' | 'commit' | 'guard';

interface LoopPhaseMeta {
  id: LoopPhaseId;
  label: string;
  badgeClass: string;
}

const PHASE_META: Record<LoopPhaseId, LoopPhaseMeta> = {
  perceive: { id: 'perceive', label: '感知取证', badgeClass: 'border-[#5ea680]/40 bg-[#5ea680]/12 text-[#9adab4]' },
  measure: { id: 'measure', label: '几何量测', badgeClass: 'border-[#c8924a]/40 bg-[#c8924a]/12 text-[#e9c080]' },
  hypothesize: { id: 'hypothesize', label: '假说提出', badgeClass: 'border-[#b48ad8]/40 bg-[#b48ad8]/12 text-[#d6b8f0]' },
  retrieve: { id: 'retrieve', label: '文献检索', badgeClass: 'border-[#6da4cc]/40 bg-[#6da4cc]/12 text-[#9ec8e6]' },
  verify: { id: 'verify', label: '浮雕反证', badgeClass: 'border-[#5ea680]/45 bg-[#5ea680]/16 text-[#8fd7b0]' },
  commit: { id: 'commit', label: '记忆登记', badgeClass: 'border-[#e9c080]/40 bg-[#e9c080]/12 text-[#f4dfb6]' },
  guard: { id: 'guard', label: '异常熔断', badgeClass: 'border-[#c96f6f]/45 bg-[#c96f6f]/14 text-[#e7b0b0]' },
};

function classifyStepPhase(step: ActiveTrajectoryStep): LoopPhaseMeta {
  const err = (step.result as { error?: string } | null)?.error;
  if (err || step.actor === 'host' || !step.tool) return PHASE_META.guard;
  switch (step.tool) {
    case 'inspect':
    case 'recall':
      return PHASE_META.perceive;
    case 'measure_relief':
    case 'query_region':
    case 'query_surface':
    case 'query_topology':
    case 'query_visibility':
    case 'compare_regions':
    case 'profile':
    case 'trace_stroke':
    case 'execute_plan':
      return PHASE_META.measure;
    case 'propose_hypothesis':
      return PHASE_META.hypothesize;
    case 'search_text':
      return PHASE_META.retrieve;
    case 'verify_hypothesis':
      return PHASE_META.verify;
    case 'register_findings':
    case 'register_damage':
    case 'finish':
    default:
      return PHASE_META.commit;
  }
}

type CycleNodeId = 'look' | 'guess' | 'search' | 'verify' | 'commit';

function mapStepToCycleNode(step: ActiveTrajectoryStep): CycleNodeId {
  const err = (step.result as { error?: string } | null)?.error;
  if (err || step.actor === 'host') return 'commit';
  switch (step.tool) {
    case 'inspect':
    case 'recall':
      return 'look';
    case 'measure_relief':
    case 'query_region':
    case 'query_surface':
    case 'query_topology':
    case 'query_visibility':
    case 'compare_regions':
    case 'profile':
    case 'trace_stroke':
    case 'execute_plan':
    case 'propose_hypothesis':
      return 'guess';
    case 'search_text':
      return 'search';
    case 'verify_hypothesis':
      return 'verify';
    case 'register_findings':
    case 'register_damage':
    case 'finish':
    default:
      return 'commit';
  }
}

const CYCLE_NODES: {
  id: CycleNodeId;
  short: string;
  title: string;
  accent: string;
  activeBg: string;
}[] = [
  { id: 'look', short: '看', title: '感知 / 复看', accent: 'text-[#9adab4] border-[#5ea680]/60', activeBg: 'bg-[#5ea680]/22 shadow-[0_0_18px_rgba(94,166,128,0.28)]' },
  { id: 'guess', short: '猜', title: '量测 / 提假说', accent: 'text-[#e9c080] border-[#c8924a]/60', activeBg: 'bg-[#c8924a]/22 shadow-[0_0_18px_rgba(200,146,74,0.28)]' },
  { id: 'search', short: '查', title: '检索文献', accent: 'text-[#9ec8e6] border-[#6da4cc]/60', activeBg: 'bg-[#6da4cc]/22 shadow-[0_0_18px_rgba(109,164,204,0.28)]' },
  { id: 'verify', short: '验', title: '浮雕反证', accent: 'text-[#d6b8f0] border-[#b48ad8]/60', activeBg: 'bg-[#b48ad8]/22 shadow-[0_0_18px_rgba(180,138,216,0.28)]' },
  { id: 'commit', short: '记', title: '登记 / 自纠', accent: 'text-[#f0cb90] border-[#e9c080]/60', activeBg: 'bg-[#e9c080]/18 shadow-[0_0_18px_rgba(233,192,128,0.24)]' },
];

const pretty = (value: unknown, limit = 1600) => {
  const text = JSON.stringify(value, null, 2);
  if (!text) return '';
  return text.length > limit ? `${text.slice(0, limit)}…` : text;
};

const compact = (value: unknown, limit = 120) => {
  const text = JSON.stringify(value);
  if (!text) return '';
  return text.length > limit ? `${text.slice(0, limit)}…` : text;
};

function FinalConclusion({ step }: { step: ActiveTrajectoryStep }) {
  const result = step.result as {
    reconstructed_passage?: string;
    reconstructed_source?: string;
    reconstructed_detail?: string;
    glyph_readings?: string[];
  } | null;
  const passage = result?.reconstructed_passage;
  if (step.tool !== 'finish' || !passage) return null;
  const readings = result?.glyph_readings ?? [];
  return (
    <div className="mt-3 overflow-hidden rounded-2xl border border-[#e9c080]/50 bg-gradient-to-br from-[#2a2014] via-[#1d1813] to-[#141210] shadow-[0_0_36px_rgba(233,192,128,0.16)]">
      <div className="flex items-center gap-2 border-b border-[#e9c080]/25 bg-[#e9c080]/10 px-3.5 py-2 text-[11px] font-semibold tracking-wide text-[#f7dfae]">
        <Landmark className="h-3.5 w-3.5 text-[#e9c080]" />
        调查完成 · 整句重建结论
      </div>
      <div className="px-3.5 py-3">
        <div className="text-[10px] text-[#b8afa2]">
          {result?.reconstructed_source ? `出处：《${result.reconstructed_source}》` : '碑文复原'}
        </div>
        <div className="mt-1.5 flex flex-wrap gap-1.5">
          {Array.from(passage).map((ch, idx) => (
            <span
              key={`${ch}-${idx}`}
              className="grid h-10 min-w-[38px] place-items-center rounded-lg border border-[#e9c080]/45 bg-[#e9c080]/12 px-1 font-display text-[24px] font-bold leading-none text-[#ffe9bd] shadow-[0_2px_12px_rgba(233,192,128,0.14)]"
            >
              {ch}
            </span>
          ))}
        </div>
        {readings.length > 0 && (
          <div className="mt-2.5 text-[10.5px] leading-relaxed text-[#c3b9aa]">
            碑面实测序列：
            <span className="ml-1 font-display text-[15px] tracking-wider text-[#9ec8e6]">
              {readings.join('')}
            </span>
            <span className="ml-1 text-[#8f877b]">（□ 为物理缺石/磨蚀，不强行补全）</span>
          </div>
        )}
        {result?.reconstructed_detail && (
          <p className="mt-1.5 text-[10.5px] leading-relaxed text-[#a89f91]">{result.reconstructed_detail}</p>
        )}
      </div>
    </div>
  );
}

export interface ActiveAgentViewProps {
  isPlaying?: boolean;
  onTogglePlay?: (playing?: boolean) => void;
  onStepContextChange?: (ctx: { trajectory: ActiveTrajectory; step: ActiveTrajectoryStep }) => void;
}

export const ActiveAgentView: React.FC<ActiveAgentViewProps> = ({
  isPlaying: controlledPlaying,
  onTogglePlay,
  onStepContextChange,
}) => {
  const [trajectoryId, setTrajectoryId] = useState(ACTIVE_TRAJECTORIES[0]?.id ?? '');
  const [stepIndex, setStepIndex] = useState(0);
  const [internalPlaying, setInternalPlaying] = useState(false);
  const [zoomedImage, setZoomedImage] = useState<ActiveTrajectoryImage | null>(null);
  const [detailExpanded, setDetailExpanded] = useState(false);
  const [expandedSteps, setExpandedSteps] = useState<Record<number, boolean>>({});

  const isPlaying = controlledPlaying ?? internalPlaying;
  const setPlaying = (next: boolean) => {
    if (onTogglePlay) onTogglePlay(next);
    else setInternalPlaying(next);
  };

  const trajectory: ActiveTrajectory = useMemo(
    () => ACTIVE_TRAJECTORIES.find((t) => t.id === trajectoryId) ?? ACTIVE_TRAJECTORIES[0],
    [trajectoryId],
  );
  const clampedStepIdx = Math.min(stepIndex, Math.max(0, trajectory.steps.length - 1));
  const step = trajectory.steps[clampedStepIdx];
  const error = (step.result as { error?: string } | null)?.error;
  const phase = classifyStepPhase(step);

  useEffect(() => {
    onStepContextChange?.({ trajectory, step });
  }, [trajectory, step, onStepContextChange]);

  useEffect(() => {
    if (!isPlaying) return;
    const timer = window.setInterval(() => {
      setStepIndex((prev) => {
        if (prev >= trajectory.steps.length - 1) {
          setPlaying(false);
          return prev;
        }
        return prev + 1;
      });
    }, 1500);
    return () => window.clearInterval(timer);
  }, [isPlaying, trajectory.steps.length]);

  useEffect(() => {
    setDetailExpanded(false);
  }, [trajectory.id, clampedStepIdx]);

  useEffect(() => {
    setExpandedSteps({});
  }, [trajectory.id]);

  const cycleTelemetry = useMemo(() => {
    const counts: Record<CycleNodeId, number> = { look: 0, guess: 0, search: 0, verify: 0, commit: 0 };
    const order: Record<CycleNodeId, number> = { look: 0, guess: 1, search: 2, verify: 3, commit: 4 };
    let loopBacks = 0;
    const roundAtStep: number[] = [];
    let currentRound = 1;

    for (let i = 0; i < trajectory.steps.length; i++) {
      const node = mapStepToCycleNode(trajectory.steps[i]);
      if (i > 0) {
        const prevNode = mapStepToCycleNode(trajectory.steps[i - 1]);
        if (order[node] < order[prevNode] || (node === 'look' && prevNode !== 'look')) {
          currentRound++;
          if (i <= clampedStepIdx) loopBacks++;
        }
      }
      roundAtStep.push(currentRound);
      if (i <= clampedStepIdx) counts[node]++;
    }

    const activeNode = mapStepToCycleNode(step);
    const prevNode = clampedStepIdx > 0 ? mapStepToCycleNode(trajectory.steps[clampedStepIdx - 1]) : null;
    const isLoopBackStep =
      prevNode !== null && (order[activeNode] < order[prevNode] || (activeNode === 'look' && prevNode !== 'look'));

    return { counts, loopBacks, roundAtStep, activeNode, prevNode, isLoopBackStep, totalRounds: currentRound };
  }, [trajectory.steps, clampedStepIdx, step]);

  return (
    <div className="flex h-full min-h-0 flex-col bg-[#11100f]">
      {/* Trajectory Selector Bar */}
      <div className="shrink-0 border-b border-[#ece7de]/10 bg-[#151311] px-4 py-2.5">
        <div className="flex items-center gap-2.5">
          <span className="flex shrink-0 items-center gap-1.5 text-[11px] font-semibold text-[#e9c080]">
            <FlaskConical className="h-3.5 w-3.5 text-[#c8924a]" />
            轨迹切换
          </span>
          <div className="flex flex-1 items-center gap-1.5 overflow-x-auto pb-0.5">
            {ACTIVE_TRAJECTORIES.map((item) => {
              const selected = item.id === trajectory.id;
              const hasReasoning = item.steps.some((s) => Boolean(s.reasoning));
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => {
                    setTrajectoryId(item.id);
                    setStepIndex(0);
                    setPlaying(false);
                  }}
                  className={`flex shrink-0 items-center gap-1.5 rounded-xl border px-2.5 py-1 text-[11px] transition-all ${
                    selected
                      ? 'border-[#c8924a]/60 bg-[#c8924a]/16 text-[#f4efe6] shadow-[0_2px_10px_rgba(200,146,74,0.16)]'
                      : 'border-[#ece7de]/10 bg-[#191714] text-[#a59d90] hover:border-[#ece7de]/22 hover:text-[#ece7de]'
                  }`}
                >
                  <span className="font-semibold">{TRAJECTORY_ZH_NAME[item.id] ?? item.name}</span>
                  <span className="font-mono-tabular text-[9.5px] text-[#8f877b]">{item.stats.steps}步</span>
                  {hasReasoning && (
                    <span className="rounded bg-[#b48ad8]/18 px-1 text-[8.5px] text-[#d6b8f0]">思维链</span>
                  )}
                  <span
                    className={`rounded border px-1 text-[8.5px] ${
                      STATUS_STYLE[item.status] ?? 'border-[#ece7de]/18 text-[#a59d90]'
                    }`}
                  >
                    {STATUS_LABEL[item.status] ?? item.status}
                  </span>
                </button>
              );
            })}
          </div>
        </div>
      </div>

      {/* Main Scrollable Right Half: Top = Current Step Detail | Bottom = Loop Diagram + All Steps */}
      <div className="min-h-0 flex-1 space-y-4 overflow-y-auto p-4">
        {/* TOP SECTION: Compact Current Step Summary (Collapsed by default) */}
        <section className="rounded-2xl border border-[#c8924a]/24 bg-gradient-to-b from-[#191613] to-[#141210] p-3.5 shadow-[0_10px_28px_rgba(0,0,0,0.28)]">
          {/* Step Header & Controls */}
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-2">
              <span className="grid h-6 min-w-[24px] place-items-center rounded-lg bg-[#c8924a] px-1.5 font-mono-tabular text-[11px] font-bold text-[#141210]">
                #{step.step}
              </span>
              <span className={`text-[13.5px] font-bold ${TOOL_TONE[step.tool ?? ''] ?? 'text-[#f0ebe2]'}`}>
                {step.tool ? (TOOL_ZH_NAME[step.tool] ?? step.tool) : '格式异常'}
              </span>
              <span className="font-mono-tabular text-[10px] text-[#7f776c]">
                {step.tool ?? 'invalid_json'}
              </span>
              <span className={`rounded-md border px-2 py-0.5 text-[10px] font-medium ${phase.badgeClass}`}>
                {phase.label}
              </span>
              {step.latency != null && (
                <span className="font-mono-tabular text-[10px] text-[#8f877b]">{step.latency.toFixed(2)}s</span>
              )}
            </div>

            <div className="flex items-center gap-1">
              <button
                type="button"
                onClick={() => {
                  setPlaying(false);
                  setStepIndex(0);
                }}
                title="回到第 1 步"
                className="grid h-7 w-7 place-items-center rounded-lg border border-[#ece7de]/12 bg-[#1a1715] text-[#b8afa2] hover:border-[#ece7de]/28 hover:text-[#f4efe6]"
              >
                <RotateCcw className="h-3.5 w-3.5" />
              </button>
              <button
                type="button"
                disabled={clampedStepIdx <= 0}
                onClick={() => {
                  setPlaying(false);
                  setStepIndex((i) => Math.max(0, i - 1));
                }}
                title="上一步"
                className="grid h-7 w-7 place-items-center rounded-lg border border-[#ece7de]/12 bg-[#1a1715] text-[#b8afa2] hover:border-[#ece7de]/28 hover:text-[#f4efe6] disabled:opacity-35"
              >
                <ChevronLeft className="h-3.5 w-3.5" />
              </button>
              <button
                type="button"
                onClick={() => {
                  if (!isPlaying && clampedStepIdx >= trajectory.steps.length - 1) setStepIndex(0);
                  setPlaying(!isPlaying);
                }}
                className="inline-flex h-7 items-center gap-1 rounded-lg border border-[#c8924a]/45 bg-[#c8924a]/16 px-2.5 text-[11px] font-medium text-[#f0cb90] hover:bg-[#c8924a]/25"
              >
                {isPlaying ? <Pause className="h-3 w-3" /> : <Play className="h-3 w-3 fill-current" />}
                <span>{isPlaying ? '暂停' : '播放'}</span>
              </button>
              <button
                type="button"
                disabled={clampedStepIdx >= trajectory.steps.length - 1}
                onClick={() => {
                  setPlaying(false);
                  setStepIndex((i) => Math.min(trajectory.steps.length - 1, i + 1));
                }}
                title="下一步"
                className="grid h-7 w-7 place-items-center rounded-lg border border-[#ece7de]/12 bg-[#1a1715] text-[#b8afa2] hover:border-[#ece7de]/28 hover:text-[#f4efe6] disabled:opacity-35"
              >
                <ChevronRight className="h-3.5 w-3.5" />
              </button>
              <button
                type="button"
                onClick={() => setDetailExpanded((v) => !v)}
                className={`ml-1 inline-flex h-7 items-center gap-1 rounded-lg border px-2.5 text-[10.5px] font-medium transition-colors ${
                  detailExpanded
                    ? 'border-[#c8924a]/50 bg-[#c8924a]/18 text-[#f0cb90]'
                    : 'border-[#ece7de]/14 bg-[#1a1715] text-[#c3b9aa] hover:border-[#ece7de]/28'
                }`}
              >
                <span>{detailExpanded ? '收起详情' : '展开详情'}</span>
                {detailExpanded ? <ChevronUp className="h-3 w-3" /> : <ChevronDown className="h-3 w-3" />}
              </button>
            </div>
          </div>

          {/* Compact 1-line Purpose + Thumbnail strip */}
          <div className="mt-2 flex flex-wrap items-center justify-between gap-2 text-[11px] text-[#c3b9aa]">
            <p className="min-w-0 flex-1 truncate">
              {error ? (
                <span className="text-[#e7b0b0]">⚠ {error}</span>
              ) : (
                step.purpose ?? compact(step.args, 80)
              )}
            </p>
            {step.images.length > 0 && (
              <div className="flex shrink-0 items-center gap-1.5">
                {step.images.slice(0, 4).map((image, idx) => (
                  <button
                    key={`${image.caption}-${idx}`}
                    type="button"
                    onClick={() => setZoomedImage(image)}
                    title={`点击放大: ${image.caption}`}
                    className="group relative h-8 w-8 overflow-hidden rounded-md border border-[#ece7de]/15 bg-[#080707] hover:border-[#c8924a]/60"
                  >
                    <img src={image.src} alt={image.caption} className="h-full w-full object-cover" />
                  </button>
                ))}
              </div>
            )}
          </div>

          {/* Final reconstructed sentence — prominent once playback reaches the finish step */}
          <FinalConclusion step={step} />

          {/* Collapsible Full Details */}
          {detailExpanded && (
            <div className="mt-3 space-y-2.5 border-t border-[#ece7de]/10 pt-3">
              <div className="flex items-center gap-2 text-[10px] text-[#8f877b]">
                <Cpu className="h-3 w-3 text-[#c8924a]" />
                <span>模型：{trajectory.model}</span>
                <span>·</span>
                <span>执行者：{step.actor === 'host' ? '宿主接管' : 'Agent 模型'}</span>
              </div>

              {step.reasoning && (
                <div className="rounded-xl border border-[#b48ad8]/25 bg-[#161319] p-2.5">
                  <div className="flex items-center gap-1.5 text-[10px] font-semibold text-[#d6b8f0]">
                    <Brain className="h-3.5 w-3.5" />
                    模型推理链
                  </div>
                  <p className="mt-1 max-h-[140px] overflow-y-auto whitespace-pre-wrap text-[10.5px] leading-relaxed text-[#dcd2e8]">
                    {step.reasoning}
                  </p>
                </div>
              )}

              {step.images.length > 0 && (
                <div className="grid grid-cols-4 gap-2">
                  {step.images.map((image, idx) => (
                    <button
                      key={`${image.caption}-${idx}`}
                      type="button"
                      onClick={() => setZoomedImage(image)}
                      className="group relative overflow-hidden rounded-lg border border-[#ece7de]/10 bg-[#080707] text-left hover:border-[#c8924a]/45"
                    >
                      <img src={image.src} alt={image.caption} className="h-[84px] w-full object-contain" />
                      <span className="absolute right-1 top-1 grid h-4 w-4 place-items-center rounded bg-black/65 text-[#ece7de] opacity-0 group-hover:opacity-100">
                        <ZoomIn className="h-2.5 w-2.5" />
                      </span>
                    </button>
                  ))}
                </div>
              )}

              <div className="grid grid-cols-1 gap-2 lg:grid-cols-2">
                <div className="rounded-xl border border-[#ece7de]/10 bg-[#100f0e] p-2.5">
                  <div className="flex items-center gap-1.5 font-mono-tabular text-[10px] text-[#8f877b]">
                    <Terminal className="h-3 w-3 text-[#c8924a]" />
                    <span>调用参数</span>
                  </div>
                  <pre className="mt-1 max-h-[100px] overflow-auto whitespace-pre-wrap break-words font-mono-tabular text-[10px] leading-relaxed text-[#c3b9aa]">
                    {pretty(step.args, 600) || '—'}
                  </pre>
                </div>
                <div
                  className={`rounded-xl border p-2.5 ${
                    error ? 'border-[#c96f6f]/40 bg-[#1a1111]' : 'border-[#ece7de]/10 bg-[#100f0e]'
                  }`}
                >
                  <div className="font-mono-tabular text-[10px] text-[#8f877b]">
                    {error ? '错误反馈' : '返回结果'}
                  </div>
                  <pre
                    className={`mt-1 max-h-[100px] overflow-auto whitespace-pre-wrap break-words font-mono-tabular text-[10px] leading-relaxed ${
                      error ? 'text-[#e7b0b0]' : 'text-[#c3b9aa]'
                    }`}
                  >
                    {pretty(step.result, 800) || '—'}
                  </pre>
                </div>
              </div>
            </div>
          )}
        </section>

        {/* BOTTOM SECTION: Visual Agent Loop + All Steps */}
        <section className="rounded-2xl border border-[#ece7de]/10 bg-[#151311] p-4">
          {/* Drawn Agent Loop */}
          <div className="rounded-xl border border-[#c8924a]/20 bg-[#0f0e0d] p-3">
            <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-[10.5px]">
              <span className="flex items-center gap-1.5 font-semibold text-[#e9c080]">
                <RefreshCw className="h-3.5 w-3.5 text-[#c8924a]" />
                Agent Loop 闭环图谱（看 → 猜 → 查文献 → 验 → 记）
              </span>
              <div className="flex items-center gap-2 font-mono-tabular text-[10px] text-[#9b9387]">
                <span>第 <b className="text-[#f0cb90]">{cycleTelemetry.roundAtStep[clampedStepIdx] ?? 1}</b>/{cycleTelemetry.totalRounds} 轮</span>
                <span>·</span>
                <span>回环 <b className="text-[#9adab4]">{cycleTelemetry.loopBacks}</b> 次</span>
                {cycleTelemetry.isLoopBackStep && (
                  <span className="rounded-full border border-[#c8924a]/45 bg-[#c8924a]/16 px-2 py-[0.5px] text-[9.5px] text-[#f0cb90]">
                    ↺ 回环重查
                  </span>
                )}
              </div>
            </div>

            <div className="grid grid-cols-5 items-center gap-2">
              {CYCLE_NODES.map((node, idx) => {
                const isActive = cycleTelemetry.activeNode === node.id;
                const count = cycleTelemetry.counts[node.id];
                return (
                  <div
                    key={node.id}
                    className={`relative flex flex-col items-center rounded-xl border px-1.5 py-2 text-center transition-all ${
                      isActive
                        ? `${node.accent} ${node.activeBg}`
                        : count > 0
                          ? 'border-[#ece7de]/16 bg-[#171513] text-[#c3b9aa]'
                          : 'border-[#ece7de]/8 bg-[#131110] text-[#6f675d]'
                    }`}
                  >
                    {idx < CYCLE_NODES.length - 1 && (
                      <span className="pointer-events-none absolute -right-2.5 top-1/2 z-10 -translate-y-1/2 text-[10px] text-[#c8924a]/50">
                        →
                      </span>
                    )}
                    <div className="flex items-center gap-1">
                      <span className="font-display text-[13px] font-bold">{node.short}</span>
                      <span className="rounded bg-black/40 px-1 font-mono-tabular text-[9px]">×{count}</span>
                    </div>
                    <div className="mt-0.5 text-[9.5px] font-medium">{node.title}</div>
                  </div>
                );
              })}
            </div>

            <div className="mt-1 px-4">
              <svg viewBox="0 0 600 26" className="h-5 w-full overflow-visible">
                <defs>
                  <marker id="loop-arrow-b" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
                    <path d="M 0 1 L 10 5 L 0 9 z" fill="#c8924a" fillOpacity="0.75" />
                  </marker>
                </defs>
                <path
                  d="M 540 2 C 540 22, 60 22, 60 4"
                  fill="none"
                  stroke="#c8924a"
                  strokeOpacity={cycleTelemetry.isLoopBackStep ? '0.9' : '0.35'}
                  strokeWidth={cycleTelemetry.isLoopBackStep ? '1.8' : '1.2'}
                  strokeDasharray="4 3"
                  markerEnd="url(#loop-arrow-b)"
                />
                <path
                  d="M 300 2 C 300 14, 180 14, 180 4"
                  fill="none"
                  stroke="#8fb8d8"
                  strokeOpacity="0.45"
                  strokeWidth="1.1"
                  strokeDasharray="3 3"
                  markerEnd="url(#loop-arrow-b)"
                />
              </svg>
              <div className="-mt-1 flex items-center justify-between text-[9px] text-[#8f877b]">
                <span>↺ 假说冲突 / 局部不清 → 回跳「看」重采样</span>
                <span>↺ 文献命中新候选 → 回跳「猜」复测</span>
              </div>
            </div>
          </div>

          {/* All Steps List */}
          <div className="mt-3.5">
            <div className="mb-2 flex items-center justify-between text-[11px] font-semibold text-[#d5cec2]">
              <span>全部执行步骤（点击切换当前步骤，右侧小按钮展开返回/搜索）</span>
              <span className="font-mono-tabular text-[10px] text-[#8f877b]">
                {clampedStepIdx + 1} / {trajectory.steps.length}
              </span>
            </div>

            <div className="space-y-1.5">
              {trajectory.steps.map((item, idx) => {
                const active = idx === clampedStepIdx;
                const expanded = Boolean(expandedSteps[idx]);
                const roundNum = cycleTelemetry.roundAtStep[idx] ?? 1;
                const prevRound = idx > 0 ? cycleTelemetry.roundAtStep[idx - 1] : 0;
                const showRoundHeader = roundNum !== prevRound;
                const itemErr = (item.result as { error?: string } | null)?.error;
                const itemDocs = Array.isArray((item.result as { documents?: unknown[] } | null)?.documents)
                  ? ((item.result as {
                      documents?: { id: string; title?: string; edition?: string; snippet?: string; score?: number }[];
                    }).documents ?? [])
                  : [];
                const itemPhase = classifyStepPhase(item);

                return (
                  <React.Fragment key={`${item.step}-${idx}`}>
                    {showRoundHeader && (
                      <div className="mt-2 flex items-center justify-between rounded-lg border border-[#c8924a]/22 bg-[#c8924a]/8 px-2.5 py-1 text-[9.5px] font-medium text-[#e9c080]">
                        <span className="flex items-center gap-1">
                          <RefreshCw className="h-2.5 w-2.5" />
                          第 {roundNum} 轮闭环迭代
                        </span>
                        {roundNum > 1 && <span className="text-[8.5px] text-[#c8924a]">↺ 回环复查</span>}
                      </div>
                    )}
                    <div
                      className={`rounded-xl border transition-all ${
                        active
                          ? 'border-[#c8924a]/55 bg-[#c8924a]/10'
                          : 'border-[#ece7de]/8 bg-[#11100f] hover:border-[#ece7de]/20'
                      }`}
                    >
                      <div className="flex items-center gap-2 px-3 py-2">
                        <button
                          type="button"
                          onClick={() => {
                            setPlaying(false);
                            setStepIndex(idx);
                          }}
                          className="flex min-w-0 flex-1 items-center gap-2.5 text-left"
                        >
                          <span
                            className={`grid h-5 w-5 shrink-0 place-items-center rounded-md font-mono-tabular text-[10px] font-bold ${
                              active ? 'bg-[#c8924a] text-[#141210]' : 'bg-[#1f1c19] text-[#9b9387]'
                            }`}
                          >
                            {item.step}
                          </span>
                          <span className={`shrink-0 text-[11.5px] font-semibold ${TOOL_TONE[item.tool ?? ''] ?? 'text-[#c3b9aa]'}`}>
                            {item.tool ? (TOOL_ZH_NAME[item.tool] ?? item.tool) : '格式异常'}
                          </span>
                          <span className={`shrink-0 rounded border px-1.5 py-[0.5px] text-[9px] ${itemPhase.badgeClass}`}>
                            {itemPhase.label}
                          </span>
                          {itemDocs.length > 0 && (
                            <span className="shrink-0 rounded border border-[#6da4cc]/35 bg-[#6da4cc]/10 px-1.5 py-[0.5px] font-mono-tabular text-[9px] text-[#9ec8e6]">
                              {itemDocs.length} 文献
                            </span>
                          )}
                          <span className={`min-w-0 flex-1 truncate text-[10.5px] ${itemErr ? 'text-[#e7b0b0]' : 'text-[#8f877b]'}`}>
                            {itemErr ? itemErr : item.purpose ?? compact(item.args, 60)}
                          </span>
                        </button>

                        <button
                          type="button"
                          onClick={() => setExpandedSteps((prev) => ({ ...prev, [idx]: !prev[idx] }))}
                          title={expanded ? '收起返回/搜索详情' : '展开返回/搜索详情'}
                          className={`inline-flex shrink-0 items-center gap-1 rounded-lg border px-2 py-1 text-[9.5px] transition-colors ${
                            expanded
                              ? 'border-[#c8924a]/50 bg-[#c8924a]/18 text-[#f0cb90]'
                              : 'border-[#ece7de]/12 bg-[#181614] text-[#9b9387] hover:border-[#ece7de]/28 hover:text-[#ece7de]'
                          }`}
                        >
                          <span>{expanded ? '收起' : '展开返回'}</span>
                          {expanded ? <ChevronUp className="h-3 w-3" /> : <ChevronDown className="h-3 w-3" />}
                        </button>
                      </div>

                      {expanded && (
                        <div className="border-t border-[#ece7de]/8 bg-[#0c0b0a] px-3 py-2.5 text-[10px]">
                          {itemDocs.length > 0 && (
                            <div className="mb-2 space-y-1 border-b border-[#ece7de]/10 pb-2">
                              <div className="font-mono-tabular text-[9.5px] text-[#8fb8d8]">搜索命中 ({itemDocs.length})</div>
                              {itemDocs.map((doc) => (
                                <div key={doc.id} className="rounded-md bg-[#8fb8d8]/8 px-2 py-1 text-[#c3d9e8]">
                                  <span className="font-semibold">{doc.title || doc.id}</span>
                                  {doc.score != null && (
                                    <span className="ml-1.5 font-mono-tabular text-[9px] text-[#8fb8d8]">score {doc.score}</span>
                                  )}
                                  {doc.snippet && <div className="mt-0.5 text-[9.5px] text-[#9ec8e6]/80">{doc.snippet}</div>}
                                </div>
                              ))}
                            </div>
                          )}
                          <pre className={`max-h-[140px] overflow-auto whitespace-pre-wrap break-words font-mono-tabular text-[9.5px] leading-relaxed ${itemErr ? 'text-[#e7b0b0]' : 'text-[#b8afa2]'}`}>
                            {pretty(item.result, 1000) || '—'}
                          </pre>
                        </div>
                      )}
                    </div>
                  </React.Fragment>
                );
              })}
            </div>
          </div>
        </section>
      </div>

      {/* Image Lightbox Modal */}
      {zoomedImage && (
        <div
          role="dialog"
          aria-modal="true"
          onClick={() => setZoomedImage(null)}
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-6 backdrop-blur-sm"
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="relative max-h-[90vh] max-w-[90vw] rounded-2xl border border-[#c8924a]/35 bg-[#151311] p-3 shadow-2xl"
          >
            <button
              type="button"
              onClick={() => setZoomedImage(null)}
              className="absolute right-3 top-3 grid h-7 w-7 place-items-center rounded-lg border border-[#ece7de]/15 bg-black/60 text-[#ece7de] hover:bg-black"
            >
              <X className="h-4 w-4" />
            </button>
            <img src={zoomedImage.src} alt={zoomedImage.caption} className="max-h-[80vh] max-w-[84vw] rounded-xl bg-[#0c0b0a] object-contain" />
            <div className="mt-2 text-center font-mono-tabular text-[11px] text-[#c3b9aa]">{zoomedImage.caption}</div>
          </div>
        </div>
      )}
    </div>
  );
};
