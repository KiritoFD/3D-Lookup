import React from 'react';
import { ChevronRight, Pause, Play, RotateCcw } from 'lucide-react';
import type { AgentEngineVersion, DirectorStep, ExemplarTrajectory } from '../engine/types';

interface DirectorPanelProps {
  steps: DirectorStep[];
  currentStepIdx: number;
  isPlaying: boolean;
  engineVersion: AgentEngineVersion;
  activeTrajectoryId: string | null;
  trajectories: ExemplarTrajectory[];
  onSelectTrajectory: (traj: ExemplarTrajectory | null) => void;
  onChangeEngineVersion: (v: AgentEngineVersion) => void;
  onSelectStep: (idx: number) => void;
  onTogglePlay: () => void;
  onStepForward: () => void;
  onReset: () => void;
}

const ACTOR_LABELS: Record<DirectorStep['actor'], string> = {
  host: '宿主调度',
  model: '视觉模型',
  guard: '证据护栏',
};

const STATUS_LABELS: Record<DirectorStep['status'], { text: string; color: string }> = {
  ok: { text: '已通过', color: 'text-[#94a3b8]' },
  optimized_gain: { text: '优化增益', color: 'text-[#3fb97f]' },
  rejected_guarded: { text: '已拦截', color: 'text-[#e62c96]' },
  unresolved: { text: '未解决', color: 'text-[#e89b33]' },
};

export const DirectorPanel: React.FC<DirectorPanelProps> = ({
  steps,
  currentStepIdx,
  isPlaying,
  engineVersion,
  activeTrajectoryId,
  trajectories,
  onSelectTrajectory,
  onChangeEngineVersion,
  onSelectStep,
  onTogglePlay,
  onStepForward,
  onReset,
}) => {
  const activeStep = steps[Math.min(currentStepIdx, steps.length - 1)];
  const activeTraj = trajectories.find((t) => t.id === activeTrajectoryId) ?? null;

  return (
    <div className="flex flex-col gap-4 p-4">
      <div>
        <h2 className="text-sm font-semibold text-[#f1f5f9]">
          有界取证循环 (Bounded Director v2)
        </h2>
        <p className="mt-1 text-xs leading-relaxed text-[#94a3b8]">
          宿主掌握三维原网格采样、四分支自适应门控与最多 2 轮熔断；可切换场景默认或 5 条典型多轮示例轨迹。
        </p>
      </div>

      {/* Exemplar Trajectory Switcher */}
      <div>
        <div className="mb-1.5 flex items-center justify-between text-[11px] text-[#8b96a6]">
          <span>回放轨迹选择</span>
          <span className="font-mono-tabular text-[#d99b43]">
            {activeTraj ? activeTraj.branchTag : '场景基线 / 优化对比'}
          </span>
        </div>
        <div className="grid grid-cols-3 gap-1 border border-white/8 bg-[#0e1115] p-1">
          <button
            type="button"
            onClick={() => onSelectTrajectory(null)}
            className={`px-2 py-1.5 text-[11px] font-medium transition-colors whitespace-nowrap truncate ${
              activeTrajectoryId === null
                ? 'bg-[#222833] text-[#f8fafc]'
                : 'text-[#8b96a6] hover:text-[#e6eaf0]'
            }`}
          >
            场景默认
          </button>
          {trajectories.map((traj) => {
            const selected = activeTrajectoryId === traj.id;
            return (
              <button
                key={traj.id}
                type="button"
                onClick={() => onSelectTrajectory(traj)}
                title={traj.name}
                className={`px-2 py-1.5 text-[11px] font-medium transition-colors whitespace-nowrap truncate ${
                  selected
                    ? 'bg-[#d99b43]/22 text-[#f2c376]'
                    : 'text-[#8b96a6] hover:text-[#e6eaf0]'
                }`}
              >
                {traj.shortLabel}
              </button>
            );
          })}
        </div>
      </div>

      {activeTraj ? (
        <div className="border border-[#d99b43]/30 bg-[#d99b43]/8 p-3 text-xs">
          <div className="flex items-center justify-between gap-2">
            <span className="font-mono-tabular font-semibold text-[#f2c376]">
              {activeTraj.code} · {activeTraj.contextTemplate}
            </span>
            <span className="font-mono-tabular text-[11px] text-[#94a3b8]">
              {activeTraj.steps.length} 步闭环
            </span>
          </div>
          <div className="mt-1 font-medium text-[#f1f5f9]">{activeTraj.name}</div>
          <p className="mt-1 text-[11px] leading-relaxed text-[#cbd5e1]">{activeTraj.summary}</p>
        </div>
      ) : (
        /* Engine version comparison switch */
        <div className="grid grid-cols-2 gap-1 bg-[#0e1115] p-1 border border-white/8">
          <button
            type="button"
            onClick={() => onChangeEngineVersion('optimized')}
            className={`px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap ${
              engineVersion === 'optimized'
                ? 'bg-[#222833] text-[#f8fafc]'
                : 'text-[#8b96a6] hover:text-[#e6eaf0]'
            }`}
          >
            优化版 Stele3D
          </button>
          <button
            type="button"
            onClick={() => onChangeEngineVersion('baseline')}
            className={`px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap ${
              engineVersion === 'baseline'
                ? 'bg-[#222833] text-[#f8fafc]'
                : 'text-[#8b96a6] hover:text-[#e6eaf0]'
            }`}
          >
            基线版 Stele3D
          </button>
        </div>
      )}

      {/* Playback controls */}
      <div className="flex items-center gap-2">
        <button
          type="button"
          onClick={onTogglePlay}
          className="inline-flex flex-1 items-center justify-center gap-1.5 bg-[#d99b43] px-3 py-2 text-xs font-semibold text-[#0e1115] transition-colors hover:bg-[#e5aa52] whitespace-nowrap"
        >
          {isPlaying ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
          <span>{isPlaying ? '暂停演进' : '自动演进'}</span>
        </button>
        <button
          type="button"
          onClick={onStepForward}
          className="inline-flex items-center gap-1 border border-white/12 bg-[#1a2029] px-3 py-2 text-xs font-medium text-[#e6eaf0] transition-colors hover:bg-[#232b37] whitespace-nowrap"
        >
          <span>下一步</span>
          <ChevronRight className="h-3.5 w-3.5" />
        </button>
        <button
          type="button"
          onClick={onReset}
          aria-label="重置轨迹"
          className="inline-flex items-center justify-center border border-white/12 bg-[#1a2029] p-2 text-[#94a3b8] transition-colors hover:text-[#f1f5f9]"
        >
          <RotateCcw className="h-3.5 w-3.5" />
        </button>
      </div>

      {/* Active Step Detail Card */}
      {activeStep && (
        <div className="border border-white/10 bg-[#181d25] p-3.5">
          <div className="flex items-center justify-between gap-2 text-[11px] text-[#8b96a6]">
            <span className="font-mono-tabular">
              步骤 {activeStep.step}/{steps.length} · {ACTOR_LABELS[activeStep.actor]} · {activeStep.tool}
            </span>
            <span className={`font-medium ${STATUS_LABELS[activeStep.status].color}`}>
              {STATUS_LABELS[activeStep.status].text}
            </span>
          </div>

          <h3 className="mt-1.5 text-sm font-semibold text-[#f1f5f9]">{activeStep.title}</h3>
          <p className="mt-1.5 text-xs leading-relaxed text-[#cbd5e1]">{activeStep.summary}</p>

          {activeStep.evidenceBinding && (
            <div className="mt-3 border-t border-white/8 pt-2.5 font-mono-tabular text-[11px] text-[#94a3b8]">
              <div className="flex justify-between">
                <span>视图绑定</span>
                <span className="text-[#e6eaf0]">{activeStep.viewId}</span>
              </div>
              <div className="mt-1 flex justify-between">
                <span>采样面片 / 示例 ID</span>
                <span className="text-[#e6eaf0]">
                  {activeStep.evidenceBinding.faceCount.toLocaleString()} · #
                  {activeStep.evidenceBinding.sampleFaceId}
                </span>
              </div>
              <div className="mt-1 flex justify-between">
                <span>重心坐标 (u, v) / SHA</span>
                <span className="text-[#e6eaf0]">
                  ({activeStep.evidenceBinding.barycentric[0]}, {activeStep.evidenceBinding.barycentric[1]}) ·{' '}
                  {activeStep.evidenceBinding.shaPrefix}
                </span>
              </div>
            </div>
          )}
        </div>
      )}

      {/* Full Step List */}
      <div className="flex flex-col divide-y divide-white/6 border-t border-white/8">
        {steps.map((s, idx) => {
          const isCurrent = idx === currentStepIdx;
          const isPast = idx < currentStepIdx;
          const st = STATUS_LABELS[s.status];
          return (
            <button
              key={s.step}
              type="button"
              onClick={() => onSelectStep(idx)}
              className={`flex w-full items-start justify-between gap-3 py-2.5 px-2 text-left transition-colors ${
                isCurrent ? 'bg-[#d99b43]/12' : 'hover:bg-white/[0.03]'
              }`}
            >
              <div className="min-w-0 flex-1">
                <div className="flex items-center gap-2 text-[11px] text-[#8b96a6]">
                  <span className="font-mono-tabular">{String(s.step).padStart(2, '0')}.</span>
                  <span>{ACTOR_LABELS[s.actor]}</span>
                  <span aria-hidden="true">·</span>
                  <span className="truncate font-mono-tabular">{s.phase}</span>
                </div>
                <div
                  className={`mt-0.5 truncate text-xs font-medium ${
                    isCurrent
                      ? 'text-[#f8fafc]'
                      : isPast
                        ? 'text-[#cbd5e1]'
                        : 'text-[#7b8796]'
                  }`}
                >
                  {s.title}
                </div>
              </div>
              <span className={`shrink-0 text-[11px] font-medium ${st.color}`}>{st.text}</span>
            </button>
          );
        })}
      </div>
    </div>
  );
};
