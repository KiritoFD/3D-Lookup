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
  model: '视觉读片',
  guard: '证据核验',
};

const STATUS_LABELS: Record<DirectorStep['status'], { text: string; color: string }> = {
  ok: { text: '已记录', color: 'text-[#9b9387]' },
  optimized_gain: { text: '核验增益', color: 'text-[#7ec7a0]' },
  rejected_guarded: { text: '已拦截', color: 'text-[#df8f86]' },
  unresolved: { text: '未决保留', color: 'text-[#e9c080]' },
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
        <h2 className="text-sm font-semibold text-[#f0ebe2]">有界取证状态机与固定轨迹回放</h2>
        <p className="mt-1 text-xs leading-relaxed text-[#a59d90]">
          宿主控制原网格重采样、四分支门控与二轮熔断上限；可对照场景默认流程，或任选下方 {trajectories.length} 条固定记录轨迹逐步复核视角、光照与面片绑定。
        </p>
      </div>

      {/* Exemplar Trajectory Switcher (T1–T10 + Scenario Default) */}
      <div>
        <div className="mb-1.5 flex items-center justify-between gap-2 text-[11px] text-[#9b9387]">
          <span>固定取证轨迹（{trajectories.length} 条）</span>
          <span className="font-mono-tabular text-[#c8924a] truncate">
            {activeTraj ? activeTraj.branchTag : '当前场景基线对照'}
          </span>
        </div>

        <button
          type="button"
          onClick={() => onSelectTrajectory(null)}
          className={`mb-1.5 flex w-full items-center justify-between border px-2.5 py-1.5 text-left text-[11px] font-medium transition-colors ${
            activeTrajectoryId === null
              ? 'border-[#c8924a]/60 bg-[#26231f] text-[#f0ebe2]'
              : 'border-[#ece7de]/10 bg-[#11100f] text-[#9b9387] hover:border-[#ece7de]/20 hover:text-[#ece7de]'
          }`}
        >
          <span>当前碑刻默认循环（支持优化版 / 基线版切换）</span>
          <span className="font-mono-tabular text-[10px] text-[#8f877b]">默认</span>
        </button>

        <div className="grid grid-cols-2 gap-1 border border-[#ece7de]/10 bg-[#11100f] p-1">
          {trajectories.map((traj) => {
            const selected = activeTrajectoryId === traj.id;
            return (
              <button
                key={traj.id}
                type="button"
                onClick={() => onSelectTrajectory(traj)}
                title={`${traj.code} · ${traj.name}`}
                className={`flex items-center justify-between gap-1.5 px-2 py-1.5 text-left text-[11px] transition-colors ${
                  selected
                    ? 'bg-[#c8924a]/20 text-[#f0cb90] font-medium'
                    : 'text-[#a59d90] hover:bg-[#1e1c19] hover:text-[#ece7de]'
                }`}
              >
                <span className="truncate">{traj.shortLabel}</span>
                <span className="font-mono-tabular text-[10px] text-[#7d7569] shrink-0">
                  {traj.steps.length}步
                </span>
              </button>
            );
          })}
        </div>
      </div>

      {activeTraj ? (
        <div className="border border-[#c8924a]/30 bg-[#1d1a15] p-3 text-xs">
          <div className="flex items-center justify-between gap-2">
            <span className="font-mono-tabular font-semibold text-[#e9c080]">
              {activeTraj.code} · {activeTraj.contextTemplate}
            </span>
            <span className="font-mono-tabular text-[11px] text-[#9b9387] shrink-0">
              {activeTraj.steps.length} 步记录
            </span>
          </div>
          <div className="mt-1 font-medium text-[#f0ebe2]">{activeTraj.name}</div>
          <p className="mt-1 text-[11px] leading-relaxed text-[#c6bfb3]">{activeTraj.summary}</p>
        </div>
      ) : (
        <div className="grid grid-cols-2 gap-1 border border-[#ece7de]/10 bg-[#11100f] p-1">
          <button
            type="button"
            onClick={() => onChangeEngineVersion('optimized')}
            className={`px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap ${
              engineVersion === 'optimized'
                ? 'bg-[#26231f] text-[#f0ebe2]'
                : 'text-[#9b9387] hover:text-[#ece7de]'
            }`}
          >
            优化版流程
          </button>
          <button
            type="button"
            onClick={() => onChangeEngineVersion('baseline')}
            className={`px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap ${
              engineVersion === 'baseline'
                ? 'bg-[#26231f] text-[#f0ebe2]'
                : 'text-[#9b9387] hover:text-[#ece7de]'
            }`}
          >
            基线版流程
          </button>
        </div>
      )}

      {/* Playback controls */}
      <div className="flex items-center gap-2">
        <button
          type="button"
          onClick={onTogglePlay}
          className="inline-flex flex-1 items-center justify-center gap-1.5 bg-[#c8924a] px-3 py-2 text-xs font-semibold text-[#141210] transition-colors hover:bg-[#d6a25c] whitespace-nowrap"
        >
          {isPlaying ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
          <span>{isPlaying ? '暂停回放' : '顺序回放'}</span>
        </button>
        <button
          type="button"
          onClick={onStepForward}
          className="inline-flex items-center gap-1 border border-[#ece7de]/14 bg-[#1f1c19] px-3 py-2 text-xs font-medium text-[#ece7de] transition-colors hover:bg-[#2a2621] whitespace-nowrap"
        >
          <span>下一步</span>
          <ChevronRight className="h-3.5 w-3.5" />
        </button>
        <button
          type="button"
          onClick={onReset}
          aria-label="重置轨迹"
          className="inline-flex items-center justify-center border border-[#ece7de]/14 bg-[#1f1c19] p-2 text-[#9b9387] transition-colors hover:text-[#f0ebe2]"
        >
          <RotateCcw className="h-3.5 w-3.5" />
        </button>
      </div>

      {/* Active Step Detail Card */}
      {activeStep && (
        <div className="border border-[#ece7de]/12 bg-[#1c1a17] p-3.5">
          <div className="flex items-center justify-between gap-2 text-[11px] text-[#9b9387]">
            <span className="font-mono-tabular truncate">
              第 {activeStep.step}/{steps.length} 步 · {ACTOR_LABELS[activeStep.actor]} · {activeStep.tool}
            </span>
            <span className={`font-medium shrink-0 ${STATUS_LABELS[activeStep.status].color}`}>
              {STATUS_LABELS[activeStep.status].text}
            </span>
          </div>

          <h3 className="mt-1.5 text-sm font-semibold text-[#f0ebe2]">{activeStep.title}</h3>
          <p className="mt-1.5 text-xs leading-relaxed text-[#cfc8bc]">{activeStep.summary}</p>

          {activeStep.evidenceBinding && (
            <div className="mt-3 border-t border-[#ece7de]/10 pt-2.5 font-mono-tabular text-[11px] text-[#9b9387]">
              <div className="flex justify-between">
                <span>视图编号</span>
                <span className="text-[#ece7de]">{activeStep.viewId}</span>
              </div>
              <div className="mt-1 flex justify-between">
                <span>采样面片与索引</span>
                <span className="text-[#ece7de]">
                  {activeStep.evidenceBinding.faceCount.toLocaleString()} · #
                  {activeStep.evidenceBinding.sampleFaceId}
                </span>
              </div>
              <div className="mt-1 flex justify-between">
                <span>重心坐标与摘要</span>
                <span className="text-[#ece7de]">
                  ({activeStep.evidenceBinding.barycentric[0]}, {activeStep.evidenceBinding.barycentric[1]}) ·{' '}
                  {activeStep.evidenceBinding.shaPrefix}
                </span>
              </div>
            </div>
          )}
        </div>
      )}

      {/* Full Step List */}
      <div className="flex flex-col divide-y divide-[#ece7de]/6 border-t border-[#ece7de]/10">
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
                isCurrent ? 'bg-[#c8924a]/14' : 'hover:bg-[#ece7de]/[0.03]'
              }`}
            >
              <div className="min-w-0 flex-1">
                <div className="flex items-center gap-2 text-[11px] text-[#9b9387]">
                  <span className="font-mono-tabular">{String(s.step).padStart(2, '0')}.</span>
                  <span>{ACTOR_LABELS[s.actor]}</span>
                  <span aria-hidden="true">·</span>
                  <span className="truncate font-mono-tabular">{s.phase}</span>
                </div>
                <div
                  className={`mt-0.5 truncate text-xs font-medium ${
                    isCurrent
                      ? 'text-[#f0ebe2]'
                      : isPast
                        ? 'text-[#d2cbc0]'
                        : 'text-[#847c70]'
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
