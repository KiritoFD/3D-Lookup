import React, { useMemo, useState } from 'react';
import { Cpu, FlaskConical, Terminal } from 'lucide-react';
import {
  ACTIVE_TRAJECTORIES,
  type ActiveTrajectory,
  type ActiveTrajectoryStep,
} from '../engine/activeTrajectories';

const STATUS_STYLE: Record<string, string> = {
  resolved: 'border-[#5ea680]/45 bg-[#5ea680]/14 text-[#b7e2ca]',
  ambiguous: 'border-[#c8924a]/45 bg-[#c8924a]/14 text-[#f0cb90]',
  budget_exhausted: 'border-[#ece7de]/18 bg-[#1f1c19] text-[#c3b9aa]',
  falsified: 'border-[#c96f6f]/45 bg-[#c96f6f]/14 text-[#e7b0b0]',
  insufficient_mesh: 'border-[#ece7de]/18 bg-[#1f1c19] text-[#a59d90]',
};

const TOOL_TONE: Record<string, string> = {
  inspect: 'text-[#9adab4]',
  measure_relief: 'text-[#e9c080]',
  query_region: 'text-[#8fb8d8]',
  query_surface: 'text-[#8fb8d8]',
  query_topology: 'text-[#8fb8d8]',
  query_visibility: 'text-[#8fb8d8]',
  compare_regions: 'text-[#8fb8d8]',
  propose_hypothesis: 'text-[#c9a6e0]',
  verify_hypothesis: 'text-[#c9a6e0]',
  execute_plan: 'text-[#8fb8d8]',
  register_findings: 'text-[#f0cb90]',
  register_damage: 'text-[#e7b0b0]',
  finish: 'text-[#f4efe6]',
};

const short = (value: unknown, limit = 220) => {
  const text = JSON.stringify(value);
  if (!text) return '';
  return text.length > limit ? `${text.slice(0, limit)}…` : text;
};

const StepRow: React.FC<{
  step: ActiveTrajectoryStep;
  index: number;
  active: boolean;
  onClick: () => void;
}> = ({ step, index, active, onClick }) => {
  const error = (step.result as { error?: string } | null)?.error;
  const cached = (step.result as { cached?: boolean } | null)?.cached;
  return (
    <button
      type="button"
      onClick={onClick}
      className={`w-full border-l-2 px-2.5 py-2 text-left transition-colors ${
        active
          ? 'border-[#c8924a] bg-white/[0.05]'
          : 'border-transparent hover:bg-white/[0.025]'
      }`}
    >
      <div className="flex items-baseline gap-1.5">
        <span className="font-mono-tabular text-[10px] text-[#7f776c]">
          {String(index + 1).padStart(2, '0')}
        </span>
        <span className={`text-[11px] font-semibold ${TOOL_TONE[step.tool ?? ''] ?? 'text-[#c3b9aa]'}`}>
          {step.tool ?? 'invalid'}
        </span>
        {step.actor === 'host' && (
          <span className="border border-[#c96f6f]/40 px-1 text-[9px] text-[#e7b0b0]">host</span>
        )}
        {cached && <span className="text-[9px] text-[#8f877b]">cached</span>}
      </div>
      <div className={`mt-0.5 truncate text-[10px] ${error ? 'text-[#d99b8a]' : 'text-[#8f877b]'}`}>
        {error ? error.slice(0, 64) : (step.purpose ?? short(step.args, 60))}
      </div>
    </button>
  );
};

export const ActiveAgentView: React.FC = () => {
  const [trajectoryId, setTrajectoryId] = useState(ACTIVE_TRAJECTORIES[0]?.id ?? '');
  const [stepIndex, setStepIndex] = useState(0);

  const trajectory: ActiveTrajectory = useMemo(
    () => ACTIVE_TRAJECTORIES.find((t) => t.id === trajectoryId) ?? ACTIVE_TRAJECTORIES[0],
    [trajectoryId],
  );
  const step = trajectory.steps[Math.min(stepIndex, trajectory.steps.length - 1)];
  const stats = trajectory.stats;
  const error = (step.result as { error?: string } | null)?.error;

  return (
    <div className="flex h-full min-h-0 bg-[#11100f]">
      {/* Trajectory rail */}
      <aside className="flex w-[248px] shrink-0 flex-col border-r border-[#ece7de]/10 bg-[#141210]">
        <div className="border-b border-[#ece7de]/10 px-3.5 py-3">
          <div className="flex items-center gap-1.5 text-[11px] font-medium text-[#c8924a]">
            <FlaskConical className="h-3.5 w-3.5" />
            Active Mesh Agent
          </div>
          <p className="mt-1 text-[10px] leading-relaxed text-[#8f877b]">
            真实 Qwen4 调用与原生几何查询的逐步回放
          </p>
        </div>
        <div className="flex-1 overflow-y-auto p-2">
          {ACTIVE_TRAJECTORIES.map((item) => {
            const selected = item.id === trajectory.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => {
                  setTrajectoryId(item.id);
                  setStepIndex(0);
                }}
                className={`mb-1.5 w-full border px-2.5 py-2 text-left transition-colors ${
                  selected
                    ? 'border-[#c8924a]/45 bg-[#c8924a]/10'
                    : 'border-[#ece7de]/10 bg-[#191614] hover:border-[#ece7de]/22'
                }`}
              >
                <div className="truncate text-[11.5px] font-semibold text-[#f0ebe2]">{item.name}</div>
                <div className="mt-0.5 font-mono-tabular text-[10px] text-[#8f877b]">
                  {item.stats.steps} steps · {item.stats.images_sent} img ·{' '}
                  {item.stats.elapsed_seconds.toFixed(0)}s
                </div>
                <div className="mt-1.5 flex items-center gap-1.5">
                  <span
                    className={`border px-1.5 py-[1px] text-[9px] ${
                      STATUS_STYLE[item.status] ?? 'border-[#ece7de]/18 text-[#a59d90]'
                    }`}
                  >
                    {item.status}
                  </span>
                  <span
                    className={`px-1.5 py-[1px] text-[9px] ${
                      item.scripted
                        ? 'border border-[#c8924a]/40 text-[#e8b394]'
                        : 'border border-[#5ea680]/40 text-[#8fd7b0]'
                    }`}
                  >
                    {item.scripted ? '脚本动作' : '真实模型'}
                  </span>
                </div>
              </button>
            );
          })}
        </div>
      </aside>

      {/* Step rail */}
      <div className="flex w-[212px] shrink-0 flex-col border-r border-[#ece7de]/10 bg-[#131110]">
        <div className="border-b border-[#ece7de]/10 px-3 py-2 text-[10px] font-medium text-[#9b9387]">
          逐步轨迹
        </div>
        <div className="flex-1 overflow-y-auto">
          {trajectory.steps.map((item, index) => (
            <StepRow
              key={`${item.step}-${index}`}
              step={item}
              index={index}
              active={index === Math.min(stepIndex, trajectory.steps.length - 1)}
              onClick={() => setStepIndex(index)}
            />
          ))}
        </div>
      </div>

      {/* Detail */}
      <div className="flex min-w-0 flex-1 flex-col overflow-y-auto">
        <div className="border-b border-[#ece7de]/10 px-5 py-3.5">
          <div className="flex flex-wrap items-center gap-2">
            <span className="font-display text-sm font-semibold text-[#f4efe6]">{trajectory.name}</span>
            <span
              className={`border px-1.5 py-[1px] text-[10px] ${
                STATUS_STYLE[trajectory.status] ?? 'border-[#ece7de]/18 text-[#a59d90]'
              }`}
            >
              {trajectory.status}
            </span>
            <span className="inline-flex items-center gap-1 border border-[#ece7de]/12 px-1.5 py-[1px] text-[10px] text-[#c3b9aa]">
              <Cpu className="h-3 w-3 text-[#c8924a]" />
              {trajectory.model}
            </span>
          </div>
          <p className="mt-1.5 max-w-3xl text-[11px] leading-relaxed text-[#a59d90]">
            {trajectory.goal ?? '（无显式任务陈述）'}
          </p>
          <div className="mt-2.5 flex flex-wrap gap-x-5 gap-y-1 font-mono-tabular text-[10.5px] text-[#8f877b]">
            <span>steps <b className="text-[#e9e2d6]">{stats.steps}</b></span>
            <span>images <b className="text-[#e9e2d6]">{stats.images_sent}</b></span>
            <span>pixels <b className="text-[#e9e2d6]">{stats.pixels_sent.toLocaleString()}</b></span>
            <span>elapsed <b className="text-[#e9e2d6]">{stats.elapsed_seconds.toFixed(1)}s</b></span>
            <span>invalid <b className="text-[#e9e2d6]">{stats.invalid_or_repeated}</b></span>
            <span>geo <b className="text-[#e9e2d6]">{stats.geometry_queries ?? 0}</b></span>
            <span>loop guard <b className="text-[#e9e2d6]">{stats.loop_detected ?? 0}</b></span>
            <span>host <b className="text-[#e9e2d6]">{stats.host_escalations ?? 0}</b></span>
          </div>
          {trajectory.documents.length > 0 && (
            <div className="mt-3 border-t border-[#ece7de]/10 pt-2.5">
              <div className="text-[10px] text-[#8f877b]">
                文献出处 · {trajectory.retrievals.length} 次检索 / {trajectory.documents.length} 条返回
              </div>
              <div className="mt-1.5 flex flex-wrap gap-1.5">
                {trajectory.documents.map((doc) => (
                  <span
                    key={doc.id}
                    title={`${doc.url}\n检索于 ${doc.retrieved_at ?? '—'}\n${doc.snippet}`}
                    className="max-w-[280px] truncate border border-[#8fb8d8]/35 bg-[#8fb8d8]/10 px-1.5 py-[2px] text-[10px] text-[#b7d4e8]"
                  >
                    {doc.title || doc.id}
                    <span className="ml-1 text-[#7f776c]">{doc.edition}</span>
                  </span>
                ))}
              </div>
            </div>
          )}
          {trajectory.glyphs.length > 0 && (
            <div className="mt-3 flex flex-wrap items-center gap-1.5">
              <span className="text-[10px] text-[#8f877b]">
                已登记 {trajectory.glyphs.length} 字位
              </span>
              {trajectory.glyphs.map((glyph) => (
                <span
                  key={glyph.glyph_id}
                  title={`${glyph.glyph_id} · bbox ${glyph.bbox_1000.join(',')} · ${glyph.confidence_class}`}
                  className={`grid h-7 w-7 place-items-center border text-[15px] ${
                    glyph.observed_text
                      ? 'border-[#ece7de]/16 bg-white/[0.05] text-[#f4efe6]'
                      : 'border-[#ece7de]/10 bg-transparent text-[#6f675d]'
                  } font-glyph`}
                >
                  {glyph.observed_text ?? '□'}
                </span>
              ))}
            </div>
          )}
        </div>

        <div className="grid min-h-0 flex-1 grid-cols-1 gap-3 p-4 xl:grid-cols-[minmax(0,1fr)_minmax(320px,0.72fr)]">
          <section className="border border-[#ece7de]/10 bg-[#171513]">
            <div className="flex items-baseline justify-between border-b border-[#ece7de]/10 px-3 py-2">
              <span className="text-[11px] font-medium text-[#d5cec2]">
                第 {step.step} 步 · 决策时可见的证据
              </span>
              <span className="font-mono-tabular text-[10px] text-[#8f877b]">
                {step.images.length} 张 · {step.latency ? `${step.latency.toFixed(2)}s` : '—'}
              </span>
            </div>
            {step.images.length ? (
              <div className="grid grid-cols-2 gap-2 p-3">
                {step.images.map((image, index) => (
                  <figure key={`${image.caption}-${index}`} className="m-0">
                    <img
                      src={image.src}
                      alt={image.caption}
                      className="h-[220px] w-full border border-[#ece7de]/8 bg-[#0c0b0a] object-contain"
                    />
                    <figcaption className="mt-1 truncate text-center font-mono-tabular text-[9.5px] text-[#8f877b]">
                      {image.caption}
                    </figcaption>
                  </figure>
                ))}
              </div>
            ) : (
              <p className="px-3 py-8 text-center text-[11px] text-[#8f877b]">
                本轮无图像；几何查询结果见右侧。
              </p>
            )}
          </section>

          <section className="flex min-h-0 flex-col border border-[#ece7de]/10 bg-[#171513]">
            <div className="flex items-center gap-1.5 border-b border-[#ece7de]/10 px-3 py-2 text-[11px] font-medium text-[#d5cec2]">
              <Terminal className="h-3.5 w-3.5 text-[#c8924a]" />
              动作 / 结果
            </div>
            <div className="min-h-0 flex-1 overflow-auto px-3 py-2">
              <div className="mb-2 border border-[#ece7de]/10 bg-[#11100f] px-2 py-1.5">
                <div className="font-mono-tabular text-[10px] text-[#8f877b]">tool</div>
                <div className={`text-[12px] font-semibold ${TOOL_TONE[step.tool ?? ''] ?? 'text-[#c3b9aa]'}`}>
                  {step.tool ?? 'invalid'}
                </div>
                <div className="mt-1 font-mono-tabular text-[10px] text-[#8f877b]">args</div>
                <pre className="mt-0.5 whitespace-pre-wrap break-words text-[10.5px] leading-relaxed text-[#c3b9aa]">
                  {short(step.args, 700) || '—'}
                </pre>
              </div>
              {Array.isArray((step.result as { documents?: unknown[] } | null)?.documents) &&
                ((step.result as { documents?: unknown[] }).documents ?? []).length > 0 && (
                  <div className="mb-2 border border-[#8fb8d8]/35 bg-[#8fb8d8]/8 px-2 py-1.5">
                    <div className="font-mono-tabular text-[10px] text-[#8fb8d8]">retrieved sources</div>
                    <ul className="mt-1 space-y-1">
                      {((step.result as { documents?: { id: string; title?: string; edition?: string; url?: string; score?: number }[] })
                        .documents ?? []).map((doc) => (
                        <li key={doc.id} className="text-[10.5px] leading-relaxed text-[#c3d9e8]">
                          <span className="font-semibold">{doc.title || doc.id}</span>
                          <span className="ml-1 text-[#8f877b]">{doc.edition}</span>
                          <span className="ml-1 font-mono-tabular text-[9.5px] text-[#7f776c]">
                            {doc.url} · score {doc.score ?? '—'}
                          </span>
                        </li>
                      ))}
                    </ul>
                  </div>
                )}
              <div
                className={`border px-2 py-1.5 ${
                  error ? 'border-[#c96f6f]/35 bg-[#c96f6f]/8' : 'border-[#ece7de]/10 bg-[#11100f]'
                }`}
              >
                <div className="font-mono-tabular text-[10px] text-[#8f877b]">
                  {error ? 'error' : 'result'}
                </div>
                <pre
                  className={`mt-0.5 whitespace-pre-wrap break-words text-[10.5px] leading-relaxed ${
                    error ? 'text-[#e7b0b0]' : 'text-[#c3b9aa]'
                  }`}
                >
                  {short(step.result, 2600) || '—'}
                </pre>
              </div>
            </div>
          </section>
        </div>
      </div>
    </div>
  );
};
