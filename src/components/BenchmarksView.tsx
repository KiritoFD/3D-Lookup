import React, { useState } from 'react';
import {
  OPTIMIZATION_BENCHMARKS,
  REPO_EMPIRICAL_GAP_PROBE,
  REPO_EMPIRICAL_SUBTRACTIVE_DAMAGE,
} from '../engine/directorData';
import type { CalibratedSpecimenSpec } from '../engine/calibratedDataset36';
import type { ScenarioId } from '../engine/types';
import { AgentBenchmarkPanel } from './AgentBenchmarkPanel';
import { SurveyReportPanel } from './SurveyReportPanel';

interface BenchmarksViewProps {
  onLaunchScenario: (scenarioId: ScenarioId) => void;
  onInspectSpecimen?: (spec: CalibratedSpecimenSpec) => void;
  onOpenLoop?: () => void;
}

export const BenchmarksView: React.FC<BenchmarksViewProps> = ({
  onLaunchScenario,
  onInspectSpecimen,
  onOpenLoop,
}) => {
  const [subView, setSubView] = useState<'agent_bench' | 'survey' | 'benchmarks'>('agent_bench');

  return (
    <div className="h-full overflow-y-auto bg-[#0e1115]">
      <div className="mx-auto max-w-[1160px] px-6 py-8 md:px-10">
        <div className="flex flex-col gap-4 border-b border-white/8 pb-6 md:flex-row md:items-end md:justify-between">
          <div className="max-w-2xl">
            <p className="text-xs font-medium text-[#d99b43]">
              Stele3D-Bench v4（36 份历代馆藏碑刻 · SHA-256 锁定 GT） · v2 → v3 → v4 实时三方对照
            </p>
            <h1 className="mt-1.5 text-2xl font-semibold tracking-tight text-[#f8fafc] md:text-3xl">
              {subView === 'agent_bench'
                ? 'Stele3D-Bench v4：36 碑自主二轮闭环实测与可靠 GT 审计台'
                : subView === 'survey'
                  ? '3D 碑帖读取与修复方法调研报告及闭环空白定位'
                  : '四项核心算法优化与真实减材残损回归对照'}
            </h1>
            <div className="mt-4 inline-flex flex-wrap border border-white/10 bg-[#141920] p-1">
              <button
                type="button"
                onClick={() => setSubView('agent_bench')}
                className={`px-3.5 py-1.5 text-xs font-medium transition-colors whitespace-nowrap ${
                  subView === 'agent_bench'
                    ? 'bg-[#d99b43] text-[#0e1115] font-semibold'
                    : 'text-[#94a3b8] hover:text-[#f8fafc]'
                }`}
              >
                Stele3D-Bench v4 (36 碑锁定 GT)
              </button>
              <button
                type="button"
                onClick={() => setSubView('survey')}
                className={`px-3.5 py-1.5 text-xs font-medium transition-colors whitespace-nowrap ${
                  subView === 'survey'
                    ? 'bg-[#d99b43] text-[#0e1115] font-semibold'
                    : 'text-[#94a3b8] hover:text-[#f8fafc]'
                }`}
              >
                3D 碑帖调研与空白分析
              </button>
              <button
                type="button"
                onClick={() => setSubView('benchmarks')}
                className={`px-3.5 py-1.5 text-xs font-medium transition-colors whitespace-nowrap ${
                  subView === 'benchmarks'
                    ? 'bg-[#d99b43] text-[#0e1115] font-semibold'
                    : 'text-[#94a3b8] hover:text-[#f8fafc]'
                }`}
              >
                底层几何算法基准
              </button>
            </div>
          </div>
          <div className="flex flex-wrap gap-2 shrink-0">
            {onOpenLoop && (
              <button
                type="button"
                onClick={onOpenLoop}
                className="bg-[#d99b43] px-4 py-2 text-xs font-semibold text-[#0e1115] transition-colors hover:bg-[#e5aa52] whitespace-nowrap"
              >
                进入半字磨蚀反证闭环
              </button>
            )}
            <button
              type="button"
              onClick={() => onLaunchScenario('weathered_damaged')}
              className="border border-white/12 bg-[#181d25] px-4 py-2 text-xs font-medium text-[#e6eaf0] transition-colors hover:bg-[#222833] whitespace-nowrap"
            >
              在 3D 视口查验残损曲碑
            </button>
          </div>
        </div>

        {subView === 'agent_bench' ? (
          <div className="pt-6">
            <AgentBenchmarkPanel onInspectSpecimen={onInspectSpecimen} />
          </div>
        ) : subView === 'survey' ? (
          <div className="pt-6">
            <SurveyReportPanel />
          </div>
        ) : (
          <>
        {/* 4-column summary KPI strip */}
        <div className="grid grid-cols-2 gap-6 border-b border-white/8 py-7 md:grid-cols-4">
          <div>
            <div className="text-xs text-[#8b96a6]">曲碑去趋势门控适配</div>
            <div className="font-mono-tabular mt-1.5 text-2xl font-semibold text-[#3fb97f]">
              0% → 100%
            </div>
            <div className="mt-1 text-xs text-[#7b8796]">base_z 残差替代整幅平面门槛</div>
          </div>
          <div>
            <div className="text-xs text-[#8b96a6]">主动视角预览算力</div>
            <div className="font-mono-tabular mt-1.5 text-2xl font-semibold text-[#d99b43]">
              −37.1%
            </div>
            <div className="mt-1 text-xs text-[#7b8796]">64px 粗筛 → 112px Top-K 精算</div>
          </div>
          <div>
            <div className="text-xs text-[#8b96a6]">三类减材损伤召回</div>
            <div className="font-mono-tabular mt-1.5 text-2xl font-semibold text-[#f1f5f9]">
              3 / 3
            </div>
            <div className="mt-1 text-xs text-[#7b8796]">掉块缺面 · 细裂纹 · 新增浅剥落</div>
          </div>
          <div>
            <div className="text-xs text-[#8b96a6]">原网格空洞反证捕获</div>
            <div className="font-mono-tabular mt-1.5 text-2xl font-semibold text-[#f1f5f9]">
              226 / 226
            </div>
            <div className="mt-1 text-xs text-[#7b8796]">0 误报 · 252.9ms 区分渲染漏采</div>
          </div>
        </div>

        {/* Section 1: Concrete Code Optimizations Table */}
        <section className="border-b border-white/8 py-8">
          <div className="mb-4">
            <h2 className="text-lg font-semibold text-[#f1f5f9]">
              01. 本轮 Agent 核心代码优化清单
            </h2>
            <p className="mt-1 text-xs text-[#8b96a6]">
              所有改动均严格遵循保守取证契约：宿主仅产出可回放的原生三角面几何证据，不修改输入网格、不自动猜字。
            </p>
          </div>

          <div className="overflow-x-auto border border-white/8 bg-[#13171d]">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-white/8 bg-[#181d25] text-[11px] text-[#8b96a6]">
                  <th className="px-4 py-3 font-medium">优化模块</th>
                  <th className="px-4 py-3 font-medium">评估维度</th>
                  <th className="px-4 py-3 font-medium">基线表现</th>
                  <th className="px-4 py-3 font-medium">优化后表现</th>
                  <th className="px-4 py-3 font-medium">核心收益</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-white/6">
                {OPTIMIZATION_BENCHMARKS.map((row) => (
                  <tr key={row.module + row.metric} className="hover:bg-white/[0.02]">
                    <td className="px-4 py-3 font-mono-tabular text-[#d99b43] whitespace-nowrap">
                      {row.module}
                    </td>
                    <td className="px-4 py-3 text-[#e6eaf0]">{row.metric}</td>
                    <td className="px-4 py-3 font-mono-tabular text-[#8b96a6]">{row.baseline}</td>
                    <td className="px-4 py-3 font-mono-tabular text-[#f1f5f9]">{row.optimized}</td>
                    <td className="px-4 py-3 font-mono-tabular font-semibold text-[#3fb97f] whitespace-nowrap">
                      {row.delta}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        {/* Section 2: Empirical Benchmark Charts (2-Column Split) */}
        <section className="grid grid-cols-1 gap-8 py-8 lg:grid-cols-2">
          {/* Left: Subtractive Multi-Channel Damage IoU */}
          <div className="border border-white/8 bg-[#13171d] p-5">
            <h2 className="text-base font-semibold text-[#f1f5f9]">
              02. 三类减材残损通道分割 IoU 对比
            </h2>
            <p className="mt-1 text-xs text-[#8b96a6]">
              基线 vs. 优化版独立通道（掉块缺面 / 细裂纹槽 / 表层浅剥落）
            </p>

            <div className="mt-5 flex flex-col gap-5">
              {REPO_EMPIRICAL_SUBTRACTIVE_DAMAGE.map((item) => (
                <div key={item.label} className="flex flex-col gap-1.5">
                  <div className="flex items-baseline justify-between gap-2 text-xs">
                    <span className="font-medium text-[#e6eaf0]">{item.label}</span>
                    <span className="font-mono-tabular text-xs text-[#3fb97f]">
                      {item.baselineIou.toFixed(3)} → {item.optimizedIou.toFixed(3)}
                    </span>
                  </div>
                  <div className="flex flex-col gap-1">
                    <div className="flex items-center gap-2">
                      <span className="w-8 text-[10px] text-[#7b8796]">基线</span>
                      <div className="h-1.5 flex-1 bg-[#1e242e]">
                        <div
                          className="h-full bg-[#64748b]"
                          style={{ width: `${Math.max(1.5, item.baselineIou * 100)}%` }}
                        />
                      </div>
                    </div>
                    <div className="flex items-center gap-2">
                      <span className="w-8 text-[10px] text-[#d99b43]">优化</span>
                      <div className="h-1.5 flex-1 bg-[#1e242e]">
                        <div
                          className="h-full bg-[#3fb97f]"
                          style={{ width: `${Math.max(1.5, item.optimizedIou * 100)}%` }}
                        />
                      </div>
                    </div>
                  </div>
                  <div className="text-[11px] text-[#7b8796]">{item.note}</div>
                </div>
              ))}
            </div>
          </div>

          {/* Right: Source Mesh Gap Probe benchmark */}
          <div className="border border-white/8 bg-[#13171d] p-5">
            <h2 className="text-base font-semibold text-[#f1f5f9]">
              03. 缺面空洞原网格反证 vs. 多倍放大光栅
            </h2>
            <p className="mt-1 text-xs text-[#8b96a6]">
              来源：gap_verification_seed1723.json · 226 例主视图不可分辨细面压力测试（0 误报）
            </p>

            <div className="mt-5 flex flex-col gap-3.5">
              {REPO_EMPIRICAL_GAP_PROBE.map((item) => {
                const pct = (item.caught / item.total) * 100;
                const isProbe = item.arm.includes('source_probe');
                return (
                  <div key={item.arm} className="flex flex-col gap-1">
                    <div className="flex items-baseline justify-between gap-2 text-xs">
                      <span className={isProbe ? 'font-semibold text-[#f8fafc]' : 'text-[#cbd5e1]'}>
                        {item.arm}
                      </span>
                      <span className="font-mono-tabular text-xs text-[#e6eaf0]">
                        {item.caught}/{item.total} · {item.ms.toFixed(1)} ms
                      </span>
                    </div>
                    <div className="h-2 w-full bg-[#1e242e]">
                      <div
                        className="h-full transition-all duration-300"
                        style={{
                          width: `${Math.max(1.5, pct)}%`,
                          backgroundColor: isProbe ? '#3fb97f' : '#5aa7e8',
                        }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </section>

        {/* Section 3: Open-Mesh Opposite Surface Deduplication */}
        <section className="border border-white/8 bg-[#13171d] p-5">
          <div className="flex flex-col gap-4 md:flex-row md:items-center md:justify-between">
            <div>
              <h2 className="text-base font-semibold text-[#f1f5f9]">
                04. 真实元谧墓志（999,999 面开放单面网格）正反面同源去重
              </h2>
              <p className="mt-1 text-xs leading-relaxed text-[#94a3b8]">
                来源：yuanmi_opposite_surface.json · 开启 surface_identity 去重后，正面绕向朝外率 99.78%，背面 102,388 个共面叠影像素被自动施加蓝灰遮罩，镜像重复声明由 1 降至 0，同时保留对独立真实背面铭文的查验权。
              </p>
            </div>
            <button
              type="button"
              onClick={() => onLaunchScenario('yuanmi_open_mesh')}
              className="border border-white/14 bg-[#1d232d] px-4 py-2 text-xs font-medium text-[#f1f5f9] transition-colors hover:bg-[#27303d] whitespace-nowrap shrink-0"
            >
              在 3D 视口查看开放网格
            </button>
          </div>
        </section>
          </>
        )}
      </div>
    </div>
  );
};
