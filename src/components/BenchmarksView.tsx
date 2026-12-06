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
  const [subView, setSubView] = useState<'survey' | 'agent_bench' | 'benchmarks'>('survey');

  return (
    <div className="h-full overflow-y-auto bg-[#11100f]">
      <div className="mx-auto max-w-[1180px] px-6 py-8 md:px-10">
        <div className="flex flex-col gap-4 border-b border-[#ece7de]/10 pb-6 md:flex-row md:items-end md:justify-between">
          <div className="max-w-2xl">
            <p className="text-xs font-medium text-[#c8924a]">
              Stele3D 学术调研与实测评测
            </p>
            <h1 className="mt-1.5 text-2xl font-semibold tracking-tight text-[#f4efe6] md:text-3xl">
              {subView === 'survey'
                ? '三维碑刻识读、修复与主动视点相关工作调研'
                : subView === 'agent_bench'
                  ? 'Stele3D-Bench v4：36 通馆藏碑刻跨代评测与锁定真值审计'
                  : '底层几何算法优化与减材残损回归对照'}
            </h1>
            <div className="mt-4 inline-flex flex-wrap border border-[#ece7de]/12 bg-[#171513] p-1">
              <button
                type="button"
                onClick={() => setSubView('survey')}
                className={`px-3.5 py-1.5 text-xs font-medium transition-colors whitespace-nowrap ${
                  subView === 'survey'
                    ? 'bg-[#c8924a] text-[#141210] font-semibold'
                    : 'text-[#a59d90] hover:text-[#f0ebe2]'
                }`}
              >
                相关工作深度调研
              </button>
              <button
                type="button"
                onClick={() => setSubView('agent_bench')}
                className={`px-3.5 py-1.5 text-xs font-medium transition-colors whitespace-nowrap ${
                  subView === 'agent_bench'
                    ? 'bg-[#c8924a] text-[#141210] font-semibold'
                    : 'text-[#a59d90] hover:text-[#f0ebe2]'
                }`}
              >
                36 碑锁定真值评测
              </button>
              <button
                type="button"
                onClick={() => setSubView('benchmarks')}
                className={`px-3.5 py-1.5 text-xs font-medium transition-colors whitespace-nowrap ${
                  subView === 'benchmarks'
                    ? 'bg-[#c8924a] text-[#141210] font-semibold'
                    : 'text-[#a59d90] hover:text-[#f0ebe2]'
                }`}
              >
                底层几何回归基准
              </button>
            </div>
          </div>
          <div className="flex flex-wrap gap-2 shrink-0">
            {onOpenLoop && (
              <button
                type="button"
                onClick={onOpenLoop}
                className="bg-[#c8924a] px-4 py-2 text-xs font-semibold text-[#141210] transition-colors hover:bg-[#d6a25c] whitespace-nowrap"
              >
                打开半字反证闭环
              </button>
            )}
            <button
              type="button"
              onClick={() => onLaunchScenario('severe_compound_damage')}
              className="border border-[#ece7de]/14 bg-[#1c1a17] px-4 py-2 text-xs font-medium text-[#ece7de] transition-colors hover:bg-[#27231e] whitespace-nowrap"
            >
              在三维视口查验重度残碑
            </button>
          </div>
        </div>

        {subView === 'survey' ? (
          <div className="pt-6">
            <SurveyReportPanel />
          </div>
        ) : subView === 'agent_bench' ? (
          <div className="pt-6">
            <AgentBenchmarkPanel onInspectSpecimen={onInspectSpecimen} />
          </div>
        ) : (
          <>
            {/* 4-column summary KPI strip */}
            <div className="grid grid-cols-2 gap-6 border-b border-[#ece7de]/10 py-7 md:grid-cols-4">
              <div>
                <div className="text-xs text-[#9b9387]">曲碑去趋势门控适配</div>
                <div className="font-mono-tabular mt-1.5 text-2xl font-semibold text-[#7ec7a0]">
                  0% → 100%
                </div>
                <div className="mt-1 text-xs text-[#847c70]">局部基面残差替代整幅平面阈值</div>
              </div>
              <div>
                <div className="text-xs text-[#9b9387]">主动视角预览像素量</div>
                <div className="font-mono-tabular mt-1.5 text-2xl font-semibold text-[#e9c080]">
                  −37.1%
                </div>
                <div className="mt-1 text-xs text-[#847c70]">64px 粗筛后对前列 112px 精算</div>
              </div>
              <div>
                <div className="text-xs text-[#9b9387]">三类减材损伤召回</div>
                <div className="font-mono-tabular mt-1.5 text-2xl font-semibold text-[#f0ebe2]">
                  3 / 3
                </div>
                <div className="mt-1 text-xs text-[#847c70]">掉块缺面、细裂纹、表层浅剥落</div>
              </div>
              <div>
                <div className="text-xs text-[#9b9387]">原网格空洞反证捕获</div>
                <div className="font-mono-tabular mt-1.5 text-2xl font-semibold text-[#f0ebe2]">
                  226 / 226
                </div>
                <div className="mt-1 text-xs text-[#847c70]">0 误报 · 252.9ms 区分渲染漏采</div>
              </div>
            </div>

            {/* Section 1: Concrete Code Optimizations Table */}
            <section className="border-b border-[#ece7de]/10 py-8">
              <div className="mb-4">
                <h2 className="text-lg font-semibold text-[#f0ebe2]">
                  一、核心几何模块回归对比
                </h2>
                <p className="mt-1 text-xs text-[#9b9387]">
                  所有改动均遵守只读取证约束：宿主仅输出可回放的原生三角面几何证据，不修改输入网格，也不代替模型猜字。
                </p>
              </div>

              <div className="overflow-x-auto border border-[#ece7de]/10 bg-[#171513]">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-[#ece7de]/10 bg-[#1e1c19] text-[11px] text-[#9b9387]">
                      <th className="px-4 py-3 font-medium">模块</th>
                      <th className="px-4 py-3 font-medium">评估维度</th>
                      <th className="px-4 py-3 font-medium">基线表现</th>
                      <th className="px-4 py-3 font-medium">优化后表现</th>
                      <th className="px-4 py-3 font-medium">变化量</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#ece7de]/6">
                    {OPTIMIZATION_BENCHMARKS.map((row) => (
                      <tr key={row.module + row.metric} className="hover:bg-[#ece7de]/[0.02]">
                        <td className="px-4 py-3 font-mono-tabular text-[#d8a762] whitespace-nowrap">
                          {row.module}
                        </td>
                        <td className="px-4 py-3 text-[#ece7de]">{row.metric}</td>
                        <td className="px-4 py-3 font-mono-tabular text-[#9b9387]">{row.baseline}</td>
                        <td className="px-4 py-3 font-mono-tabular text-[#f0ebe2]">{row.optimized}</td>
                        <td className="px-4 py-3 font-mono-tabular font-semibold text-[#7ec7a0] whitespace-nowrap">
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
              <div className="border border-[#ece7de]/10 bg-[#171513] p-5">
                <h2 className="text-base font-semibold text-[#f0ebe2]">
                  二、三类减材残损通道分割 IoU 对比
                </h2>
                <p className="mt-1 text-xs text-[#9b9387]">
                  基线与优化版独立通道对照（掉块缺面、细裂纹槽、表层浅剥落）
                </p>

                <div className="mt-5 flex flex-col gap-5">
                  {REPO_EMPIRICAL_SUBTRACTIVE_DAMAGE.map((item) => (
                    <div key={item.label} className="flex flex-col gap-1.5">
                      <div className="flex items-baseline justify-between gap-2 text-xs">
                        <span className="font-medium text-[#ece7de]">{item.label}</span>
                        <span className="font-mono-tabular text-xs text-[#7ec7a0]">
                          {item.baselineIou.toFixed(3)} → {item.optimizedIou.toFixed(3)}
                        </span>
                      </div>
                      <div className="flex flex-col gap-1">
                        <div className="flex items-center gap-2">
                          <span className="w-8 text-[10px] text-[#847c70]">基线</span>
                          <div className="h-1.5 flex-1 bg-[#25221e]">
                            <div
                              className="h-full bg-[#776f63]"
                              style={{ width: `${Math.max(1.5, item.baselineIou * 100)}%` }}
                            />
                          </div>
                        </div>
                        <div className="flex items-center gap-2">
                          <span className="w-8 text-[10px] text-[#c8924a]">优化</span>
                          <div className="h-1.5 flex-1 bg-[#25221e]">
                            <div
                              className="h-full bg-[#5ea680]"
                              style={{ width: `${Math.max(1.5, item.optimizedIou * 100)}%` }}
                            />
                          </div>
                        </div>
                      </div>
                      <div className="text-[11px] text-[#847c70]">{item.note}</div>
                    </div>
                  ))}
                </div>
              </div>

              <div className="border border-[#ece7de]/10 bg-[#171513] p-5">
                <h2 className="text-base font-semibold text-[#f0ebe2]">
                  三、缺面空洞原网格反证与多倍光栅对照
                </h2>
                <p className="mt-1 text-xs text-[#9b9387]">
                  数据来源：gap_verification_seed1723.json · 226 例细面压力测试（0 误报）
                </p>

                <div className="mt-5 flex flex-col gap-3.5">
                  {REPO_EMPIRICAL_GAP_PROBE.map((item) => {
                    const pct = (item.caught / item.total) * 100;
                    const isProbe = item.arm.includes('source_probe');
                    return (
                      <div key={item.arm} className="flex flex-col gap-1">
                        <div className="flex items-baseline justify-between gap-2 text-xs">
                          <span className={isProbe ? 'font-semibold text-[#f0ebe2]' : 'text-[#d2cbc0]'}>
                            {item.arm}
                          </span>
                          <span className="font-mono-tabular text-xs text-[#ece7de]">
                            {item.caught}/{item.total} · {item.ms.toFixed(1)} ms
                          </span>
                        </div>
                        <div className="h-2 w-full bg-[#25221e]">
                          <div
                            className="h-full transition-all duration-300"
                            style={{
                              width: `${Math.max(1.5, pct)}%`,
                              backgroundColor: isProbe ? '#5ea680' : '#6b9ac0',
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
            <section className="border border-[#ece7de]/10 bg-[#171513] p-5">
              <div className="flex flex-col gap-4 md:flex-row md:items-center md:justify-between">
                <div>
                  <h2 className="text-base font-semibold text-[#f0ebe2]">
                    四、元谧墓志开放单面网格正反面同源去重
                  </h2>
                  <p className="mt-1 text-xs leading-relaxed text-[#a59d90]">
                    数据来源：yuanmi_opposite_surface.json（999,999 面开放网格）。启用正反面同源校验后，正面绕向朝外率 99.78%，背面 102,388 个共面叠影像素被自动遮蔽，镜像重复声明由 1 降至 0，同时保留对独立真实背面铭文的查验能力。
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => onLaunchScenario('yuanmi_open_mesh')}
                  className="border border-[#ece7de]/14 bg-[#221f1b] px-4 py-2 text-xs font-medium text-[#f0ebe2] transition-colors hover:bg-[#2c2823] whitespace-nowrap shrink-0"
                >
                  在三维视口查看开放网格
                </button>
              </div>
            </section>
          </>
        )}
      </div>
    </div>
  );
};
