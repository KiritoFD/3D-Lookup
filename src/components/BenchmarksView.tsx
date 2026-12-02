import React from 'react';
import {
  OPTIMIZATION_BENCHMARKS,
  REPO_EMPIRICAL_ACTIVE_VIEW,
  REPO_EMPIRICAL_GAP_PROBE,
} from '../engine/directorData';

interface BenchmarksViewProps {
  onLaunchScenario: (scenarioId: 'curved_occluded' | 'erased_control' | 'yuanmi_open_mesh') => void;
}

export const BenchmarksView: React.FC<BenchmarksViewProps> = ({ onLaunchScenario }) => {
  return (
    <div className="h-full overflow-y-auto bg-[#0e1115]">
      <div className="mx-auto max-w-[1160px] px-6 py-10 md:px-10">
        {/* Header section */}
        <div className="flex flex-col gap-3 border-b border-white/8 pb-8 md:flex-row md:items-end md:justify-between">
          <div className="max-w-2xl">
            <p className="text-xs font-medium text-[#d99b43]">Stele3D 工程优化与实证基准</p>
            <h1 className="mt-2 text-2xl font-semibold tracking-tight text-[#f8fafc] md:text-3xl">
              四项核心算法优化与仓库实测回归对照
            </h1>
            <p className="mt-2.5 text-sm leading-relaxed text-[#94a3b8]">
              以下优化已直接落盘至 stele3d 核心模块（保持全部既有单元测试与审计契约兼容），并与仓库内冻结的遮挡反事实、原生网格空洞反证及元谧墓志开放网格实验数据对齐呈现。
            </p>
          </div>
          <div className="flex flex-wrap gap-2 shrink-0">
            <button
              type="button"
              onClick={() => onLaunchScenario('curved_occluded')}
              className="bg-[#d99b43] px-4 py-2 text-xs font-semibold text-[#0e1115] transition-colors hover:bg-[#e5aa52] whitespace-nowrap"
            >
              在 3D 视口验证曲碑遮挡
            </button>
            <button
              type="button"
              onClick={() => onLaunchScenario('erased_control')}
              className="border border-white/12 bg-[#181d25] px-4 py-2 text-xs font-medium text-[#e6eaf0] transition-colors hover:bg-[#222833] whitespace-nowrap"
            >
              切换反事实擦除盲验
            </button>
          </div>
        </div>

        {/* 4-column summary KPI strip */}
        <div className="grid grid-cols-2 gap-6 border-b border-white/8 py-7 md:grid-cols-4">
          <div>
            <div className="text-xs text-[#8b96a6]">曲碑前景分离恢复</div>
            <div className="font-mono-tabular mt-1.5 text-2xl font-semibold text-[#3fb97f]">
              0% → 100%
            </div>
            <div className="mt-1 text-xs text-[#7b8796]">base_z 去趋势局部基面门控</div>
          </div>
          <div>
            <div className="text-xs text-[#8b96a6]">主动选角预览算力</div>
            <div className="font-mono-tabular mt-1.5 text-2xl font-semibold text-[#d99b43]">
              −37.1%
            </div>
            <div className="mt-1 text-xs text-[#7b8796]">64px 粗筛 → 112px Top-K 精算</div>
          </div>
          <div>
            <div className="text-xs text-[#8b96a6]">几何主动选角刻痕命中</div>
            <div className="font-mono-tabular mt-1.5 text-2xl font-semibold text-[#f1f5f9]">
              99.83%
            </div>
            <div className="mt-1 text-xs text-[#7b8796]">8 份遮挡测试，正射放大仅 0.00%</div>
          </div>
          <div>
            <div className="text-xs text-[#8b96a6]">原网格空洞反证捕获</div>
            <div className="font-mono-tabular mt-1.5 text-2xl font-semibold text-[#f1f5f9]">
              226 / 226
            </div>
            <div className="mt-1 text-xs text-[#7b8796]">0 误报 · 252.9ms 覆盖极细面</div>
          </div>
        </div>

        {/* Section 1: Concrete Code Optimizations Table */}
        <section className="py-8 border-b border-white/8">
          <div className="mb-4">
            <h2 className="text-lg font-semibold text-[#f1f5f9]">
              01. 本轮 Agent 核心代码优化清单
            </h2>
            <p className="mt-1 text-xs text-[#8b96a6]">
              所有改动均保留保守取证原则：宿主仅提供可回放几何候选，绝不替模型编造文字或自动修改原网格。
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

        {/* Section 2: Empirical Benchmark Charts (2-Column Balanced Split) */}
        <section className="grid grid-cols-1 gap-8 py-8 lg:grid-cols-2">
          {/* Left: Active View 8-scene benchmark */}
          <div className="border border-white/8 bg-[#13171d] p-5">
            <h2 className="text-base font-semibold text-[#f1f5f9]">
              02. 遮挡下主动视角刻痕面片命中率
            </h2>
            <p className="mt-1 text-xs text-[#8b96a6]">
              来源：docs/ACTIVE_VIEW.md · 8 份合成遮挡场景，等像素尺寸追加一张视图
            </p>

            <div className="mt-5 flex flex-col gap-3.5">
              {REPO_EMPIRICAL_ACTIVE_VIEW.map((item) => {
                const isHighlight = item.strategy.includes('Stele3D');
                return (
                  <div key={item.strategy} className="flex flex-col gap-1">
                    <div className="flex items-baseline justify-between gap-2 text-xs">
                      <span className={isHighlight ? 'font-semibold text-[#f8fafc]' : 'text-[#cbd5e1]'}>
                        {item.strategy}
                      </span>
                      <span className="font-mono-tabular text-xs text-[#e6eaf0]">
                        {item.hitRate.toFixed(2)}%
                      </span>
                    </div>
                    <div className="h-2 w-full bg-[#1e242e]">
                      <div
                        className="h-full transition-all duration-300"
                        style={{
                          width: `${Math.max(1.5, item.hitRate)}%`,
                          backgroundColor: isHighlight
                            ? '#3fb97f'
                            : item.hitRate === 100
                              ? '#64748b'
                              : '#d99b43',
                        }}
                      />
                    </div>
                    <div className="text-[11px] text-[#7b8796]">{item.note}</div>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Right: Source Mesh Gap Probe benchmark */}
          <div className="border border-white/8 bg-[#13171d] p-5">
            <h2 className="text-base font-semibold text-[#f1f5f9]">
              03. 原网格空洞反证 vs. 多倍放大光栅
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
                04. 真实元谧墓志（999,999 面开放网格）正反面同源去重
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
      </div>
    </div>
  );
};
