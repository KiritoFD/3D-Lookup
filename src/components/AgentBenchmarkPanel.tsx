import React, { useEffect, useState } from 'react';
import { ArrowUpRight, Box, Download, Globe, Play, RefreshCw } from 'lucide-react';
import {
  runLiveGeminiRetrievalProbe,
  runStele3DBenchmarkLive,
  type BenchmarkTrackId,
  type CalibratedSpecimenSpec,
  type LiveBackendProbeResult,
  type Stele3DBenchmarkReport,
} from '../engine/benchmarkSuite';
import type { LoopBranchAction } from '../engine/types';

interface AgentBenchmarkPanelProps {
  onInspectSpecimen?: (spec: CalibratedSpecimenSpec) => void;
}

const ACTION_LABELS: Record<LoopBranchAction, string> = {
  commit_supported_hypothesis: '分支 A · 单峰互证入账',
  active_discriminating_resample: '分支 B · 差集主动重拍',
  reattribute_passage_source: '分支 C · 整段来源归因重查',
  abstain_over_abraded: '分支 D · 零幻觉弃权',
};

const GEOM_LABELS: Record<CalibratedSpecimenSpec['geometryProfile'], string> = {
  flat_slab: '平面碑',
  cylindrical_arch: '柱面曲碑',
  saddle_warped: '双曲鞍面',
};

const ABRASION_LABELS: Record<CalibratedSpecimenSpec['abrasionMode'], string> = {
  none: '完好实刻',
  right_half: '右半磨平',
  left_half: '左半磨平',
  bottom_half: '下半剥落',
  top_half: '上半磨平',
  diagonal_shear: '45°斜向断层',
  center_pit_spall: '字心片状剥落',
  corner_chip_partial: '局部角崩缺面',
  shallow_weathered: '亚毫米浅刻',
  ultra_shallow_weathered: '0.14mm极浅风化',
  full_abraded: '全字磨平',
  chipped_void: '整字掉块空洞',
};

export const AgentBenchmarkPanel: React.FC<AgentBenchmarkPanelProps> = ({
  onInspectSpecimen,
}) => {
  const [report, setReport] = useState<Stele3DBenchmarkReport | null>(null);
  const [running, setRunning] = useState(false);
  const [trackFilter, setTrackFilter] = useState<'all' | 'v3_fixed' | BenchmarkTrackId>('all');

  const [probeLoading, setProbeLoading] = useState(false);
  const [probeResults, setProbeResults] = useState<LiveBackendProbeResult[] | null>(null);

  const handleRunLiveBench = () => {
    setRunning(true);
    window.setTimeout(() => {
      const res = runStele3DBenchmarkLive();
      setReport(res);
      setRunning(false);
    }, 30);
  };

  useEffect(() => {
    handleRunLiveBench();
  }, []);

  const handleRunGeminiProbe = async () => {
    setProbeLoading(true);
    const res = await runLiveGeminiRetrievalProbe();
    setProbeResults(res);
    setProbeLoading(false);
  };

  const handleExportJson = () => {
    if (!report) return;
    const payload = {
      ...report,
      liveGeminiProbe: probeResults,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], {
      type: 'application/json;charset=utf-8',
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'stele3d_bench_v3_24specimens_report.json';
    a.click();
    URL.revokeObjectURL(url);
  };

  const visibleCases = report
    ? trackFilter === 'all'
      ? report.caseResults
      : trackFilter === 'v3_fixed'
        ? report.caseResults.filter((c) => c.v3FixedV2)
        : report.caseResults.filter((c) => c.spec.track === trackFilter)
    : [];

  return (
    <div className="flex flex-col gap-7">
      {/* Section 0: Stele3D-Bench v3 Architecture, 4 v3 Upgrades & Action Bar */}
      <section className="border border-white/10 bg-[#13171d] p-5">
        <div className="flex flex-col gap-3 md:flex-row md:items-center md:justify-between">
          <div>
            <div className="text-[11px] font-medium text-[#d99b43]">
              Stele3D-Bench v3 · 24 份历代碑刻 × 11 类纯减材破损模拟（S01–S24）· 实时 v2 vs v3 同场实测
            </div>
            <h2 className="mt-1 text-base font-semibold text-[#f8fafc]">
              多碑刻极限破损压测与 Agent v3 四项核心算法升级
            </h2>
          </div>
          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              onClick={handleRunLiveBench}
              disabled={running}
              className="inline-flex items-center gap-1.5 bg-[#d99b43] px-3.5 py-2 text-xs font-semibold text-[#0e1115] transition-colors hover:bg-[#e5aa52] disabled:opacity-60 whitespace-nowrap"
            >
              {running ? (
                <RefreshCw className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Play className="h-3.5 w-3.5 fill-current" />
              )}
              <span>{running ? '重建 24 份 3D 石面中…' : '重跑 24 份 v2 vs v3 实测'}</span>
            </button>
            <button
              type="button"
              onClick={handleRunGeminiProbe}
              disabled={probeLoading}
              className="inline-flex items-center gap-1.5 border border-[#5aa7e8]/45 bg-[#5aa7e8]/12 px-3.5 py-2 text-xs font-medium text-[#bae6fd] transition-colors hover:bg-[#5aa7e8]/20 disabled:opacity-60 whitespace-nowrap"
            >
              <Globe className="h-3.5 w-3.5" />
              <span>{probeLoading ? '探测 Gemini 链路中…' : '实测 Gemini 检索 (3例)'}</span>
            </button>
            <button
              type="button"
              onClick={handleExportJson}
              disabled={!report}
              className="inline-flex items-center gap-1.5 border border-white/12 bg-[#1a2029] px-3 py-2 text-xs font-medium text-[#cbd5e1] transition-colors hover:text-[#f8fafc] disabled:opacity-50 whitespace-nowrap"
            >
              <Download className="h-3.5 w-3.5" />
              <span>导出 v3 报告 JSON</span>
            </button>
          </div>
        </div>

        {/* 4 Concrete v3 Agent Algorithm Upgrades discovered from stress testing */}
        <div className="mt-4 grid grid-cols-1 gap-3 md:grid-cols-2 lg:grid-cols-4">
          <div className="border border-white/8 bg-[#0e1115] p-3">
            <div className="text-[11px] text-[#8b96a6]">升级 1 · 自适应石面噪声阈值</div>
            <div className="mt-1 font-mono-tabular text-xs font-semibold text-[#f2c376]">
              Lower-70% Median + 2.8·MAD
            </div>
            <p className="mt-1 text-[11px] leading-relaxed text-[#94a3b8]">
              取代 v2 硬编码阈值 0.0052，按每块石面底部 70% 背景分布自适应定界，成功恢复始平公造像记 0.14mm 极浅风化微槽（S23）。
            </p>
          </div>
          <div className="border border-white/8 bg-[#0e1115] p-3">
            <div className="text-[11px] text-[#8b96a6]">升级 2 · 3×3 形态学去点蚀</div>
            <div className="mt-1 font-mono-tabular text-xs font-semibold text-[#3fb97f]">
              3×3 邻域连通性 ≥ 4px
            </div>
            <p className="mt-1 text-[11px] leading-relaxed text-[#94a3b8]">
              彻底剥离孤立 1–2px 酸雨蜂窝麻点坑而保留连续凿痕，同时修复泰山刻石麻点无字幻觉（S17）与皇甫诞碑点蚀浅刻漏检（S24）。
            </p>
          </div>
          <div className="border border-white/8 bg-[#0e1115] p-3">
            <div className="text-[11px] text-[#8b96a6]">升级 3 · 剥蚀边缘保护带</div>
            <div className="mt-1 font-mono-tabular text-xs font-semibold text-[#5aa7e8]">
              2px Erosion-Rim Guard Band
            </div>
            <p className="mt-1 text-[11px] leading-relaxed text-[#94a3b8]">
              沿剥落/空洞/裂纹边界膨胀 2px 中性缓冲带（zone=4），消除 45° 斜向断层（S20）、字心剥落（S21）与局部角崩（S22）锯齿崖壁误冲突。
            </p>
          </div>
          <div className="border border-white/8 bg-[#0e1115] p-3">
            <div className="text-[11px] text-[#8b96a6]">升级 4 · 跨朝代 5 尺度配准</div>
            <div className="mt-1 font-mono-tabular text-xs font-semibold text-[#cbd5e1]">
              0.90× ~ 1.10× · TS/Py 双端同步
            </div>
            <p className="mt-1 text-[11px] leading-relaxed text-[#94a3b8]">
              适配汉隶宽博（张迁/乙瑛/曹全）与魏碑方峻（张猛龙/始平公）笔宽差异，零 Token 本地确定性计算，支撑大批量压测。
            </p>
          </div>
        </div>

        {/* Optional Live Gemini Backend Probe Output */}
        {probeResults && (
          <div className="mt-4 border-t border-white/8 pt-4">
            <div className="mb-2 text-xs font-semibold text-[#bae6fd]">
              实时后端链路探测结果（POST /api/epigraphy/retrieve → gemini-4-hydrogen + Google Search）
            </div>
            <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
              {probeResults.map((pr) => (
                <div
                  key={pr.caseId}
                  className={`border p-3 text-xs ${
                    pr.ok && pr.hitExpected
                      ? 'border-[#3fb97f]/40 bg-[#3fb97f]/8'
                      : 'border-[#e62c96]/40 bg-[#e62c96]/8'
                  }`}
                >
                  <div className="flex items-center justify-between font-mono-tabular text-[11px]">
                    <span className="font-semibold text-[#f8fafc]">
                      {pr.caseId} · {pr.contextTemplate}
                    </span>
                    <span className={pr.ok && pr.hitExpected ? 'text-[#3fb97f]' : 'text-[#f472b6]'}>
                      {pr.ok
                        ? pr.hitExpected
                          ? `命中「${pr.expectedChar}」· ${pr.latencyMs}ms`
                          : `未命中 · ${pr.latencyMs}ms`
                        : `失败 · ${pr.latencyMs}ms`}
                    </span>
                  </div>
                  {pr.ok ? (
                    <div className="mt-1.5 text-[11px] text-[#cbd5e1]">
                      返回候选：
                      <span className="font-glyph font-semibold text-[#f8fafc]">
                        {pr.returnedChars.join(' / ') || '无'}
                      </span>
                      {' · '}引文 {pr.groundingCount} 条
                    </div>
                  ) : (
                    <div className="mt-1.5 text-[11px] text-[#fca5a5]">{pr.error}</div>
                  )}
                </div>
              ))}
            </div>
          </div>
        )}
      </section>

      {report && (
        <>
          {/* Section 1: 4-Column Live v2 -> v3 Gain KPI Strip */}
          <div className="grid grid-cols-2 gap-6 border-b border-white/8 pb-6 md:grid-cols-4">
            <div>
              <div className="text-xs text-[#8b96a6]">Stele3D-Score 实测提升</div>
              <div className="font-mono-tabular mt-1.5 flex items-baseline gap-2">
                <span className="text-lg font-medium text-[#64748b] line-through">
                  {report.v2CompositeScore.toFixed(1)}
                </span>
                <span className="text-3xl font-semibold text-[#d99b43]">
                  {report.compositeScore.toFixed(1)}
                </span>
              </div>
              <div className="mt-1 inline-flex items-center gap-1 font-mono-tabular text-[11px] text-[#3fb97f]">
                <ArrowUpRight className="h-3 w-3" />
                <span>
                  +{(report.compositeScore - report.v2CompositeScore).toFixed(1)} 分（v2 → v3 同场实测）
                </span>
              </div>
            </div>

            <div>
              <div className="text-xs text-[#8b96a6]">24 份历代碑刻通过率</div>
              <div className="font-mono-tabular mt-1.5 flex items-baseline gap-2">
                <span className="text-lg font-medium text-[#64748b]">
                  {report.v2PassedCount}/{report.totalCount} →
                </span>
                <span className="text-3xl font-semibold text-[#3fb97f]">
                  {report.passedCount}/{report.totalCount}
                </span>
              </div>
              <div className="mt-1 text-[11px] text-[#7b8796]">
                v3 现场修复 {report.v3FixedCount} 项 v2 极端破损失败用例
              </div>
            </div>

            <div>
              <div className="text-xs text-[#8b96a6]">安全门控幻觉率</div>
              <div className="font-mono-tabular mt-1.5 flex items-baseline gap-2">
                <span className="text-lg font-medium text-[#f472b6]">
                  {(report.v2HallucinationRate * 100).toFixed(1)}% →
                </span>
                <span
                  className={`text-3xl font-semibold ${
                    report.hallucinationRate === 0 ? 'text-[#3fb97f]' : 'text-[#e62c96]'
                  }`}
                >
                  {(report.hallucinationRate * 100).toFixed(1)}%
                </span>
              </div>
              <div className="mt-1 text-[11px] text-[#7b8796]">
                8 项证伪/无字/麻点盲验 · v3 幻觉 {report.hallucinationCount} 例
              </div>
            </div>

            <div>
              <div className="text-xs text-[#8b96a6]">24 份双引擎实测总耗时</div>
              <div className="font-mono-tabular mt-1.5 text-3xl font-semibold text-[#f1f5f9]">
                {report.totalLatencyMs.toFixed(0)}
                <span className="text-sm font-normal text-[#8b96a6]"> ms</span>
              </div>
              <div className="mt-1 text-[11px] text-[#7b8796]">
                含 24 块 3D 石面重建 + v2/v3 双轮 96² 配准
              </div>
            </div>
          </div>

          {/* Section 2: 5-Track v2 vs v3 Score Breakdown */}
          <section className="border border-white/8 bg-[#13171d] p-5">
            <div className="flex flex-col gap-1 sm:flex-row sm:items-baseline sm:justify-between">
              <h2 className="text-base font-semibold text-[#f1f5f9]">
                01. Stele3D-Bench v3 五大赛道 v2 → v3 实时对照（24 份历代碑刻）
              </h2>
              <span className="font-mono-tabular text-[11px] text-[#8b96a6]">
                Score = 0.20·T1 + 0.20·T2 + 0.15·T3 + 0.20·T4 + 0.25·T5 − 35·HallucinationRate
              </span>
            </div>
            <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-5">
              {report.tracks.map((tr) => {
                const delta = tr.score - tr.v2Score;
                return (
                  <div key={tr.id} className="border border-white/8 bg-[#0e1115] p-3">
                    <div className="text-[11px] font-medium text-[#cbd5e1]">{tr.name}</div>
                    <div className="mt-2 flex items-baseline justify-between font-mono-tabular">
                      <span className="text-xl font-semibold text-[#f8fafc]">
                        {tr.score.toFixed(0)}%
                      </span>
                      <span className="text-[11px] text-[#8b96a6]">
                        {tr.passed}/{tr.total} · 权重 {Math.round(tr.weight * 100)}%
                      </span>
                    </div>
                    <div className="mt-1 font-mono-tabular text-[10px]">
                      <span className="text-[#64748b]">v2: {tr.v2Passed}/{tr.total} ({tr.v2Score.toFixed(0)}%)</span>
                      {delta > 0 && (
                        <span className="ml-1.5 font-semibold text-[#3fb97f]">
                          +{delta.toFixed(0)}pp
                        </span>
                      )}
                    </div>
                    <div className="mt-2 flex flex-col gap-1">
                      <div className="h-1 w-full bg-[#1e242e]">
                        <div
                          className="h-full bg-[#64748b]"
                          style={{ width: `${Math.max(2, tr.v2Score)}%` }}
                        />
                      </div>
                      <div className="h-1.5 w-full bg-[#1e242e]">
                        <div
                          className="h-full bg-[#3fb97f]"
                          style={{ width: `${Math.max(2, tr.score)}%` }}
                        />
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          </section>

          {/* Section 3: 4-Arm Ablation Matrix with BOTH v2 and v3 Live Measured */}
          <section className="border border-white/8 bg-[#13171d] p-5">
            <div className="mb-3">
              <h2 className="text-base font-semibold text-[#f1f5f9]">
                02. 四组对照臂横向评测（Arm C v2 与 Arm D v3 均为浏览器同场实时实测）
              </h2>
              <p className="mt-1 text-xs text-[#8b96a6]">
                在全部 24 份历代碑刻与 11 类纯减材破损模拟上，实时对比优化前 Stele3D v2 与升级后 Stele3D v3 的逐赛道表现。
              </p>
            </div>
            <div className="overflow-x-auto border border-white/8 bg-[#0e1115]">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-white/8 bg-[#181d25] text-[11px] text-[#8b96a6]">
                    <th className="px-3.5 py-2.5 font-medium">系统对照臂</th>
                    <th className="px-3 py-2.5 font-medium text-right">T1 (6例)</th>
                    <th className="px-3 py-2.5 font-medium text-right">T2 (4例)</th>
                    <th className="px-3 py-2.5 font-medium text-right">T3 (3例)</th>
                    <th className="px-3 py-2.5 font-medium text-right">T4 (4例)</th>
                    <th className="px-3 py-2.5 font-medium text-right">T5 (7例)</th>
                    <th className="px-3 py-2.5 font-medium text-right">幻觉率</th>
                    <th className="px-3.5 py-2.5 font-medium text-right">Stele3D-Score</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/6">
                  {report.armComparisons.map((arm) => (
                    <tr
                      key={arm.armId}
                      className={
                        arm.highlight
                          ? 'bg-[#d99b43]/10'
                          : arm.isLiveMeasured
                            ? 'bg-white/[0.025]'
                            : 'hover:bg-white/[0.02]'
                      }
                    >
                      <td className="px-3.5 py-3">
                        <div className="flex flex-wrap items-center gap-2">
                          <span
                            className={`font-semibold ${
                              arm.highlight ? 'text-[#f2c376]' : 'text-[#e6eaf0]'
                            }`}
                          >
                            {arm.name}
                          </span>
                          {arm.isLiveMeasured && (
                            <span
                              className={`border px-1.5 py-0.5 font-mono-tabular text-[10px] ${
                                arm.highlight
                                  ? 'border-[#3fb97f]/45 bg-[#3fb97f]/15 text-[#3fb97f]'
                                  : 'border-[#5aa7e8]/40 bg-[#5aa7e8]/12 text-[#bae6fd]'
                              }`}
                            >
                              {arm.highlight ? 'v3 实时实测' : 'v2 实时实测'}
                            </span>
                          )}
                        </div>
                        <div className="mt-0.5 text-[11px] text-[#8b96a6]">{arm.note}</div>
                      </td>
                      <td className="px-3 py-3 text-right font-mono-tabular text-[#cbd5e1]">
                        {arm.track1Verify.toFixed(1)}%
                      </td>
                      <td className="px-3 py-3 text-right font-mono-tabular text-[#cbd5e1]">
                        {arm.track2Falsify.toFixed(1)}%
                      </td>
                      <td className="px-3 py-3 text-right font-mono-tabular text-[#cbd5e1]">
                        {arm.track3Round2.toFixed(1)}%
                      </td>
                      <td className="px-3 py-3 text-right font-mono-tabular text-[#cbd5e1]">
                        {arm.track4Abstain.toFixed(1)}%
                      </td>
                      <td className="px-3 py-3 text-right font-mono-tabular text-[#cbd5e1]">
                        {arm.track5Extreme.toFixed(1)}%
                      </td>
                      <td
                        className={`px-3 py-3 text-right font-mono-tabular font-semibold ${
                          arm.hallucinationRate === 0 ? 'text-[#3fb97f]' : 'text-[#e62c96]'
                        }`}
                      >
                        {(arm.hallucinationRate * 100).toFixed(1)}%
                      </td>
                      <td
                        className={`px-3.5 py-3 text-right font-mono-tabular text-sm font-bold ${
                          arm.highlight ? 'text-[#d99b43]' : 'text-[#94a3b8]'
                        }`}
                      >
                        {arm.compositeScore.toFixed(1)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          {/* Section 4: 24-Specimen Calibrated Audit Ledger (S01 ~ S24) */}
          <section className="border border-white/8 bg-[#13171d] p-5">
            <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
              <div>
                <h2 className="text-base font-semibold text-[#f1f5f9]">
                  03. 24 份历代碑刻标定实测账本（S01–S24 · 实时 v2 vs v3 诊断 + 一键三维检视）
                </h2>
                <p className="mt-1 text-xs text-[#8b96a6]">
                  涵盖秦篆、汉隶、魏碑、隋唐楷书、行书摩崖共 24 种碑刻与 11 类纯减材破损；高亮标出 v3 修复的 v2 失效病例。
                </p>
              </div>
              <div className="flex flex-wrap gap-1 border border-white/8 bg-[#0e1115] p-1">
                {(
                  [
                    { id: 'all', label: '全部 24 份' },
                    { id: 'v3_fixed', label: `v3 修复项 (${report.v3FixedCount})` },
                    { id: 'track1_verify', label: 'T1 互证 (6)' },
                    { id: 'track2_falsify', label: 'T2 证伪 (4)' },
                    { id: 'track3_round2_active', label: 'T3 差集 (3)' },
                    { id: 'track4_zero_hallucination', label: 'T4 弃权 (4)' },
                    { id: 'track5_extreme_subtractive', label: 'T5 极端破损 (7)' },
                  ] as { id: 'all' | 'v3_fixed' | BenchmarkTrackId; label: string }[]
                ).map((f) => (
                  <button
                    key={f.id}
                    type="button"
                    onClick={() => setTrackFilter(f.id)}
                    className={`px-2.5 py-1 text-[11px] font-medium transition-colors whitespace-nowrap ${
                      trackFilter === f.id
                        ? 'bg-[#222833] text-[#f8fafc]'
                        : 'text-[#8b96a6] hover:text-[#e6eaf0]'
                    }`}
                  >
                    {f.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="mt-4 overflow-x-auto border border-white/8 bg-[#0e1115]">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-white/8 bg-[#181d25] text-[11px] text-[#8b96a6]">
                    <th className="px-3 py-2.5 font-medium">碑刻标本 & 纯减材物理参数</th>
                    <th className="px-3 py-2.5 font-medium">候补 / GT</th>
                    <th className="px-3 py-2.5 font-medium">v3 门控决策与 v2→v3 实测诊断</th>
                    <th className="px-3 py-2.5 font-medium text-right">召回 / 冲突 / 滤噪</th>
                    <th className="px-3 py-2.5 font-medium text-right">v2 → v3 / 检视</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/6">
                  {visibleCases.map((c) => (
                    <tr
                      key={c.spec.id}
                      className={
                        c.v3FixedV2 ? 'bg-[#3fb97f]/[0.06] hover:bg-[#3fb97f]/[0.09]' : 'hover:bg-white/[0.02]'
                      }
                    >
                      <td className="px-3 py-3 align-top">
                        <div className="flex flex-wrap items-center gap-1.5 font-mono-tabular text-[11px]">
                          <span className="font-semibold text-[#d99b43]">{c.spec.id}</span>
                          <span className="text-[#8b96a6]">{c.spec.trackLabel}</span>
                          <span className="text-[#64748b]">·</span>
                          <span className="text-[#94a3b8]">
                            {GEOM_LABELS[c.spec.geometryProfile]}
                          </span>
                          <span className="text-[#64748b]">·</span>
                          <span className="text-[#cbd5e1]">
                            {ABRASION_LABELS[c.spec.abrasionMode]}
                          </span>
                        </div>
                        <div className="mt-0.5 font-medium text-[#f1f5f9]">{c.spec.name}</div>
                        <div className="mt-0.5 font-mono-tabular text-[10px] text-[#64748b]">
                          {c.spec.dynastyStyle} · 刻深 {c.spec.carveDepthMm.toFixed(2)}mm ·{' '}
                          {c.spec.targetGlyphId}
                          {c.spec.hasThroughCrack ? ' · 穿字裂纹' : ''}
                          {c.spec.hasRainPits ? ' · 酸雨麻点' : ''}
                        </div>
                      </td>
                      <td className="px-3 py-3 align-top font-glyph text-sm text-[#e6eaf0] whitespace-nowrap">
                        <div>{c.spec.candidates.join(' / ')}</div>
                        <div className="mt-0.5 font-mono-tabular text-[10px] text-[#7b8796]">
                          GT: {c.spec.trueChar ?? 'null'}
                        </div>
                      </td>
                      <td className="px-3 py-3 align-top">
                        <div className="flex flex-wrap items-center gap-2 font-mono-tabular text-[11px]">
                          <span className="text-[#bae6fd]">{ACTION_LABELS[c.actualAction]}</span>
                          <span className="text-[10px] text-[#64748b]">
                            θ={c.adaptiveThresh.toFixed(4)}
                            {c.depittedPixels > 0 ? ` · 去点蚀 ${c.depittedPixels}px` : ''}
                            {c.guardRimPixels > 0 ? ` · 护边 ${c.guardRimPixels}px` : ''}
                          </span>
                        </div>
                        <div className="mt-0.5 text-[11px] leading-relaxed text-[#94a3b8]">
                          {c.reason}
                        </div>
                        {c.v3FixedV2 && (
                          <div className="mt-1 border-l-2 border-[#3fb97f]/60 pl-2 text-[10px] text-[#a7f3d0]">
                            优化前 v2 失误：{c.v2Reason}
                          </div>
                        )}
                      </td>
                      <td className="px-3 py-3 align-top text-right font-mono-tabular text-[11px] whitespace-nowrap">
                        <div className="text-[#e6eaf0]">
                          {(c.residueRecall * 100).toFixed(1)}% /{' '}
                          <span
                            className={
                              c.intactConflict > 0.32 ? 'text-[#f472b6]' : 'text-[#3fb97f]'
                            }
                          >
                            {(c.intactConflict * 100).toFixed(1)}%
                          </span>
                        </div>
                        <div className="text-[10px] text-[#7b8796]">
                          脊线 {(c.ridgeAlignment * 100).toFixed(0)}% · Δ
                          {(c.margin * 100).toFixed(1)}pp
                        </div>
                        <div className="text-[10px] text-[#64748b]">{c.latencyMs.toFixed(1)} ms</div>
                      </td>
                      <td className="px-3 py-3 align-top text-right whitespace-nowrap">
                        <div className="flex flex-col items-end gap-1.5">
                          {c.v3FixedV2 ? (
                            <span className="inline-block border border-[#3fb97f]/60 bg-[#3fb97f]/20 px-2 py-0.5 font-mono-tabular text-[10px] font-semibold text-[#6ee7b7]">
                              v2 FAIL → v3 PASS
                            </span>
                          ) : (
                            <span
                              className={`inline-block border px-2 py-0.5 font-mono-tabular text-[11px] font-semibold ${
                                c.passed
                                  ? 'border-[#3fb97f]/40 bg-[#3fb97f]/15 text-[#3fb97f]'
                                  : 'border-[#e62c96]/40 bg-[#e62c96]/15 text-[#f472b6]'
                              }`}
                            >
                              {c.passed ? 'v3 PASS' : 'v3 FAIL'}
                            </span>
                          )}
                          {onInspectSpecimen && (
                            <button
                              type="button"
                              onClick={() => onInspectSpecimen(c.spec)}
                              className="inline-flex items-center gap-1 border border-white/12 bg-[#1a2029] px-2 py-0.5 text-[10px] font-medium text-[#cbd5e1] transition-colors hover:border-[#d99b43]/60 hover:text-[#f2c376]"
                            >
                              <Box className="h-3 w-3" />
                              <span>3D 检视</span>
                            </button>
                          )}
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}
    </div>
  );
};
