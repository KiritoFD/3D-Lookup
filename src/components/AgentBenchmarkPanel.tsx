import React, { useEffect, useState } from 'react';
import {
  ArrowUpRight,
  Box,
  Download,
  Globe,
  Lock,
  Play,
  RefreshCw,
} from 'lucide-react';
import {
  buildLockedGtExportPayload,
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
  reattribute_passage_source: '分支 C · 整段来源重归因',
  abstain_over_abraded: '分支 D · 过磨蚀弃权',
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
  diagonal_shear: '45°斜断层',
  center_pit_spall: '字心剥落',
  corner_chip_partial: '局部角崩',
  shallow_weathered: '亚毫米浅刻',
  ultra_shallow_weathered: '0.14mm极浅',
  full_abraded: '全字磨平',
  chipped_void: '掉块空洞',
};

const SCRIPT_LABELS: Record<CalibratedSpecimenSpec['provenance']['scriptFamily'], string> = {
  qin_seal: '秦小篆',
  han_clerical: '汉隶',
  jin_transitional: '晋南朝隶楷',
  wei_regular: '北朝魏碑',
  tang_regular: '唐楷',
  tang_running: '晋唐行书',
};

type LedgerFilter = 'all' | 'tier1' | 'v4_fixed' | 'v3_fixed' | BenchmarkTrackId;

export const AgentBenchmarkPanel: React.FC<AgentBenchmarkPanelProps> = ({
  onInspectSpecimen,
}) => {
  const [report, setReport] = useState<Stele3DBenchmarkReport | null>(null);
  const [running, setRunning] = useState(false);
  const [trackFilter, setTrackFilter] = useState<LedgerFilter>('all');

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

  const downloadJson = (data: unknown, filename: string) => {
    const blob = new Blob([JSON.stringify(data, null, 2)], {
      type: 'application/json;charset=utf-8',
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleExportReport = () => {
    if (!report) return;
    downloadJson(
      { ...report, liveGeminiProbe: probeResults },
      'stele3d_bench_v4_36steles_report.json',
    );
  };

  const handleExportLockedGt = () => {
    downloadJson(
      buildLockedGtExportPayload(),
      'stele3d_bench_v4_ground_truth_36_locked.json',
    );
  };

  const visibleCases = report
    ? trackFilter === 'all'
      ? report.caseResults
      : trackFilter === 'tier1'
        ? report.caseResults.filter(
            (c) => c.spec.provenance.gtTier === 'tier1_real_3d_scan_locked',
          )
        : trackFilter === 'v4_fixed'
          ? report.caseResults.filter((c) => c.v4FixedV3)
          : trackFilter === 'v3_fixed'
            ? report.caseResults.filter((c) => c.v3FixedV2)
            : report.caseResults.filter((c) => c.spec.track === trackFilter)
    : [];

  return (
    <div className="flex flex-col gap-7">
      {/* Section 0: Stele3D-Bench v4 Overview & Action Bar */}
      <section className="border border-[#ece7de]/12 bg-[#171513] p-5">
        <div className="flex flex-col gap-3 md:flex-row md:items-center md:justify-between">
          <div>
            <div className="text-xs font-medium text-[#c8924a]">
              36 通历代馆藏碑刻（S01–S36） · 6 项评测赛道 · v2 / v3 / v4 浏览器端同场实测
            </div>
            <h2 className="mt-1 text-base font-semibold text-[#f0ebe2]">
              二轮取证闭环 Loop v4 改动说明与真值审计
            </h2>
          </div>
          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              onClick={handleRunLiveBench}
              disabled={running}
              className="inline-flex items-center gap-1.5 bg-[#c8924a] px-3.5 py-2 text-xs font-semibold text-[#141210] transition-colors hover:bg-[#d6a25c] disabled:opacity-60 whitespace-nowrap"
            >
              {running ? (
                <RefreshCw className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Play className="h-3.5 w-3.5 fill-current" />
              )}
              <span>{running ? '执行 36 碑实测中…' : '重跑 36 碑三引擎对照'}</span>
            </button>
            <button
              type="button"
              onClick={handleRunGeminiProbe}
              disabled={probeLoading}
              className="inline-flex items-center gap-1.5 border border-[#6b9ac0]/40 bg-[#6b9ac0]/12 px-3 py-2 text-xs font-medium text-[#b8d3e8] transition-colors hover:bg-[#6b9ac0]/20 disabled:opacity-60 whitespace-nowrap"
            >
              <Globe className="h-3.5 w-3.5" />
              <span>{probeLoading ? '探测检索链路中…' : '实测联网检索 (3例)'}</span>
            </button>
            <button
              type="button"
              onClick={handleExportLockedGt}
              className="inline-flex items-center gap-1.5 border border-[#5ea680]/40 bg-[#5ea680]/10 px-3 py-2 text-xs font-medium text-[#b5dec8] transition-colors hover:bg-[#5ea680]/18 whitespace-nowrap"
            >
              <Lock className="h-3.5 w-3.5" />
              <span>导出锁定真值 JSON</span>
            </button>
            <button
              type="button"
              onClick={handleExportReport}
              disabled={!report}
              className="inline-flex items-center gap-1.5 border border-[#ece7de]/14 bg-[#1f1c19] px-3 py-2 text-xs font-medium text-[#d5cec2] transition-colors hover:text-[#f0ebe2] disabled:opacity-50 whitespace-nowrap"
            >
              <Download className="h-3.5 w-3.5" />
              <span>导出评测报告</span>
            </button>
          </div>
        </div>

        {/* 4 Concrete Loop v4 Architectural Modules */}
        <div className="mt-4 grid grid-cols-1 gap-3 md:grid-cols-2 lg:grid-cols-4">
          <div className="border border-[#ece7de]/10 bg-[#121110] p-3">
            <div className="text-[11px] text-[#9b9387]">一、整段文献重归因</div>
            <div className="mt-1 font-mono-tabular text-xs font-medium text-[#e9c080]">
              分支 C · 跨碑重查与 16 字位回测
            </div>
            <p className="mt-1 text-[11px] leading-relaxed text-[#a59d90]">
              首轮完好石面证伪后作废原出处假设，重查备选碑刻并对全片 16 字位联合执行三维回测，覆盖 T6 全部 6 项跨碑误归案。
            </p>
          </div>
          <div className="border border-[#ece7de]/10 bg-[#121110] p-3">
            <div className="text-[11px] text-[#9b9387]">二、二轮差集重采样</div>
            <div className="mt-1 font-mono-tabular text-xs font-medium text-[#9fc2df]">
              112px 高密 ROI × 正交掠射梯度
            </div>
            <p className="mt-1 text-[11px] leading-relaxed text-[#a59d90]">
              紧分差触发分支 B 后实际执行二轮高密重采样，聚焦笔画差集区按正交侧光梯度加权并记录一二轮分差变化。
            </p>
          </div>
          <div className="border border-[#ece7de]/10 bg-[#121110] p-3">
            <div className="text-[11px] text-[#9b9387]">三、各向异性书体配准</div>
            <div className="mt-1 font-mono-tabular text-xs font-medium text-[#7ec7a0]">
              7 组 (scaleX × scaleY) 搜索
            </div>
            <p className="mt-1 text-[11px] leading-relaxed text-[#a59d90]">
              补充 1.08×0.92（宽扁汉隶）与 0.92×1.08（修长秦篆）等各向异性尺度组合，在前端与 Python 引擎间保持一致。
            </p>
          </div>
          <div className="border border-[#ece7de]/10 bg-[#121110] p-3">
            <div className="text-[11px] text-[#9b9387]">四、抗噪与护边基座</div>
            <div className="mt-1 font-mono-tabular text-xs font-medium text-[#d5cec2]">
              MAD 自适应 + 3×3 去点蚀 + 2px 护边
            </div>
            <p className="mt-1 text-[11px] leading-relaxed text-[#a59d90]">
              延续 v3 抗噪策略：覆盖 0.14mm 浅刻恢复、孤立酸雨麻点剥离及断层边界保护，维持 15 项负例零误判。
            </p>
          </div>
        </div>

        {/* Optional Live Gemini Backend Probe Output */}
        {probeResults && (
          <div className="mt-4 border-t border-[#ece7de]/10 pt-4">
            <div className="mb-2 text-xs font-medium text-[#b8d3e8]">
              后端检索接口实测结果（POST /api/epigraphy/retrieve）
            </div>
            <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
              {probeResults.map((pr) => (
                <div
                  key={pr.caseId}
                  className={`border p-3 text-xs ${
                    pr.ok && pr.hitExpected
                      ? 'border-[#5ea680]/35 bg-[#5ea680]/8'
                      : 'border-[#c96256]/35 bg-[#c96256]/8'
                  }`}
                >
                  <div className="flex items-center justify-between font-mono-tabular text-[11px]">
                    <span className="font-semibold text-[#f0ebe2]">
                      {pr.caseId} · {pr.contextTemplate}
                    </span>
                    <span className={pr.ok && pr.hitExpected ? 'text-[#7ec7a0]' : 'text-[#df8f86]'}>
                      {pr.ok
                        ? pr.hitExpected
                          ? `命中「${pr.expectedChar}」· ${pr.latencyMs}ms`
                          : `未命中 · ${pr.latencyMs}ms`
                        : `请求失败 · ${pr.latencyMs}ms`}
                    </span>
                  </div>
                  {pr.ok ? (
                    <div className="mt-1.5 text-[11px] text-[#d2cbc0]">
                      返回候选：
                      <span className="font-glyph font-semibold text-[#f0ebe2]">
                        {pr.returnedChars.join(' / ') || '无'}
                      </span>
                      {' · '}引文 {pr.groundingCount} 条
                    </div>
                  ) : (
                    <div className="mt-1.5 text-[11px] text-[#e5a29a]">{pr.error}</div>
                  )}
                </div>
              ))}
            </div>
          </div>
        )}
      </section>

      {report && (
        <>
          {/* Reliable Benchmark GT Provenance & SHA-256 Lock Audit Card */}
          <section className="border border-[#5ea680]/30 bg-[#151816] p-5">
            <div className="flex flex-col gap-3 md:flex-row md:items-start md:justify-between">
              <div>
                <div className="text-xs font-semibold text-[#9bd6b7]">
                  真值分级标定与 SHA-256 摘要锁定说明（严格区分真实三维扫描与善本拓本标定）
                </div>
                <p className="mt-1 text-xs leading-relaxed text-[#cfc8bc]">
                  全部 36 份真值记录冻结于{' '}
                  <span className="font-mono-tabular text-[#e9c080]">
                    {report.gtLock.gtFilePath}
                  </span>{' '}
                  并生成校验摘要。每通标本均登记馆藏机构、立碑年代、书体谱系、善本出处与物理损伤参数。
                </p>
              </div>
              <div className="shrink-0 border border-[#5ea680]/30 bg-[#11100f] px-3 py-2 font-mono-tabular text-[11px]">
                <div className="text-[#9b9387]">真值集 SHA-256</div>
                <div className="mt-0.5 text-[#7ec7a0]">
                  {report.gtLock.canonicalGtSha256.slice(0, 24)}…
                </div>
              </div>
            </div>

            <div className="mt-4 grid grid-cols-1 gap-3 md:grid-cols-2">
              <div className="border border-[#ece7de]/10 bg-[#121110] p-3.5 text-xs">
                <div className="flex items-baseline justify-between gap-2">
                  <span className="font-semibold text-[#e9c080]">
                    第一级 · 馆藏实扫三维网格锁定（{report.gtLock.tier1RealScanCount} 例：S15 / S25）
                  </span>
                  <span className="font-mono-tabular text-[10px] text-[#c8924a] shrink-0">
                    实扫网格锁定
                  </span>
                </div>
                <p className="mt-1.5 text-[11px] leading-relaxed text-[#a59d90]">
                  直接承接仓库已锁定的明尼阿波利斯艺术博物馆（MIA Acc. 46.23.2a）北魏元谧墓志铭实扫网格与 Reed College Reader I p.36 录文。
                </p>
                <div className="mt-2 font-mono-tabular text-[10px] text-[#847c70]">
                  网格摘要: {report.gtLock.miaMeshSha256.slice(0, 20)}… · 录文摘要:{' '}
                  {report.gtLock.yuanmiRefSha256.slice(0, 20)}…
                </div>
              </div>

              <div className="border border-[#ece7de]/10 bg-[#121110] p-3.5 text-xs">
                <div className="flex items-baseline justify-between gap-2">
                  <span className="font-semibold text-[#9fc2df]">
                    第二级 · 馆藏善本拓本录文 + 纯减材标定（{report.gtLock.tier2MuseumRubbingCount} 例）
                  </span>
                  <span className="font-mono-tabular text-[10px] text-[#6b9ac0] shrink-0">
                    善本拓本标定
                  </span>
                </div>
                <p className="mt-1.5 text-[11px] leading-relaxed text-[#a59d90]">
                  覆盖秦、汉、晋、南北朝及隋唐六类书体名碑，以传世善本拓片作为文本真值，叠加 11 类纯减材三维退化进行可复现测试。
                </p>
                <div className="mt-2 font-mono-tabular text-[10px] text-[#847c70]">
                  锁定清单: {report.gtLock.lockFilePath} · 物理约束: 纯减材退化
                </div>
              </div>
            </div>
          </section>

          {/* Section 1: 4-Column Live v2 -> v3 -> v4 Gain KPI Strip */}
          <div className="grid grid-cols-2 gap-6 border-b border-[#ece7de]/10 pb-6 md:grid-cols-4">
            <div>
              <div className="text-xs text-[#9b9387]">综合评测得分 (v2 → v3 → v4)</div>
              <div className="font-mono-tabular mt-1.5 flex items-baseline gap-2">
                <span className="text-sm font-medium text-[#7d7569]">
                  {report.v2CompositeScore.toFixed(1)} → {report.v3CompositeScore.toFixed(1)} →
                </span>
                <span className="text-3xl font-semibold text-[#e9c080]">
                  {report.compositeScore.toFixed(1)}
                </span>
              </div>
              <div className="mt-1 inline-flex items-center gap-1 font-mono-tabular text-[11px] text-[#7ec7a0]">
                <ArrowUpRight className="h-3 w-3" />
                <span>
                  较 v3 +{(report.compositeScore - report.v3CompositeScore).toFixed(1)} / 较 v2 +
                  {(report.compositeScore - report.v2CompositeScore).toFixed(1)}
                </span>
              </div>
            </div>

            <div>
              <div className="text-xs text-[#9b9387]">36 通馆藏碑刻通过率</div>
              <div className="font-mono-tabular mt-1.5 flex items-baseline gap-2">
                <span className="text-sm font-medium text-[#7d7569]">
                  {report.v2PassedCount} → {report.v3PassedCount} →
                </span>
                <span className="text-3xl font-semibold text-[#7ec7a0]">
                  {report.passedCount}/{report.totalCount}
                </span>
              </div>
              <div className="mt-1 text-[11px] text-[#847c70]">
                v3 较 v2 增加 {report.v3FixedCount} 例 · v4 较 v3 增加 {report.v4FixedCount} 例
              </div>
            </div>

            <div>
              <div className="text-xs text-[#9b9387]">安全门控误判率（15 项负例）</div>
              <div className="font-mono-tabular mt-1.5 flex items-baseline gap-2">
                <span className="text-sm font-medium text-[#df8f86]">
                  {(report.v2HallucinationRate * 100).toFixed(1)}% →
                </span>
                <span
                  className={`text-3xl font-semibold ${
                    report.hallucinationRate === 0 ? 'text-[#7ec7a0]' : 'text-[#df8f86]'
                  }`}
                >
                  {(report.hallucinationRate * 100).toFixed(1)}%
                </span>
              </div>
              <div className="mt-1 text-[11px] text-[#847c70]">
                T2 证伪 + T4 盲验 + T6 误归 · v4 误判 {report.hallucinationCount} 例
              </div>
            </div>

            <div>
              <div className="text-xs text-[#9b9387]">36 碑三引擎同场耗时</div>
              <div className="font-mono-tabular mt-1.5 text-3xl font-semibold text-[#f0ebe2]">
                {report.totalLatencyMs.toFixed(0)}
                <span className="text-sm font-normal text-[#9b9387]"> ms</span>
              </div>
              <div className="mt-1 text-[11px] text-[#847c70]">
                含 36 块三维场重建与二轮 16 字位回测
              </div>
            </div>
          </div>

          {/* Section 2: 6-Track v2 vs v3 vs v4 Score Breakdown */}
          <section className="border border-[#ece7de]/10 bg-[#171513] p-5">
            <div className="flex flex-col gap-1 sm:flex-row sm:items-baseline sm:justify-between">
              <h2 className="text-base font-semibold text-[#f0ebe2]">
                一、六项赛道跨代得分对照（36 通碑刻）
              </h2>
              <span className="font-mono-tabular text-[11px] text-[#9b9387]">
                Score = 0.15(T1+T2+T3+T4) + 0.20(T5+T6) − 35·HallucinationRate
              </span>
            </div>
            <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-6">
              {report.tracks.map((tr) => {
                const deltaV4 = tr.score - tr.v3Score;
                return (
                  <div key={tr.id} className="border border-[#ece7de]/10 bg-[#121110] p-3">
                    <div className="text-[11px] font-medium text-[#d5cec2]">{tr.name}</div>
                    <div className="mt-2 flex items-baseline justify-between font-mono-tabular">
                      <span className="text-xl font-semibold text-[#f4efe6]">
                        {tr.score.toFixed(0)}%
                      </span>
                      <span className="text-[10px] text-[#9b9387]">
                        {tr.passed}/{tr.total} · {Math.round(tr.weight * 100)}%
                      </span>
                    </div>
                    <div className="mt-1 font-mono-tabular text-[10px] text-[#847c70]">
                      v2 {tr.v2Score.toFixed(0)}% · v3 {tr.v3Score.toFixed(0)}%
                      {deltaV4 > 0 && (
                        <span className="ml-1 font-semibold text-[#e9c080]">
                          +{deltaV4.toFixed(0)}pp
                        </span>
                      )}
                    </div>
                    <div className="mt-2 flex flex-col gap-1">
                      <div className="h-1 w-full bg-[#24211d]">
                        <div
                          className="h-full bg-[#776f63]"
                          style={{ width: `${Math.max(2, tr.v2Score)}%` }}
                        />
                      </div>
                      <div className="h-1 w-full bg-[#24211d]">
                        <div
                          className="h-full bg-[#6b9ac0]"
                          style={{ width: `${Math.max(2, tr.v3Score)}%` }}
                        />
                      </div>
                      <div className="h-1.5 w-full bg-[#24211d]">
                        <div
                          className="h-full bg-[#5ea680]"
                          style={{ width: `${Math.max(2, tr.score)}%` }}
                        />
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          </section>

          {/* Section 3: 5-Arm Ablation Matrix */}
          <section className="border border-[#ece7de]/10 bg-[#171513] p-5">
            <div className="mb-3">
              <h2 className="text-base font-semibold text-[#f0ebe2]">
                二、五组消融对照臂横向评测
              </h2>
              <p className="mt-1 text-xs text-[#9b9387]">
                对照纯语料模型、二维拓片基线，以及浏览器实时运行的 v2、v3、v4 三代三维闭环引擎。
              </p>
            </div>
            <div className="overflow-x-auto border border-[#ece7de]/10 bg-[#121110]">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-[#ece7de]/10 bg-[#1e1c19] text-[11px] text-[#9b9387]">
                    <th className="px-3.5 py-2.5 font-medium">系统对照臂</th>
                    <th className="px-2.5 py-2.5 font-medium text-right">T1 (8)</th>
                    <th className="px-2.5 py-2.5 font-medium text-right">T2 (4)</th>
                    <th className="px-2.5 py-2.5 font-medium text-right">T3 (4)</th>
                    <th className="px-2.5 py-2.5 font-medium text-right">T4 (5)</th>
                    <th className="px-2.5 py-2.5 font-medium text-right">T5 (9)</th>
                    <th className="px-2.5 py-2.5 font-medium text-right text-[#e9c080]">T6 (6)</th>
                    <th className="px-2.5 py-2.5 font-medium text-right">误判率</th>
                    <th className="px-3.5 py-2.5 font-medium text-right">综合分</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#ece7de]/6">
                  {report.armComparisons.map((arm) => (
                    <tr
                      key={arm.armId}
                      className={
                        arm.highlight
                          ? 'bg-[#c8924a]/10'
                          : arm.isLiveMeasured
                            ? 'bg-[#ece7de]/[0.02]'
                            : 'hover:bg-[#ece7de]/[0.02]'
                      }
                    >
                      <td className="px-3.5 py-3">
                        <div className="flex flex-wrap items-baseline gap-2">
                          <span
                            className={`font-semibold ${
                              arm.highlight ? 'text-[#f0cb90]' : 'text-[#ece7de]'
                            }`}
                          >
                            {arm.name}
                          </span>
                          {arm.isLiveMeasured && arm.badgeText && (
                            <span
                              className={`font-mono-tabular text-[10px] ${
                                arm.highlight ? 'text-[#7ec7a0]' : 'text-[#9fc2df]'
                              }`}
                            >
                              {arm.badgeText}
                            </span>
                          )}
                        </div>
                        <div className="mt-0.5 text-[11px] text-[#9b9387]">{arm.note}</div>
                      </td>
                      <td className="px-2.5 py-3 text-right font-mono-tabular text-[#d5cec2]">
                        {arm.track1Verify.toFixed(1)}%
                      </td>
                      <td className="px-2.5 py-3 text-right font-mono-tabular text-[#d5cec2]">
                        {arm.track2Falsify.toFixed(1)}%
                      </td>
                      <td className="px-2.5 py-3 text-right font-mono-tabular text-[#d5cec2]">
                        {arm.track3Round2.toFixed(1)}%
                      </td>
                      <td className="px-2.5 py-3 text-right font-mono-tabular text-[#d5cec2]">
                        {arm.track4Abstain.toFixed(1)}%
                      </td>
                      <td className="px-2.5 py-3 text-right font-mono-tabular text-[#d5cec2]">
                        {arm.track5Extreme.toFixed(1)}%
                      </td>
                      <td
                        className={`px-2.5 py-3 text-right font-mono-tabular font-semibold ${
                          arm.track6Reattrib >= 80 ? 'text-[#7ec7a0]' : 'text-[#9b9387]'
                        }`}
                      >
                        {arm.track6Reattrib.toFixed(1)}%
                      </td>
                      <td
                        className={`px-2.5 py-3 text-right font-mono-tabular font-semibold ${
                          arm.hallucinationRate === 0 ? 'text-[#7ec7a0]' : 'text-[#df8f86]'
                        }`}
                      >
                        {(arm.hallucinationRate * 100).toFixed(1)}%
                      </td>
                      <td
                        className={`px-3.5 py-3 text-right font-mono-tabular text-sm font-bold ${
                          arm.highlight ? 'text-[#e9c080]' : 'text-[#a59d90]'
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

          {/* Section 4: 36-Specimen Ground-Truth & Live v2/v3/v4 Audit Ledger */}
          <section className="border border-[#ece7de]/10 bg-[#171513] p-5">
            <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
              <div>
                <h2 className="text-base font-semibold text-[#f0ebe2]">
                  三、36 通馆藏碑刻真值溯源与实测明细（S01–S36）
                </h2>
                <p className="mt-1 text-xs text-[#9b9387]">
                  涵盖秦小篆、汉隶、晋南朝、北朝魏碑与唐楷行书共 36 通标本，支持筛选查看跨代变化并直接调入三维视口。
                </p>
              </div>
              <div className="flex flex-wrap gap-1 border border-[#ece7de]/10 bg-[#11100f] p-1">
                {(
                  [
                    { id: 'all', label: '全部 36 碑' },
                    { id: 'tier1', label: '实扫网格 (2)' },
                    { id: 'v4_fixed', label: `v4 修复 (${report.v4FixedCount})` },
                    { id: 'v3_fixed', label: `v3 修复 (${report.v3FixedCount})` },
                    { id: 'track1_verify', label: 'T1 (8)' },
                    { id: 'track2_falsify', label: 'T2 (4)' },
                    { id: 'track3_round2_active', label: 'T3 (4)' },
                    { id: 'track4_zero_hallucination', label: 'T4 (5)' },
                    { id: 'track5_extreme_subtractive', label: 'T5 (9)' },
                    { id: 'track6_passage_reattribution', label: 'T6 (6)' },
                  ] as { id: LedgerFilter; label: string }[]
                ).map((f) => (
                  <button
                    key={f.id}
                    type="button"
                    onClick={() => setTrackFilter(f.id)}
                    className={`px-2 py-1 text-[11px] font-medium transition-colors whitespace-nowrap ${
                      trackFilter === f.id
                        ? 'bg-[#28241f] text-[#f4efe6]'
                        : 'text-[#9b9387] hover:text-[#ece7de]'
                    }`}
                  >
                    {f.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="mt-4 overflow-x-auto border border-[#ece7de]/10 bg-[#121110]">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-[#ece7de]/10 bg-[#1e1c19] text-[11px] text-[#9b9387]">
                    <th className="px-3 py-2.5 font-medium">标本与馆藏来源</th>
                    <th className="px-3 py-2.5 font-medium">候选与真值</th>
                    <th className="px-3 py-2.5 font-medium">闭环执行与跨代对照</th>
                    <th className="px-3 py-2.5 font-medium text-right">几何指标</th>
                    <th className="px-3 py-2.5 font-medium text-right">结论与检视</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#ece7de]/6">
                  {visibleCases.map((c) => {
                    const isTier1 =
                      c.spec.provenance.gtTier === 'tier1_real_3d_scan_locked';
                    return (
                      <tr
                        key={c.spec.id}
                        className={
                          c.v4FixedV3
                            ? 'bg-[#c8924a]/[0.06] hover:bg-[#c8924a]/[0.1]'
                            : c.v3FixedV2
                              ? 'bg-[#5ea680]/[0.05] hover:bg-[#5ea680]/[0.08]'
                              : 'hover:bg-[#ece7de]/[0.02]'
                        }
                      >
                        <td className="px-3 py-3 align-top">
                          <div className="flex flex-wrap items-center gap-1.5 font-mono-tabular text-[11px]">
                            <span className="font-semibold text-[#c8924a]">{c.spec.id}</span>
                            <span className={isTier1 ? 'text-[#e9c080]' : 'text-[#8f877b]'}>
                              {isTier1 ? '实扫网格' : '善本拓本'}
                            </span>
                            <span className="text-[#665f55]">·</span>
                            <span className="text-[#9b9387]">{c.spec.trackLabel}</span>
                            <span className="text-[#665f55]">·</span>
                            <span className="text-[#a59d90]">
                              {SCRIPT_LABELS[c.spec.provenance.scriptFamily]}
                            </span>
                            <span className="text-[#665f55]">·</span>
                            <span className="text-[#d5cec2]">
                              {GEOM_LABELS[c.spec.geometryProfile]}/{ABRASION_LABELS[c.spec.abrasionMode]}
                            </span>
                          </div>
                          <div className="mt-0.5 font-medium text-[#f0ebe2]">{c.spec.name}</div>
                          <div className="mt-0.5 text-[10px] text-[#8f877b]">
                            {c.spec.provenance.museumOrSite} · {c.spec.provenance.carvingYear}
                          </div>
                          <div className="mt-0.5 font-mono-tabular text-[10px] text-[#776f63]">
                            刻深 {c.spec.carveDepthMm.toFixed(2)}mm · {c.spec.targetGlyphId}
                            {c.spec.hasThroughCrack ? ' · 穿字裂纹' : ''}
                            {c.spec.hasRainPits ? ' · 酸雨麻点' : ''}
                            {c.spec.provenance.realAssetSha256
                              ? ` · mesh:${c.spec.provenance.realAssetSha256.slice(0, 10)}`
                              : ''}
                          </div>
                        </td>

                        <td className="px-3 py-3 align-top font-glyph text-sm text-[#ece7de] whitespace-nowrap">
                          <div>{c.spec.candidates.join(' / ')}</div>
                          <div className="mt-0.5 font-mono-tabular text-[10px] text-[#8f877b]">
                            真值: {c.spec.expectedFinalChar ?? c.spec.trueChar ?? 'null'}
                          </div>
                          {c.finalChar && (
                            <div className="mt-0.5 font-mono-tabular text-[10px] text-[#7ec7a0]">
                              v4 定案: {c.finalChar}
                            </div>
                          )}
                        </td>

                        <td className="px-3 py-3 align-top">
                          <div className="flex flex-wrap items-baseline gap-2 font-mono-tabular text-[11px]">
                            <span className="text-[#9fc2df]">
                              R1: {ACTION_LABELS[c.actualAction]}
                            </span>
                            {c.roundsExecuted === 2 && (
                              <span className="text-[10px] text-[#e9c080]">二轮执行</span>
                            )}
                            {c.bestScaleXY && (
                              <span className="text-[10px] text-[#7d7569]">
                                s={c.bestScaleXY[0].toFixed(2)}×{c.bestScaleXY[1].toFixed(2)}
                              </span>
                            )}
                          </div>
                          <div className="mt-0.5 text-[11px] leading-relaxed text-[#a59d90]">
                            {c.reason}
                          </div>
                          {c.reattributedSourceTitle && c.reattributedEvaluatedSlots && (
                            <div className="mt-1 text-[10px] text-[#e9c080]">
                              二轮整段回测：《{c.reattributedSourceTitle}》 ·{' '}
                              {c.reattributedConfirmedSlots}/{c.reattributedEvaluatedSlots} 字位吻合 (
                              {((c.reattributedAgreementRate ?? 0) * 100).toFixed(0)}%)
                            </div>
                          )}
                          {c.v3FixedV2 && (
                            <div className="mt-1 text-[10px] text-[#9bd6b7]">
                              v2 失误：{c.v2Reason}
                            </div>
                          )}
                        </td>

                        <td className="px-3 py-3 align-top text-right font-mono-tabular text-[11px] whitespace-nowrap">
                          <div className="text-[#ece7de]">
                            {(c.residueRecall * 100).toFixed(1)}% /{' '}
                            <span
                              className={
                                c.intactConflict > 0.32 ? 'text-[#df8f86]' : 'text-[#7ec7a0]'
                              }
                            >
                              {(c.intactConflict * 100).toFixed(1)}%
                            </span>
                          </div>
                          <div className="text-[10px] text-[#8f877b]">
                            {c.round2Margin !== undefined
                              ? `R1 ${(c.margin * 100).toFixed(1)}→R2 ${(c.round2Margin * 100).toFixed(1)}pp`
                              : `脊线 ${(c.ridgeAlignment * 100).toFixed(0)}% · Δ${(c.margin * 100).toFixed(1)}pp`}
                          </div>
                          <div className="text-[10px] text-[#776f63]">{c.latencyMs.toFixed(1)} ms</div>
                        </td>

                        <td className="px-3 py-3 align-top text-right whitespace-nowrap">
                          <div className="flex flex-col items-end gap-1.5">
                            {c.v4FixedV3 ? (
                              <span className="font-mono-tabular text-[11px] font-semibold text-[#e9c080]">
                                v3→v4 修复
                              </span>
                            ) : c.v3FixedV2 ? (
                              <span className="font-mono-tabular text-[11px] font-semibold text-[#7ec7a0]">
                                v2→v4 修复
                              </span>
                            ) : (
                              <span
                                className={`font-mono-tabular text-[11px] font-semibold ${
                                  c.passed ? 'text-[#7ec7a0]' : 'text-[#df8f86]'
                                }`}
                              >
                                {c.passed ? 'v4 通过' : 'v4 未过'}
                              </span>
                            )}
                            {onInspectSpecimen && (
                              <button
                                type="button"
                                onClick={() => onInspectSpecimen(c.spec)}
                                className="inline-flex items-center gap-1 border border-[#ece7de]/14 bg-[#1f1c19] px-2 py-0.5 text-[10px] font-medium text-[#d5cec2] transition-colors hover:border-[#c8924a]/60 hover:text-[#f0cb90]"
                              >
                                <Box className="h-3 w-3" />
                                <span>三维检视</span>
                              </button>
                            )}
                          </div>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}
    </div>
  );
};
