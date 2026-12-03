import React, { useEffect, useState } from 'react';
import {
  ArrowUpRight,
  Box,
  Download,
  Globe,
  Lock,
  Play,
  RefreshCw,
  ShieldCheck,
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
      {/* Section 0: Stele3D-Bench v4 Overview, v4 Loop Upgrades & Action Bar */}
      <section className="border border-white/10 bg-[#13171d] p-5">
        <div className="flex flex-col gap-3 md:flex-row md:items-center md:justify-between">
          <div>
            <div className="text-[11px] font-medium text-[#d99b43]">
              Stele3D-Bench v4 · 36 份历代馆藏碑刻（S01–S36）× 6 大赛道 · v2 / v3 / v4 同场实时实测
            </div>
            <h2 className="mt-1 text-base font-semibold text-[#f8fafc]">
              自主二轮闭环 Loop v4 升级与可审计 Benchmark GT 评测台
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
              <span>{running ? '执行 36 碑三引擎实测中…' : '重跑 36 碑 v2/v3/v4 实测'}</span>
            </button>
            <button
              type="button"
              onClick={handleRunGeminiProbe}
              disabled={probeLoading}
              className="inline-flex items-center gap-1.5 border border-[#5aa7e8]/45 bg-[#5aa7e8]/12 px-3 py-2 text-xs font-medium text-[#bae6fd] transition-colors hover:bg-[#5aa7e8]/20 disabled:opacity-60 whitespace-nowrap"
            >
              <Globe className="h-3.5 w-3.5" />
              <span>{probeLoading ? '探测 Gemini 中…' : '实测 Gemini 检索 (3例)'}</span>
            </button>
            <button
              type="button"
              onClick={handleExportLockedGt}
              className="inline-flex items-center gap-1.5 border border-[#3fb97f]/40 bg-[#3fb97f]/10 px-3 py-2 text-xs font-medium text-[#a7f3d0] transition-colors hover:bg-[#3fb97f]/18 whitespace-nowrap"
            >
              <Lock className="h-3.5 w-3.5" />
              <span>导出锁定 GT JSON</span>
            </button>
            <button
              type="button"
              onClick={handleExportReport}
              disabled={!report}
              className="inline-flex items-center gap-1.5 border border-white/12 bg-[#1a2029] px-3 py-2 text-xs font-medium text-[#cbd5e1] transition-colors hover:text-[#f8fafc] disabled:opacity-50 whitespace-nowrap"
            >
              <Download className="h-3.5 w-3.5" />
              <span>导出 v4 报告</span>
            </button>
          </div>
        </div>

        {/* 4 Concrete v4 Agent Loop Upgrades */}
        <div className="mt-4 grid grid-cols-1 gap-3 md:grid-cols-2 lg:grid-cols-4">
          <div className="border border-white/8 bg-[#0e1115] p-3">
            <div className="text-[11px] text-[#8b96a6]">Loop v4 升级 1 · 自主整段重归因</div>
            <div className="mt-1 font-mono-tabular text-xs font-semibold text-[#f2c376]">
              分支 C → 跨碑重查 + 16 字位回测
            </div>
            <p className="mt-1 text-[11px] leading-relaxed text-[#94a3b8]">
              不再止步于单字告警：首轮石面证伪后自动作废错误出处、检索备选碑刻并对全片 16 字位联合执行 3D 回测，攻克 T6 全部 6 项跨碑误归案。
            </p>
          </div>
          <div className="border border-white/8 bg-[#0e1115] p-3">
            <div className="text-[11px] text-[#8b96a6]">Loop v4 升级 2 · 真实二轮差集重拍</div>
            <div className="mt-1 font-mono-tabular text-xs font-semibold text-[#5aa7e8]">
              112px 高密 ROI × 正交掠射梯度
            </div>
            <p className="mt-1 text-[11px] leading-relaxed text-[#94a3b8]">
              分支 B 紧分差触发后真实执行二轮高密重采样，聚焦 B₁⊕B₂ 笔画差集区按正交侧光梯度加权，输出实测一二轮分差增益。
            </p>
          </div>
          <div className="border border-white/8 bg-[#0e1115] p-3">
            <div className="text-[11px] text-[#8b96a6]">Loop v4 升级 3 · 各向异性书体配准</div>
            <div className="mt-1 font-mono-tabular text-xs font-semibold text-[#3fb97f]">
              7 组 (scaleX × scaleY) 搜索
            </div>
            <p className="mt-1 text-[11px] leading-relaxed text-[#94a3b8]">
              新增 1.08×0.92（宽扁汉隶：史晨/华山/衡方）与 0.92×1.08（修长秦篆：泰山/峄山）各向异性模板尺度，TS/Python 双端同步。
            </p>
          </div>
          <div className="border border-white/8 bg-[#0e1115] p-3">
            <div className="text-[11px] text-[#8b96a6]">基座防线 · 极浅/麻点/护边带</div>
            <div className="mt-1 font-mono-tabular text-xs font-semibold text-[#cbd5e1]">
              MAD 自适应 + 3×3 去点蚀 + 2px 护边
            </div>
            <p className="mt-1 text-[11px] leading-relaxed text-[#94a3b8]">
              继承 v3 极端减材抗噪底座：0.14mm 极浅刻恢复、孤立酸雨麻点剥离、斜断层/角崩边界保护，36 碑安全门控零幻觉。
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
          {/* Reliable Benchmark GT Provenance & SHA-256 Lock Audit Card */}
          <section className="border border-[#3fb97f]/30 bg-[#121917] p-5">
            <div className="flex flex-col gap-3 md:flex-row md:items-start md:justify-between">
              <div className="flex items-start gap-2.5">
                <ShieldCheck className="mt-0.5 h-5 w-5 shrink-0 text-[#3fb97f]" />
                <div>
                  <div className="text-xs font-semibold text-[#a7f3d0]">
                    可靠 Benchmark GT 分级标定与 SHA-256 加密锁定协议（防数据漂移 · 诚实区分实扫与拓本标定）
                  </div>
                  <p className="mt-1 text-xs leading-relaxed text-[#cbd5e1]">
                    全部 36 份 GT 已冻结于{' '}
                    <span className="font-mono-tabular text-[#f2c376]">
                      {report.gtLock.gtFilePath}
                    </span>{' '}
                    并通过 Python 校验脚本生成不可篡改摘要锁定。每条标本强制登记馆藏机构、立碑年代、书体谱系、善本拓本出处与物理参数。
                  </p>
                </div>
              </div>
              <div className="shrink-0 border border-[#3fb97f]/35 bg-[#0e1115] px-3 py-2 font-mono-tabular text-[11px]">
                <div className="text-[#8b96a6]">Canonical GT SHA-256</div>
                <div className="mt-0.5 text-[#3fb97f]">
                  {report.gtLock.canonicalGtSha256.slice(0, 24)}…
                </div>
              </div>
            </div>

            <div className="mt-4 grid grid-cols-1 gap-3 md:grid-cols-2">
              <div className="border border-white/10 bg-[#0e1115] p-3.5 text-xs">
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-[#f2c376]">
                    Tier-1 · 馆藏真实 3D 扫描锁定 GT（{report.gtLock.tier1RealScanCount} 例：S15 / S25）
                  </span>
                  <span className="border border-[#d99b43]/40 bg-[#d99b43]/15 px-1.5 py-0.5 font-mono-tabular text-[10px] text-[#f2c376]">
                    REAL 3D SCAN LOCKED
                  </span>
                </div>
                <p className="mt-1.5 text-[11px] leading-relaxed text-[#94a3b8]">
                  直接承接仓库已锁定的明尼阿波利斯艺术博物馆（MIA Acc. 46.23.2a）北魏元谧墓志铭实扫网格与 Reed College Reader I p.36（Jie Shi 录文，实扫 12 字「一人勞翔鵷脩高寢永何終第」）。
                </p>
                <div className="mt-2 font-mono-tabular text-[10px] text-[#7b8796]">
                  mesh_sha256: {report.gtLock.miaMeshSha256.slice(0, 20)}… · ref_sha256:{' '}
                  {report.gtLock.yuanmiRefSha256.slice(0, 20)}…
                </div>
              </div>

              <div className="border border-white/10 bg-[#0e1115] p-3.5 text-xs">
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-[#bae6fd]">
                    Tier-2 · 馆藏善本拓本录文 + 3D 确定性纯减材标定（{report.gtLock.tier2MuseumRubbingCount} 例）
                  </span>
                  <span className="border border-[#5aa7e8]/40 bg-[#5aa7e8]/12 px-1.5 py-0.5 font-mono-tabular text-[10px] text-[#bae6fd]">
                    MUSEUM RUBBING GT
                  </span>
                </div>
                <p className="mt-1.5 text-[11px] leading-relaxed text-[#94a3b8]">
                  横跨秦/汉/晋/南北朝/隋唐 6 大书体（西安碑林、曲阜孔庙、故宫、国图、泰安岱庙、大英图书馆、云南曲靖等馆藏名碑），以传世善本拓片为文本真值，叠加 11 类纯减材 3D 损伤（零漂浮遮挡物）进行可复现压测。
                </p>
                <div className="mt-2 font-mono-tabular text-[10px] text-[#7b8796]">
                  lock_file: {report.gtLock.lockFilePath} · 物理契约: pure_subtractive_only
                </div>
              </div>
            </div>
          </section>

          {/* Section 1: 4-Column Live v2 -> v3 -> v4 Gain KPI Strip */}
          <div className="grid grid-cols-2 gap-6 border-b border-white/8 pb-6 md:grid-cols-4">
            <div>
              <div className="text-xs text-[#8b96a6]">Stele3D-Score v4 实测跃升</div>
              <div className="font-mono-tabular mt-1.5 flex items-baseline gap-2">
                <span className="text-sm font-medium text-[#64748b]">
                  {report.v2CompositeScore.toFixed(1)} → {report.v3CompositeScore.toFixed(1)} →
                </span>
                <span className="text-3xl font-semibold text-[#d99b43]">
                  {report.compositeScore.toFixed(1)}
                </span>
              </div>
              <div className="mt-1 inline-flex items-center gap-1 font-mono-tabular text-[11px] text-[#3fb97f]">
                <ArrowUpRight className="h-3 w-3" />
                <span>
                  较 v3 +{(report.compositeScore - report.v3CompositeScore).toFixed(1)} / 较 v2 +
                  {(report.compositeScore - report.v2CompositeScore).toFixed(1)}
                </span>
              </div>
            </div>

            <div>
              <div className="text-xs text-[#8b96a6]">36 份历代碑刻通过率</div>
              <div className="font-mono-tabular mt-1.5 flex items-baseline gap-2">
                <span className="text-sm font-medium text-[#64748b]">
                  {report.v2PassedCount} → {report.v3PassedCount} →
                </span>
                <span className="text-3xl font-semibold text-[#3fb97f]">
                  {report.passedCount}/{report.totalCount}
                </span>
              </div>
              <div className="mt-1 text-[11px] text-[#7b8796]">
                v3 修复 v2 +{report.v3FixedCount} 例 · v4 自主重归因再破 +{report.v4FixedCount} 例
              </div>
            </div>

            <div>
              <div className="text-xs text-[#8b96a6]">安全门控幻觉率（15 项负例）</div>
              <div className="font-mono-tabular mt-1.5 flex items-baseline gap-2">
                <span className="text-sm font-medium text-[#f472b6]">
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
                T2 证伪 + T4 盲验 + T6 误归 · v4 幻觉 {report.hallucinationCount} 例
              </div>
            </div>

            <div>
              <div className="text-xs text-[#8b96a6]">36 碑三引擎同场耗时</div>
              <div className="font-mono-tabular mt-1.5 text-3xl font-semibold text-[#f1f5f9]">
                {report.totalLatencyMs.toFixed(0)}
                <span className="text-sm font-normal text-[#8b96a6]"> ms</span>
              </div>
              <div className="mt-1 text-[11px] text-[#7b8796]">
                含 36 块 3D 重建 + v2/v3/v4 + 二轮 16 字位回测
              </div>
            </div>
          </div>

          {/* Section 2: 6-Track v2 vs v3 vs v4 Score Breakdown */}
          <section className="border border-white/8 bg-[#13171d] p-5">
            <div className="flex flex-col gap-1 sm:flex-row sm:items-baseline sm:justify-between">
              <h2 className="text-base font-semibold text-[#f1f5f9]">
                01. Stele3D-Bench v4 六大赛道 v2 → v3 → v4 实时对照（36 碑）
              </h2>
              <span className="font-mono-tabular text-[11px] text-[#8b96a6]">
                Score = 0.15(T1+T2+T3+T4) + 0.20(T5+T6) − 35·HallucinationRate
              </span>
            </div>
            <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-6">
              {report.tracks.map((tr) => {
                const deltaV4 = tr.score - tr.v3Score;
                return (
                  <div key={tr.id} className="border border-white/8 bg-[#0e1115] p-3">
                    <div className="text-[11px] font-medium text-[#cbd5e1]">{tr.name}</div>
                    <div className="mt-2 flex items-baseline justify-between font-mono-tabular">
                      <span className="text-xl font-semibold text-[#f8fafc]">
                        {tr.score.toFixed(0)}%
                      </span>
                      <span className="text-[10px] text-[#8b96a6]">
                        {tr.passed}/{tr.total} · {Math.round(tr.weight * 100)}%
                      </span>
                    </div>
                    <div className="mt-1 font-mono-tabular text-[10px] text-[#64748b]">
                      v2 {tr.v2Score.toFixed(0)}% · v3 {tr.v3Score.toFixed(0)}%
                      {deltaV4 > 0 && (
                        <span className="ml-1 font-semibold text-[#f2c376]">
                          +{deltaV4.toFixed(0)}pp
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
                      <div className="h-1 w-full bg-[#1e242e]">
                        <div
                          className="h-full bg-[#5aa7e8]"
                          style={{ width: `${Math.max(2, tr.v3Score)}%` }}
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

          {/* Section 3: 5-Arm Ablation Matrix */}
          <section className="border border-white/8 bg-[#13171d] p-5">
            <div className="mb-3">
              <h2 className="text-base font-semibold text-[#f1f5f9]">
                02. 五组对照臂横向评测（Arm C v2 / Arm D v3 / Arm E v4 均为浏览器实时同场实测）
              </h2>
              <p className="mt-1 text-xs text-[#8b96a6]">
                清晰呈现从纯语料 LLM → 2D 拓片 → Stele3D v2（单轮固定阈值）→ v3（自适应去点蚀）→ v4（自主二轮闭环 + 跨碑整段重归因）的逐代收益。
              </p>
            </div>
            <div className="overflow-x-auto border border-white/8 bg-[#0e1115]">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-white/8 bg-[#181d25] text-[11px] text-[#8b96a6]">
                    <th className="px-3.5 py-2.5 font-medium">系统对照臂</th>
                    <th className="px-2.5 py-2.5 font-medium text-right">T1 (8)</th>
                    <th className="px-2.5 py-2.5 font-medium text-right">T2 (4)</th>
                    <th className="px-2.5 py-2.5 font-medium text-right">T3 (4)</th>
                    <th className="px-2.5 py-2.5 font-medium text-right">T4 (5)</th>
                    <th className="px-2.5 py-2.5 font-medium text-right">T5 (9)</th>
                    <th className="px-2.5 py-2.5 font-medium text-right text-[#f2c376]">T6 (6)</th>
                    <th className="px-2.5 py-2.5 font-medium text-right">幻觉率</th>
                    <th className="px-3.5 py-2.5 font-medium text-right">Score v4</th>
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
                          {arm.isLiveMeasured && arm.badgeText && (
                            <span
                              className={`border px-1.5 py-0.5 font-mono-tabular text-[10px] ${
                                arm.highlight
                                  ? 'border-[#3fb97f]/45 bg-[#3fb97f]/15 text-[#3fb97f]'
                                  : 'border-[#5aa7e8]/40 bg-[#5aa7e8]/12 text-[#bae6fd]'
                              }`}
                            >
                              {arm.badgeText}
                            </span>
                          )}
                        </div>
                        <div className="mt-0.5 text-[11px] text-[#8b96a6]">{arm.note}</div>
                      </td>
                      <td className="px-2.5 py-3 text-right font-mono-tabular text-[#cbd5e1]">
                        {arm.track1Verify.toFixed(1)}%
                      </td>
                      <td className="px-2.5 py-3 text-right font-mono-tabular text-[#cbd5e1]">
                        {arm.track2Falsify.toFixed(1)}%
                      </td>
                      <td className="px-2.5 py-3 text-right font-mono-tabular text-[#cbd5e1]">
                        {arm.track3Round2.toFixed(1)}%
                      </td>
                      <td className="px-2.5 py-3 text-right font-mono-tabular text-[#cbd5e1]">
                        {arm.track4Abstain.toFixed(1)}%
                      </td>
                      <td className="px-2.5 py-3 text-right font-mono-tabular text-[#cbd5e1]">
                        {arm.track5Extreme.toFixed(1)}%
                      </td>
                      <td
                        className={`px-2.5 py-3 text-right font-mono-tabular font-semibold ${
                          arm.track6Reattrib >= 80 ? 'text-[#3fb97f]' : 'text-[#94a3b8]'
                        }`}
                      >
                        {arm.track6Reattrib.toFixed(1)}%
                      </td>
                      <td
                        className={`px-2.5 py-3 text-right font-mono-tabular font-semibold ${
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

          {/* Section 4: 36-Specimen Ground-Truth & Live v2/v3/v4 Audit Ledger */}
          <section className="border border-white/8 bg-[#13171d] p-5">
            <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
              <div>
                <h2 className="text-base font-semibold text-[#f1f5f9]">
                  03. 36 份馆藏碑刻 GT 溯源与 v2 / v3 / v4 实测账本（S01–S36）
                </h2>
                <p className="mt-1 text-xs text-[#8b96a6]">
                  覆盖秦小篆、汉隶、晋南朝、北魏/东魏、初/盛/晚唐楷行共 36 碑；展示馆藏溯源、GT 分级、二轮重归因/ROI 增益与一键 3D 检视。
                </p>
              </div>
              <div className="flex flex-wrap gap-1 border border-white/8 bg-[#0e1115] p-1">
                {(
                  [
                    { id: 'all', label: '全部 36 碑' },
                    { id: 'tier1', label: 'Tier-1 实扫 (2)' },
                    { id: 'v4_fixed', label: `v4 重归因修复 (${report.v4FixedCount})` },
                    { id: 'v3_fixed', label: `v3 抗噪修复 (${report.v3FixedCount})` },
                    { id: 'track1_verify', label: 'T1 (8)' },
                    { id: 'track2_falsify', label: 'T2 (4)' },
                    { id: 'track3_round2_active', label: 'T3 (4)' },
                    { id: 'track4_zero_hallucination', label: 'T4 (5)' },
                    { id: 'track5_extreme_subtractive', label: 'T5 (9)' },
                    { id: 'track6_passage_reattribution', label: 'T6 重归因 (6)' },
                  ] as { id: LedgerFilter; label: string }[]
                ).map((f) => (
                  <button
                    key={f.id}
                    type="button"
                    onClick={() => setTrackFilter(f.id)}
                    className={`px-2 py-1 text-[11px] font-medium transition-colors whitespace-nowrap ${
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
                    <th className="px-3 py-2.5 font-medium">碑刻标本 · 馆藏溯源与 GT 分级</th>
                    <th className="px-3 py-2.5 font-medium">入参 / 锁定 GT</th>
                    <th className="px-3 py-2.5 font-medium">Loop v4 自主闭环实测与跨代对比</th>
                    <th className="px-3 py-2.5 font-medium text-right">几何指标</th>
                    <th className="px-3 py-2.5 font-medium text-right">v2→v3→v4 / 检视</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/6">
                  {visibleCases.map((c) => {
                    const isTier1 =
                      c.spec.provenance.gtTier === 'tier1_real_3d_scan_locked';
                    return (
                      <tr
                        key={c.spec.id}
                        className={
                          c.v4FixedV3
                            ? 'bg-[#d99b43]/[0.06] hover:bg-[#d99b43]/[0.1]'
                            : c.v3FixedV2
                              ? 'bg-[#3fb97f]/[0.05] hover:bg-[#3fb97f]/[0.08]'
                              : 'hover:bg-white/[0.02]'
                        }
                      >
                        <td className="px-3 py-3 align-top">
                          <div className="flex flex-wrap items-center gap-1.5 font-mono-tabular text-[11px]">
                            <span className="font-semibold text-[#d99b43]">{c.spec.id}</span>
                            <span
                              className={`border px-1 py-0.2 text-[9px] font-semibold ${
                                isTier1
                                  ? 'border-[#d99b43]/50 bg-[#d99b43]/15 text-[#f2c376]'
                                  : 'border-white/12 bg-white/[0.04] text-[#94a3b8]'
                              }`}
                            >
                              {isTier1 ? 'TIER-1 实扫' : 'TIER-2 拓本GT'}
                            </span>
                            <span className="text-[#8b96a6]">{c.spec.trackLabel}</span>
                            <span className="text-[#64748b]">·</span>
                            <span className="text-[#94a3b8]">
                              {SCRIPT_LABELS[c.spec.provenance.scriptFamily]}
                            </span>
                            <span className="text-[#64748b]">·</span>
                            <span className="text-[#cbd5e1]">
                              {GEOM_LABELS[c.spec.geometryProfile]}/{ABRASION_LABELS[c.spec.abrasionMode]}
                            </span>
                          </div>
                          <div className="mt-0.5 font-medium text-[#f1f5f9]">{c.spec.name}</div>
                          <div className="mt-0.5 text-[10px] text-[#7b8796]">
                            {c.spec.provenance.museumOrSite} · {c.spec.provenance.carvingYear}
                          </div>
                          <div className="mt-0.5 font-mono-tabular text-[10px] text-[#64748b]">
                            刻深 {c.spec.carveDepthMm.toFixed(2)}mm · {c.spec.targetGlyphId}
                            {c.spec.hasThroughCrack ? ' · 穿字裂纹' : ''}
                            {c.spec.hasRainPits ? ' · 酸雨麻点' : ''}
                            {c.spec.provenance.realAssetSha256
                              ? ` · mesh:${c.spec.provenance.realAssetSha256.slice(0, 10)}`
                              : ''}
                          </div>
                        </td>

                        <td className="px-3 py-3 align-top font-glyph text-sm text-[#e6eaf0] whitespace-nowrap">
                          <div>{c.spec.candidates.join(' / ')}</div>
                          <div className="mt-0.5 font-mono-tabular text-[10px] text-[#7b8796]">
                            真值: {c.spec.expectedFinalChar ?? c.spec.trueChar ?? 'null'}
                          </div>
                          {c.finalChar && (
                            <div className="mt-0.5 font-mono-tabular text-[10px] text-[#3fb97f]">
                              v4 定案: {c.finalChar}
                            </div>
                          )}
                        </td>

                        <td className="px-3 py-3 align-top">
                          <div className="flex flex-wrap items-center gap-2 font-mono-tabular text-[11px]">
                            <span className="text-[#bae6fd]">
                              R1: {ACTION_LABELS[c.actualAction]}
                            </span>
                            {c.roundsExecuted === 2 && (
                              <span className="border border-[#d99b43]/40 bg-[#d99b43]/15 px-1.5 py-0.2 text-[10px] text-[#f2c376]">
                                2-Round 自主执行
                              </span>
                            )}
                            {c.bestScaleXY && (
                              <span className="text-[10px] text-[#64748b]">
                                s={c.bestScaleXY[0].toFixed(2)}×{c.bestScaleXY[1].toFixed(2)}
                              </span>
                            )}
                          </div>
                          <div className="mt-0.5 text-[11px] leading-relaxed text-[#94a3b8]">
                            {c.reason}
                          </div>
                          {c.reattributedSourceTitle && c.reattributedEvaluatedSlots && (
                            <div className="mt-1 border-l-2 border-[#d99b43]/70 pl-2 text-[10px] text-[#fde68a]">
                              二轮整段回测：《{c.reattributedSourceTitle}》 ·{' '}
                              {c.reattributedConfirmedSlots}/{c.reattributedEvaluatedSlots} 字位 3D 吻合 (
                              {((c.reattributedAgreementRate ?? 0) * 100).toFixed(0)}%)
                            </div>
                          )}
                          {c.v3FixedV2 && (
                            <div className="mt-1 border-l-2 border-[#3fb97f]/60 pl-2 text-[10px] text-[#a7f3d0]">
                              v2 失误：{c.v2Reason}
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
                            {c.round2Margin !== undefined
                              ? `R1 ${(c.margin * 100).toFixed(1)}→R2 ${(c.round2Margin * 100).toFixed(1)}pp`
                              : `脊线 ${(c.ridgeAlignment * 100).toFixed(0)}% · Δ${(c.margin * 100).toFixed(1)}pp`}
                          </div>
                          <div className="text-[10px] text-[#64748b]">{c.latencyMs.toFixed(1)} ms</div>
                        </td>

                        <td className="px-3 py-3 align-top text-right whitespace-nowrap">
                          <div className="flex flex-col items-end gap-1.5">
                            {c.v4FixedV3 ? (
                              <span className="inline-block border border-[#d99b43]/60 bg-[#d99b43]/20 px-2 py-0.5 font-mono-tabular text-[10px] font-semibold text-[#fde68a]">
                                v3 FAIL → v4 PASS
                              </span>
                            ) : c.v3FixedV2 ? (
                              <span className="inline-block border border-[#3fb97f]/60 bg-[#3fb97f]/20 px-2 py-0.5 font-mono-tabular text-[10px] font-semibold text-[#6ee7b7]">
                                v2 FAIL → v4 PASS
                              </span>
                            ) : (
                              <span
                                className={`inline-block border px-2 py-0.5 font-mono-tabular text-[11px] font-semibold ${
                                  c.passed
                                    ? 'border-[#3fb97f]/40 bg-[#3fb97f]/15 text-[#3fb97f]'
                                    : 'border-[#e62c96]/40 bg-[#e62c96]/15 text-[#f472b6]'
                                }`}
                              >
                                {c.passed ? 'v4 PASS' : 'v4 FAIL'}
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
