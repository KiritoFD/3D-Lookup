import { ArrowRight, BookOpen, Download, Layers, Presentation, SlidersHorizontal } from 'lucide-react';
import {
  CLUSTER_GPU_STATUS,
  EXECUTIVE_KPIS,
  RESEARCH_PILLARS,
  type ExperimentTrackId,
} from '../../data/showcaseData';
import { ShowcaseImage, type LightboxAsset } from './FigureLightbox';

interface OverviewSectionProps {
  onOpenDeck: (slideNumber?: number, fullscreen?: boolean) => void;
  onOpenTrack: (trackId: ExperimentTrackId) => void;
  onOpenDoc: (docPath: string) => void;
  onOpenWorkbench3D: () => void;
  onZoomFigure: (asset: LightboxAsset) => void;
}

export function OverviewSection({
  onOpenDeck,
  onOpenTrack,
  onOpenDoc,
  onOpenWorkbench3D,
  onZoomFigure,
}: OverviewSectionProps) {
  return (
    <div className="mx-auto max-w-[1380px] px-5 pb-20 pt-8 sm:px-8 lg:px-10">
      {/* Editorial Hero */}
      <section className="grid grid-cols-1 items-start gap-10 border-b border-[#DDD6C8] pb-12 lg:grid-cols-12 lg:gap-12">
        <div className="lg:col-span-7">
          <div className="font-mono-tabular text-xs font-medium tracking-[0.14em] text-[#1D6B5C] uppercase">
            3D-Lookup · Stele3D · 2026-12-24 23:05 CST 实验进展汇报
          </div>

          <h1 className="mt-4 font-display text-[36px] font-bold leading-[1.14] tracking-[-0.02em] text-[#1B2430] sm:text-[46px]">
            碑刻残损数据构建、
            <br />
            多架构修复与真实评测闭环
          </h1>

          <p className="mt-5 max-w-[60ch] text-[15.5px] leading-[1.75] text-[#4A5360]">
            本平台整合 2026 年 12 月 24 日全线实验成果、整理后的规范化文档体系，以及扩充精修后的
            <strong className="font-semibold text-[#1B2430]"> 16 页完整汇报演示文稿</strong>
            ：贯通 Fracture-Floor 2.5D/3D 物理残损构数、YD-Net × DS V7.1、Qwen2.1 256² 原生压缩、
            InternVL-U / StdAlignUNet v2、3090 real490 / HSR50 真实分级评测，以及前端 VLM、Edge v9.4.2
            与 BAGEL 工具审计。
          </p>

          <div className="mt-8 flex flex-wrap items-center gap-3">
            <button
              type="button"
              onClick={() => onOpenDeck(1, false)}
              className="inline-flex items-center gap-2 bg-[#1D6B5C] px-5 py-2.5 text-sm font-semibold text-white transition-colors hover:bg-[#165448]"
            >
              <Presentation className="h-4 w-4" />
              <span>浏览 16 页精修演示</span>
            </button>
            <a
              href="/api/ppt/download/stele_damage_data_construction.pptx"
              download="stele_damage_data_construction.pptx"
              className="inline-flex items-center gap-2 border border-[#1B2430] bg-white px-4 py-2.5 text-sm font-medium text-[#1B2430] transition-colors hover:bg-[#EFEAE0]"
            >
              <Download className="h-4 w-4" />
              <span>下载精修 PPTX</span>
            </a>
            <button
              type="button"
              onClick={() => onOpenTrack('yd_v71')}
              className="inline-flex items-center gap-2 border border-[#DDD6C8] bg-[#FAF8F4] px-4 py-2.5 text-sm font-medium text-[#1B2430] transition-colors hover:border-[#1D6B5C] hover:text-[#1D6B5C]"
            >
              <SlidersHorizontal className="h-4 w-4" />
              <span>进入交互实验台</span>
            </button>
          </div>

          <div className="mt-7 flex flex-wrap items-center gap-x-5 gap-y-2 border-t border-[#E6E0D4] pt-4 text-xs text-[#5F6875]">
            <span>交付资产：16 页 PPTX + XeLaTeX Beamer 源码</span>
            <span>·</span>
            <span>60 张原始实拍与实验曲线</span>
            <span>·</span>
            <button
              type="button"
              onClick={() => onOpenDoc('01-overview/RESEARCH_SUMMARY_AND_NEXT_PLAN.md')}
              className="font-medium text-[#1D6B5C] underline-offset-4 hover:underline"
            >
              阅读阶段总结与研究计划
            </button>
            <span>·</span>
            <button
              type="button"
              onClick={() => onOpenDoc('02-physics-and-data/PHYSICS_SIMULATION_ANALYSIS.md')}
              className="font-medium text-[#B36B16] underline-offset-4 hover:underline"
            >
              物理模拟深度思考
            </button>
          </div>
        </div>

        {/* Archival 2x2 Evidence Collage */}
        <div className="grid grid-cols-2 gap-3 lg:col-span-5">
          <ShowcaseImage
            src="/showcase-assets/c6_dam.png"
            alt="2.5D Fracture-Floor 物理断层残损"
            caption="① Fracture-Floor 物理残损"
            className="aspect-[4/3]"
            imgClassName="h-full w-full object-cover"
            onZoom={onZoomFigure}
          />
          <ShowcaseImage
            src="/showcase-assets/yd_v71_mae.png"
            alt="YD-Net × DS V7.1 MAE 验证曲线"
            caption="② YD V7.1 v3 MAE 0.0546"
            className="aspect-[4/3]"
            onZoom={onZoomFigure}
          />
          <ShowcaseImage
            src="/showcase-assets/test490_severity.png"
            alt="real490 四级残损评测分布"
            caption="③ real490 分级评测"
            className="aspect-[4/3]"
            onZoom={onZoomFigure}
          />
          <ShowcaseImage
            src="/showcase-assets/v94d_FS159_left.jpg"
            alt="Edge Agent v9.4.2 FS159 左缘清理"
            caption="④ Edge v9.4.2 真实清理"
            className="aspect-[4/3]"
            imgClassName="h-full w-full object-cover"
            onZoom={onZoomFigure}
          />
        </div>
      </section>

      {/* Executive 4-Column KPI Strip */}
      <section className="grid grid-cols-1 gap-px border-b border-[#DDD6C8] bg-[#DDD6C8] sm:grid-cols-2 lg:grid-cols-4">
        {EXECUTIVE_KPIS.map((kpi) => {
          const accentText =
            kpi.tone === 'amber'
              ? 'text-[#B36B16]'
              : kpi.tone === 'crimson'
                ? 'text-[#B23A2E]'
                : 'text-[#1D6B5C]';
          return (
            <button
              key={kpi.label}
              type="button"
              onClick={() => onOpenDeck(kpi.jumpSlide, false)}
              className="group flex flex-col items-start bg-white p-6 text-left transition-colors hover:bg-[#FAF8F4]"
            >
              <span className="text-xs font-medium text-[#5F6875]">{kpi.label}</span>
              <span className={`mt-2 font-mono-tabular text-[34px] font-semibold leading-none tracking-tight ${accentText}`}>
                {kpi.value}
              </span>
              <span className="mt-2 font-mono-tabular text-xs font-medium text-[#1B2430]">
                {kpi.delta}
              </span>
              <p className="mt-2 text-xs leading-relaxed text-[#5F6875]">{kpi.detail}</p>
              <span className="mt-4 inline-flex items-center gap-1 text-xs font-medium text-[#1D6B5C] group-hover:underline">
                定位至第 {String(kpi.jumpSlide).padStart(2, '0')} 页
                <ArrowRight className="h-3.5 w-3.5" />
              </span>
            </button>
          );
        })}
      </section>

      {/* Four Research Pillars */}
      <section className="mt-14">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <div className="font-mono-tabular text-xs tracking-[0.12em] text-[#1D6B5C] uppercase">
              Research Architecture · Four Tracks
            </div>
            <h2 className="mt-1.5 font-display text-2xl font-bold text-[#1B2430] sm:text-[28px]">
              四大核心研究板块与精修演示映射
            </h2>
          </div>
          <button
            type="button"
            onClick={onOpenWorkbench3D}
            className="inline-flex items-center gap-1.5 text-sm font-medium text-[#1D6B5C] hover:underline"
          >
            <Layers className="h-4 w-4" />
            <span>切换至交互式 3D 碑刻取证工作台</span>
            <ArrowRight className="h-4 w-4" />
          </button>
        </div>

        <div className="mt-6 grid grid-cols-1 gap-5 md:grid-cols-2 lg:grid-cols-4">
          {RESEARCH_PILLARS.map((pillar) => (
            <article
              key={pillar.index}
              className="flex flex-col border border-[#DDD6C8] bg-white transition-colors hover:border-[#1D6B5C]/55"
            >
              <div className="relative h-40 overflow-hidden border-b border-[#EAE4D8] bg-[#FAF8F4]">
                <img
                  src={pillar.image}
                  alt={pillar.title}
                  loading="lazy"
                  referrerPolicy="no-referrer"
                  className="h-full w-full object-cover"
                />
                <div className="absolute left-3 top-3 bg-[#1B2430]/88 px-2 py-0.5 font-mono-tabular text-[11px] font-medium text-[#F6F3EC]">
                  {pillar.index}
                </div>
              </div>
              <div className="flex flex-1 flex-col p-5">
                <div className="font-mono-tabular text-[11px] text-[#5F6875]">{pillar.eyebrow}</div>
                <h3 className="mt-1.5 font-display text-lg font-bold text-[#1B2430]">
                  {pillar.title}
                </h3>
                <div className="mt-2 font-mono-tabular text-xs font-semibold text-[#1D6B5C]">
                  {pillar.metric}
                </div>
                <p className="mt-2.5 flex-1 text-[13px] leading-relaxed text-[#525B68]">
                  {pillar.summary}
                </p>
                <div className="mt-4 flex items-center justify-between border-t border-[#EEE9DF] pt-3 text-xs font-medium">
                  <button
                    type="button"
                    onClick={() => onOpenDeck(pillar.slideId, false)}
                    className="text-[#1D6B5C] hover:underline"
                  >
                    对应演示页
                  </button>
                  <button
                    type="button"
                    onClick={() => onOpenTrack(pillar.trackId)}
                    className="inline-flex items-center gap-1 text-[#1B2430] hover:text-[#1D6B5C]"
                  >
                    实验数据
                    <ArrowRight className="h-3.5 w-3.5" />
                  </button>
                </div>
              </div>
            </article>
          ))}
        </div>
      </section>

      {/* Dual-Machine Cluster Snapshot Table */}
      <section className="mt-14 grid grid-cols-1 gap-8 lg:grid-cols-12">
        <div className="lg:col-span-8">
          <div className="flex items-end justify-between gap-4">
            <div>
              <div className="font-mono-tabular text-xs tracking-[0.12em] text-[#1D6B5C] uppercase">
                Dual-Machine Training & Eval Matrix
              </div>
              <h2 className="mt-1 font-display text-xl font-bold text-[#1B2430] sm:text-2xl">
                4094 四卡训练 × 3090 评测节点快照（23:05 CST）
              </h2>
            </div>
            <button
              type="button"
              onClick={() => onOpenDoc('03-models-and-restoration/core-tracks/stele-v71-yd-ds.md')}
              className="text-xs font-medium text-[#1D6B5C] hover:underline"
            >
              查看完整训练日志报告
            </button>
          </div>

          <div className="mt-4 overflow-x-auto border border-[#DDD6C8] bg-white">
            <table className="w-full border-collapse text-left text-[13px]">
              <thead>
                <tr className="border-b border-[#DDD6C8] bg-[#FAF8F4] text-xs font-semibold text-[#4A5360]">
                  <th className="px-4 py-3">节点</th>
                  <th className="px-4 py-3">当前任务 / 模型</th>
                  <th className="px-4 py-3">进度</th>
                  <th className="px-4 py-3">最新指标</th>
                  <th className="px-4 py-3">状态</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#EEE9DF]">
                {CLUSTER_GPU_STATUS.map((row) => (
                  <tr key={row.node} className="hover:bg-[#FAF8F4]/70">
                    <td className="px-4 py-3 font-mono-tabular font-semibold text-[#1B2430] whitespace-nowrap">
                      {row.node}
                    </td>
                    <td className="px-4 py-3 text-[#1B2430]">{row.model}</td>
                    <td className="px-4 py-3 font-mono-tabular text-xs text-[#4A5360] whitespace-nowrap">
                      {row.progress}
                    </td>
                    <td className="px-4 py-3 font-mono-tabular text-xs text-[#1B2430]">
                      {row.metric}
                    </td>
                    <td className="px-4 py-3 whitespace-nowrap">
                      <span
                        className={`font-medium text-xs ${
                          row.tone === 'teal'
                            ? 'text-[#1D6B5C]'
                            : row.tone === 'amber'
                              ? 'text-[#B36B16]'
                              : 'text-[#4A5360]'
                        }`}
                      >
                        {row.status}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {/* Documentation Reorganization Summary Card */}
        <div className="flex flex-col justify-between border border-[#DDD6C8] bg-white p-6 lg:col-span-4">
          <div>
            <div className="font-mono-tabular text-xs tracking-[0.12em] text-[#B36B16] uppercase">
              Docs & Deck Audit
            </div>
            <h3 className="mt-1.5 font-display text-xl font-bold text-[#1B2430]">
              树状文档重构与三份深度研究整合
            </h3>
            <ul className="mt-4 space-y-3 text-[13px] leading-relaxed text-[#4A5360]">
              <li className="border-b border-[#EEE9DF] pb-2.5">
                <strong className="font-semibold text-[#1B2430]">严格分层树（≤ 10 文件/目录）：</strong>
                重构全库为 01-overview 至 06-artifacts + ppt/1224 七大分支，每目录严格 ≤ 10 文件并由单测强制校验。
              </li>
              <li className="border-b border-[#EEE9DF] pb-2.5">
                <strong className="font-semibold text-[#1B2430]">物理模拟深度批判：</strong>
                系统诊断盲去噪捷径、P1-A 不可辨识、P2 饱和、eta 边界与 W3Dge/Nyquist 红线，提出 6 项 Physics V4 方案。
              </li>
              <li>
                <strong className="font-semibold text-[#1B2430]">数据全景台账与 P0–P2 计划：</strong>
                整合 12+ 数据集与 6 条负面结果止损清单，明确可证伪验收门禁与 4094/3090 双机排程。
              </li>
            </ul>
          </div>

          <div className="mt-6 flex flex-wrap gap-2 border-t border-[#EEE9DF] pt-4">
            <button
              type="button"
              onClick={() => onOpenDoc('01-overview/EXPERIMENT_AND_DATA_LEDGER.md')}
              className="inline-flex flex-1 items-center justify-center gap-1.5 border border-[#1D6B5C] bg-[#E8F3F0] px-3 py-2 text-xs font-semibold text-[#1D6B5C] transition-colors hover:bg-[#1D6B5C] hover:text-white"
            >
              <BookOpen className="h-3.5 w-3.5" />
              <span>数据全景台账</span>
            </button>
            <a
              href="/api/ppt/download/stele_progress_1224.tex"
              download="stele_progress_1224.tex"
              className="inline-flex items-center justify-center gap-1.5 border border-[#DDD6C8] bg-[#FAF8F4] px-3 py-2 text-xs font-medium text-[#1B2430] hover:border-[#1B2430]"
            >
              <Download className="h-3.5 w-3.5" />
              <span>.tex 源码</span>
            </a>
          </div>
        </div>
      </section>
    </div>
  );
}
