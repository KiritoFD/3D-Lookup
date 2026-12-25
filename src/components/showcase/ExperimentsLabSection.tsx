import { useEffect, useState } from 'react';
import { ArrowRight, BookOpen, Layers, Presentation } from 'lucide-react';
import {
  DEPTH_SWEEP_LEVELS,
  EXPERIMENT_TRACKS,
  FRACTURE_FLOOR_STEPS,
  GGL_MODEL_SERIES,
  QWEN21_BENCH_SERIES,
  REAL490_SEVERITY_SERIES,
  VLM_GRANULARITY_SERIES,
  YD_V71_RUNS,
  type ExperimentTrackId,
} from '../../data/showcaseData';
import { ShowcaseImage, type LightboxAsset } from './FigureLightbox';

interface ExperimentsLabSectionProps {
  initialTrackId?: ExperimentTrackId;
  onOpenDeck: (slideNumber: number) => void;
  onOpenDoc: (docPath: string) => void;
  onOpenWorkbench3D: () => void;
  onZoomFigure: (asset: LightboxAsset) => void;
}

export function ExperimentsLabSection({
  initialTrackId = 'damage_data',
  onOpenDeck,
  onOpenDoc,
  onOpenWorkbench3D,
  onZoomFigure,
}: ExperimentsLabSectionProps) {
  const [activeTrackId, setActiveTrackId] = useState<ExperimentTrackId>(initialTrackId);
  const [fractureStepIdx, setFractureStepIdx] = useState<number>(5);
  const [depthIdx, setDepthIdx] = useState<number>(2);

  useEffect(() => {
    setActiveTrackId(initialTrackId);
  }, [initialTrackId]);

  const activeTrack =
    EXPERIMENT_TRACKS.find((t) => t.id === activeTrackId) ?? EXPERIMENT_TRACKS[0];
  const currentFracture = FRACTURE_FLOOR_STEPS[fractureStepIdx] ?? FRACTURE_FLOOR_STEPS[0];
  const currentDepth = DEPTH_SWEEP_LEVELS[depthIdx] ?? DEPTH_SWEEP_LEVELS[0];

  return (
    <div className="mx-auto max-w-[1380px] px-5 pb-20 pt-8 sm:px-8 lg:px-10">
      {/* Header */}
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-[#DDD6C8] pb-5">
        <div>
          <div className="font-mono-tabular text-xs tracking-[0.12em] text-[#1D6B5C] uppercase">
            Interactive Experiment Workbench · 6 Tracks
          </div>
          <h1 className="mt-1 font-display text-2xl font-bold text-[#1B2430] sm:text-3xl">
            六大实验数据台与可视化对比分析
          </h1>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => onOpenDeck(activeTrack.slideJump)}
            className="inline-flex items-center gap-1.5 border border-[#DDD6C8] bg-white px-3.5 py-2 text-xs font-medium text-[#1B2430] hover:border-[#1D6B5C] hover:text-[#1D6B5C]"
          >
            <Presentation className="h-3.5 w-3.5" />
            <span>对应第 {String(activeTrack.slideJump).padStart(2, '0')} 页演示</span>
          </button>
          <button
            type="button"
            onClick={() => onOpenDoc(activeTrack.docPath)}
            className="inline-flex items-center gap-1.5 bg-[#1D6B5C] px-3.5 py-2 text-xs font-semibold text-white hover:bg-[#165448]"
          >
            <BookOpen className="h-3.5 w-3.5" />
            <span>阅读原始实验报告</span>
          </button>
        </div>
      </div>

      {/* 6-Track Selector Strip */}
      <div className="mt-5 grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-6">
        {EXPERIMENT_TRACKS.map((track, i) => {
          const active = track.id === activeTrackId;
          return (
            <button
              key={track.id}
              type="button"
              onClick={() => setActiveTrackId(track.id)}
              className={`flex flex-col border p-3 text-left transition-colors ${
                active
                  ? 'border-[#1D6B5C] bg-[#E8F3F0] text-[#1B2430]'
                  : 'border-[#DDD6C8] bg-white text-[#4A5360] hover:border-[#1B2430]/40'
              }`}
            >
              <span className="font-mono-tabular text-[11px] text-[#7A828E]">
                TRACK 0{i + 1}
              </span>
              <span className="mt-1 text-xs font-bold text-[#1B2430]">{track.shortTitle}</span>
              <span className="mt-1 truncate font-mono-tabular text-[11px] text-[#1D6B5C]">
                {track.headlineMetric}
              </span>
            </button>
          );
        })}
      </div>

      {/* Active Track Banner */}
      <div className="mt-6 flex flex-wrap items-center justify-between gap-4 border border-[#DDD6C8] bg-white px-6 py-4">
        <div>
          <div className="font-mono-tabular text-[11px] text-[#1D6B5C] uppercase">
            {activeTrack.eyebrow}
          </div>
          <h2 className="mt-0.5 font-display text-xl font-bold text-[#1B2430]">
            {activeTrack.title}
          </h2>
          <p className="mt-1 text-xs text-[#5F6875]">{activeTrack.headlineDetail}</p>
        </div>
        <div className="text-right">
          <div className="text-[11px] text-[#7A828E]">核心结果</div>
          <div className="font-mono-tabular text-xl font-bold text-[#1D6B5C]">
            {activeTrack.headlineMetric}
          </div>
        </div>
      </div>

      {/* TRACK 1: 2.5D/3D Damage Data */}
      {activeTrackId === 'damage_data' && (
        <div className="mt-6 space-y-8">
          {/* Interactive 6-Step Fracture-Floor Inspector */}
          <section className="border border-[#DDD6C8] bg-white p-6">
            <div className="flex flex-wrap items-baseline justify-between gap-2 border-b border-[#EEE9DF] pb-3">
              <div>
                <h3 className="font-display text-lg font-bold text-[#1B2430]">
                  交互式 Fracture-Floor 2.5D 六步物理残损构造器
                </h3>
                <p className="mt-0.5 text-xs text-[#5F6875]">
                  依次点击 ①–⑥ 观察单字高度场如何经断层深度场 S 物理削切并消除“平滑奶牛斑”
                </p>
              </div>
              <span className="font-mono-tabular text-xs font-semibold text-[#1D6B5C]">
                当前阶段：{currentFracture.step} / 6 · {currentFracture.code}
              </span>
            </div>

            <div className="mt-4 grid grid-cols-3 gap-2 sm:grid-cols-6">
              {FRACTURE_FLOOR_STEPS.map((st, idx) => {
                const active = idx === fractureStepIdx;
                return (
                  <button
                    key={st.code}
                    type="button"
                    onClick={() => setFractureStepIdx(idx)}
                    className={`border px-3 py-2 text-left transition-colors ${
                      active
                        ? 'border-[#1D6B5C] bg-[#1D6B5C] text-white'
                        : 'border-[#DDD6C8] bg-[#FAF8F4] text-[#1B2430] hover:border-[#1D6B5C]'
                    }`}
                  >
                    <div className="font-mono-tabular text-[11px] opacity-80">STEP {st.step}</div>
                    <div className="font-mono-tabular text-sm font-bold">{st.code}</div>
                  </button>
                );
              })}
            </div>

            <div className="mt-5 grid grid-cols-1 items-center gap-6 lg:grid-cols-12">
              <div className="lg:col-span-5">
                <ShowcaseImage
                  src={currentFracture.img}
                  alt={`Step ${currentFracture.step} ${currentFracture.code} ${currentFracture.title}`}
                  caption={`Step ${currentFracture.step} · ${currentFracture.code}（${currentFracture.depthNote}）`}
                  className="h-72"
                  onZoom={onZoomFigure}
                />
              </div>
              <div className="space-y-4 lg:col-span-7">
                <div className="font-mono-tabular text-xs text-[#1D6B5C]">
                  阶段 0{currentFracture.step} · {currentFracture.code} · {currentFracture.depthNote}
                </div>
                <h4 className="font-display text-2xl font-bold text-[#1B2430]">
                  {currentFracture.title}
                </h4>
                <p className="text-sm leading-relaxed text-[#4A5360]">{currentFracture.desc}</p>
                <div className="grid grid-cols-3 gap-2 pt-2 sm:grid-cols-6">
                  {FRACTURE_FLOOR_STEPS.map((st, idx) => (
                    <button
                      key={st.code}
                      type="button"
                      onClick={() => setFractureStepIdx(idx)}
                      className={`overflow-hidden border p-1 transition-all ${
                        idx === fractureStepIdx
                          ? 'border-[#1D6B5C] ring-1 ring-[#1D6B5C]'
                          : 'border-[#DDD6C8] opacity-75 hover:opacity-100'
                      }`}
                    >
                      <img
                        src={st.img}
                        alt={st.code}
                        referrerPolicy="no-referrer"
                        className="h-14 w-full object-contain bg-[#FAF8F4]"
                      />
                      <div className="mt-1 text-center font-mono-tabular text-[10px] font-semibold text-[#1B2430]">
                        {st.code}
                      </div>
                    </button>
                  ))}
                </div>
              </div>
            </div>
          </section>

          {/* Interactive 3D Depth Sweep Slider */}
          <section className="border border-[#DDD6C8] bg-white p-6">
            <div className="flex flex-wrap items-center justify-between gap-4 border-b border-[#EEE9DF] pb-4">
              <div>
                <h3 className="font-display text-lg font-bold text-[#1B2430]">
                  3D 立体崩落削切深度扫描（d = 0.00 → 1.10）
                </h3>
                <p className="mt-0.5 text-xs text-[#5F6875]">
                  拖动滑块或点击刻度，同步查看同一碑字的 3D 高度场 H1 与对应残损拓片演变
                </p>
              </div>
              <div className="flex items-center gap-3">
                <label className="flex items-center gap-3 text-xs font-medium text-[#1B2430]">
                  <span>削切深度 d</span>
                  <input
                    type="range"
                    min={0}
                    max={3}
                    step={1}
                    value={depthIdx}
                    onChange={(e) => setDepthIdx(Number(e.target.value))}
                    className="w-36 accent-[#1D6B5C]"
                  />
                  <span className="font-mono-tabular w-12 text-right text-sm font-bold text-[#1D6B5C]">
                    {currentDepth.depth}
                  </span>
                </label>
              </div>
            </div>

            <div className="mt-5 grid grid-cols-1 gap-5 lg:grid-cols-12">
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:col-span-7">
                <ShowcaseImage
                  src={currentDepth.h1}
                  alt={`深度 d=${currentDepth.depth} 高度场 H1`}
                  caption={`H1 高度场 · d = ${currentDepth.depth}（笔画留存率 ${currentDepth.retention}）`}
                  className="h-64"
                  onZoom={onZoomFigure}
                />
                <ShowcaseImage
                  src={currentDepth.dam}
                  alt={`深度 d=${currentDepth.depth} 拓片退化`}
                  caption={`dam 残损拓片 · ${currentDepth.label}`}
                  className="h-64"
                  onZoom={onZoomFigure}
                />
              </div>
              <div className="flex flex-col justify-between gap-4 lg:col-span-5">
                <div className="border border-[#EEE9DF] bg-[#FAF8F4] p-4">
                  <div className="font-mono-tabular text-xs font-semibold text-[#1D6B5C]">
                    d = {currentDepth.depth} · 有效笔画留存 {currentDepth.retention}
                  </div>
                  <div className="mt-1 font-display text-lg font-bold text-[#1B2430]">
                    {currentDepth.label}
                  </div>
                  <p className="mt-2 text-xs leading-relaxed text-[#4A5360]">{currentDepth.note}</p>
                  <div className="mt-3 flex gap-1.5">
                    {DEPTH_SWEEP_LEVELS.map((lv) => (
                      <button
                        key={lv.depth}
                        type="button"
                        onClick={() => setDepthIdx(lv.idx)}
                        className={`flex-1 border py-1.5 font-mono-tabular text-xs font-medium ${
                          lv.idx === depthIdx
                            ? 'border-[#1D6B5C] bg-[#1D6B5C] text-white'
                            : 'border-[#DDD6C8] bg-white text-[#4A5360]'
                        }`}
                      >
                        d={lv.depth}
                      </button>
                    ))}
                  </div>
                </div>
                <ShowcaseImage
                  src="/showcase-assets/chain_profile_1d.png"
                  alt="1D 高度链条剖面与真实碑刻对照"
                  caption="1D 高度链条剖面验证（斜率与底面粗糙度同构）"
                  className="h-44"
                  onZoom={onZoomFigure}
                />
              </div>
            </div>
          </section>

          {/* Kai v3 Morphology Comparison */}
          <section className="border border-[#DDD6C8] bg-white p-6">
            <h3 className="font-display text-lg font-bold text-[#1B2430]">
              三代残损合成形态学对照：真碑 vs v2 vs Kai v3
            </h3>
            <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
              {[
                { src: '/showcase-assets/k_real_0.png', cap: '真碑 #0' },
                { src: '/showcase-assets/k_real_1.png', cap: '真碑 #1' },
                { src: '/showcase-assets/k_v2_a.png', cap: '早期 v2 #A' },
                { src: '/showcase-assets/k_v2_b.png', cap: '早期 v2 #B' },
                { src: '/showcase-assets/k_v3_a.png', cap: 'Kai v3 #A' },
                { src: '/showcase-assets/k_v3_b.png', cap: 'Kai v3 #B' },
              ].map((item) => (
                <ShowcaseImage
                  key={item.src}
                  src={item.src}
                  alt={item.cap}
                  caption={item.cap}
                  className="h-40"
                  onZoom={onZoomFigure}
                />
              ))}
            </div>
            <div className="mt-3">
              <ShowcaseImage
                src="/showcase-assets/strip_same_page.png"
                alt="同页多字残损一致性条带"
                caption="同页多字风格一致性条带验证（Kai v3）"
                className="h-36"
                onZoom={onZoomFigure}
              />
            </div>
          </section>
        </div>
      )}

      {/* TRACK 2: YD-Net x DS V7.1 */}
      {activeTrackId === 'yd_v71' && (
        <div className="mt-6 space-y-6">
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            {/* Exact MAE Bar Comparison matching yd_v71_mae.png */}
            <div className="border border-[#DDD6C8] bg-white p-6 lg:col-span-6">
              <div className="font-mono-tabular text-xs text-[#1D6B5C] uppercase">
                v3 MAE ↓ & ood MAE ↓ Progression (Lower is Better)
              </div>
              <h3 className="mt-1 font-display text-lg font-bold text-[#1B2430]">
                合成+真实协同反演：v3 MAE 0.0803 → 0.0546（−32.0%）
              </h3>
              <div className="mt-5 space-y-3.5">
                {YD_V71_RUNS.map((r) => {
                  const pctV3 = Math.min(100, (r.v3Mae / 0.09) * 100);
                  const pctOod = r.oodMae ? Math.min(100, (r.oodMae / 0.09) * 100) : 0;
                  return (
                    <div key={r.run}>
                      <div className="flex items-baseline justify-between gap-2 text-xs">
                        <span className="font-semibold text-[#1B2430]">
                          {r.run}{' '}
                          <span className="font-mono-tabular font-normal text-[#7A828E]">
                            ({r.steps})
                          </span>
                        </span>
                        <span className="font-mono-tabular font-bold text-[#1B2430] whitespace-nowrap">
                          {r.v3Mae.toFixed(4)}
                          {r.oodMae ? ` / ${r.oodMae.toFixed(4)}` : ''}{' '}
                          <span className="font-normal text-[#1D6B5C]">{r.delta}</span>
                        </span>
                      </div>
                      <div className="mt-1 space-y-1">
                        <div className="h-2.5 w-full bg-[#EFEAE0]">
                          <div
                            className={r.tone === 'amber' ? 'h-full bg-[#B36B16]' : 'h-full bg-[#1D6B5C]'}
                            style={{ width: `${pctV3}%` }}
                          />
                        </div>
                        {r.oodMae !== null && (
                          <div className="h-2 w-full bg-[#F3EFE6]">
                            <div className="h-full bg-[#6CA89B]" style={{ width: `${pctOod}%` }} />
                          </div>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
              <div className="mt-4 border border-[#F2D5D2] bg-[#FBECEA]/65 p-3 text-xs leading-relaxed text-[#7F241B]">
                <strong>对照退化警告（纯真实 P1-A）：</strong>
                46,070 步纯真实监督无几何深度真值，v3 MAE 退化至 <span className="font-mono-tabular font-semibold">0.5290</span> / ood <span className="font-mono-tabular font-semibold">0.4663</span>（phantom=0.4687），证实物理合成监督不可替代。
              </div>
            </div>

            <div className="grid grid-cols-1 gap-4 lg:col-span-6">
              <ShowcaseImage
                src="/showcase-assets/yd_v71_mae.png"
                alt="YD-Net × DS V7.1 官方 MAE 柱图"
                caption="YD-Net × DS V7.1 全阶段验证 v3 / ood MAE 官方对比图"
                className="h-56"
                onZoom={onZoomFigure}
              />
              <ShowcaseImage
                src="/showcase-assets/yd_ds_v71_architecture.png"
                alt="YD-Net × DS V7.1 网络架构"
                caption="YD-Net (15.83M) × DS V7.1 共享可微渲染器 R1s 架构"
                className="h-56"
                onZoom={onZoomFigure}
              />
            </div>
          </div>

          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            <ShowcaseImage
              src="/showcase-assets/s1_fixed22k_vs_b0.png"
              alt="STD-UNet S1 22k vs InternVL-U B0 真实碑刻对比"
              caption="真实碑刻迁移对比：STD-UNet S1 (22k) vs InternVL-U B0"
              className="h-72"
              onZoom={onZoomFigure}
            />
            <ShowcaseImage
              src="/showcase-assets/fs159_s1_22k_top16.jpg"
              alt="FS159 Top-16 S1-22k 批量修复"
              caption="FS159 Top-16 真实残损字 S1-22k 批量修复全景"
              className="h-72"
              onZoom={onZoomFigure}
            />
          </div>
        </div>
      )}

      {/* TRACK 3: Qwen2.1 & InternVL-U & STD-UNet */}
      {activeTrackId === 'qwen_internvlu' && (
        <div className="mt-6 space-y-6">
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            <div className="border border-[#DDD6C8] bg-white p-6 lg:col-span-6">
              <div className="font-mono-tabular text-xs text-[#1D6B5C] uppercase">
                Track R1 Resolution Sweep · V4 Skip-ViT · BF16 Infra
              </div>
              <h3 className="mt-1 font-display text-lg font-bold text-[#1B2430]">
                R3 256² 零训提速 2.30×（8/8 命中）· compile_noGC 提速 1.81×
              </h3>
              <div className="mt-4 overflow-x-auto border border-[#EEE9DF]">
                <table className="w-full border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-[#DDD6C8] bg-[#FAF8F4] font-semibold text-[#1B2430]">
                      <th className="px-3 py-2.5">探针方案</th>
                      <th className="px-3 py-2.5">单字耗时</th>
                      <th className="px-3 py-2.5">提速比</th>
                      <th className="px-3 py-2.5">真实重损 8 字</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#EEE9DF]">
                    {QWEN21_BENCH_SERIES.map((row, idx) => (
                      <tr key={row.name} className={idx === 3 ? 'bg-[#E8F3F0]/65' : ''}>
                        <td className="px-3 py-2.5 font-semibold text-[#1B2430]">{row.name}</td>
                        <td className="px-3 py-2.5 font-mono-tabular text-[#4A5360]">
                          {row.secPerIter.toFixed(3)} s
                        </td>
                        <td className="px-3 py-2.5 font-mono-tabular font-semibold text-[#1D6B5C]">
                          {row.speedup}
                        </td>
                        <td className="px-3 py-2.5 font-mono-tabular font-semibold text-[#1B2430]">
                          {row.metric}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div className="mt-4 border border-[#D4E6E1] bg-[#E8F3F0]/65 p-3.5 text-xs leading-relaxed text-[#1B2430]">
                <strong className="font-semibold text-[#1D6B5C]">关键 Infra 结论：</strong>
                满 batch 下纯 <strong>BF16</strong> 反超 INT8 1–6%；<strong>V4_skip_vit_zero</strong>（vis_calls=0）syn PSNR 仅降 −0.26 dB（26.07→25.81）直接解锁 1.77 GB 纯文本 TE；256² 训练 step 0→2,400 val_fm_mse 从 <strong>0.11268 → 0.06568</strong>。
              </div>
            </div>

            <div className="lg:col-span-6">
              <ShowcaseImage
                src="/showcase-assets/qwen21_256_curve.png"
                alt="Qwen2.1 256² 纯 BF16 验证曲线"
                caption="Qwen-Image-2.1-Turbo 256² 纯 BF16 验证曲线（val_fm_mse / val_x0_l1）"
                className="h-80"
                onZoom={onZoomFigure}
              />
            </div>
          </div>

          <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
            <ShowcaseImage
              src="/showcase-assets/qwen21_r1b_real_top8.jpg"
              alt="Qwen2.1 Track R1 真实拓片 Top-8"
              caption="Track R1 256² 真实重损字 Top-8（8/8 全部写对）"
              className="h-60"
              onZoom={onZoomFigure}
            />
            <ShowcaseImage
              src="/showcase-assets/qwen21_p1c_prompt_real.jpg"
              alt="Qwen2.1 P1c 精简 Prompt 对比"
              caption="P1c 精简 Prompt 真实拓片修复对照"
              className="h-60"
              onZoom={onZoomFigure}
            />
            <ShowcaseImage
              src="/showcase-assets/qwen21_v1_counterfactual.jpg"
              alt="Qwen2.1 Track V1 反事实探针"
              caption="Track V1 反事实字形探针（4/4 条件响应准确）"
              className="h-60"
              onZoom={onZoomFigure}
            />
          </div>

          <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
            <ShowcaseImage
              src="/showcase-assets/internvlu_steps_poster_13k.png"
              alt="InternVL-U 13k Poster"
              caption="InternVL-U (4.3B) B0 · PSNR 10.21 → 27.39 dB"
              className="h-64"
              onZoom={onZoomFigure}
            />
            <ShowcaseImage
              src="/showcase-assets/fs159_internvlu_13k_top16.jpg"
              alt="FS159 InternVL-U 13k Top-16"
              caption="FS159 · InternVL-U B0 (13k, 真实 15/16, 519.9 s/页)"
              className="h-64"
              onZoom={onZoomFigure}
            />
            <ShowcaseImage
              src="/showcase-assets/fs159_v2_pure_16k_top16.jpg"
              alt="FS159 STD-UNet v2_pure 16k Top-16"
              caption="FS159 · STD-UNet v2_pure (16k, STD 利用 +17×)"
              className="h-64"
              onZoom={onZoomFigure}
            />
          </div>
        </div>
      )}

      {/* TRACK 4: real490 & HSR50 (Exact match with test490_severity.png!) */}
      {activeTrackId === 'real490_hsr' && (
        <div className="mt-6 space-y-6">
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            <div className="border border-[#DDD6C8] bg-white p-6 lg:col-span-6">
              <div className="font-mono-tabular text-xs text-[#1D6B5C] uppercase">
                real490 Stratified Metrics (n = 48,695 GT · 490 Pages)
              </div>
              <h3 className="mt-1 font-display text-lg font-bold text-[#1B2430]">
                定位召回 vs 匹配认字 vs 联合命中（揭示轻损漏检瓶颈）
              </h3>

              {/* Custom SVG 3-Series Grouped Bar Chart matching test490_severity.png 1:1 */}
              <div className="mt-5">
                <svg viewBox="0 0 470 225" className="w-full" role="img" aria-label="real490 分档三指标柱状图">
                  {[0, 25, 50, 75, 100].map((v) => {
                    const y = 185 - v * 1.55;
                    return (
                      <g key={v}>
                        <line x1="42" y1={y} x2="455" y2={y} stroke="#EAE4D8" strokeWidth="1" />
                        <text x="34" y={y + 4} textAnchor="end" fontSize="10" fill="#7A828E" fontFamily="JetBrains Mono, monospace">
                          {v}%
                        </text>
                      </g>
                    );
                  })}
                  {REAL490_SEVERITY_SERIES.map((d, i) => {
                    const gx = 60 + i * 100;
                    const hR = d.recall * 1.55;
                    const hA = d.matchAcc * 1.55;
                    const hJ = d.joint * 1.55;
                    return (
                      <g key={d.bucket}>
                        <rect x={gx} y={185 - hR} width="22" height={hR} fill="#1D6B5C" />
                        <rect x={gx + 25} y={185 - hA} width="22" height={hA} fill="#B36B16" />
                        <rect x={gx + 50} y={185 - hJ} width="22" height={hJ} fill="#1B2430" />
                        <text x={gx + 11} y={180 - hR} textAnchor="middle" fontSize="8.8" fill="#1D6B5C" fontFamily="JetBrains Mono, monospace">
                          {d.recall.toFixed(1)}
                        </text>
                        <text x={gx + 36} y={180 - hA} textAnchor="middle" fontSize="8.8" fill="#B36B16" fontFamily="JetBrains Mono, monospace">
                          {d.matchAcc.toFixed(1)}
                        </text>
                        <text x={gx + 61} y={180 - hJ} textAnchor="middle" fontSize="8.8" fill="#1B2430" fontFamily="JetBrains Mono, monospace">
                          {d.joint.toFixed(1)}
                        </text>
                        <text x={gx + 36} y="203" textAnchor="middle" fontSize="11" fontWeight="600" fill="#1B2430">
                          {d.bucket}
                        </text>
                        <text x={gx + 36} y="217" textAnchor="middle" fontSize="9.2" fill="#7A828E" fontFamily="JetBrains Mono, monospace">
                          n={d.count.toLocaleString()}
                        </text>
                      </g>
                    );
                  })}
                </svg>
                <div className="mt-2 flex flex-wrap items-center justify-center gap-4 text-xs text-[#4A5360]">
                  <span className="inline-flex items-center gap-1.5">
                    <span className="inline-block h-2.5 w-2.5 bg-[#1D6B5C]" /> 定位召回 R (63.1%)
                  </span>
                  <span className="inline-flex items-center gap-1.5">
                    <span className="inline-block h-2.5 w-2.5 bg-[#B36B16]" /> 匹配认字 Acc (59.7%)
                  </span>
                  <span className="inline-flex items-center gap-1.5">
                    <span className="inline-block h-2.5 w-2.5 bg-[#1B2430]" /> 联合命中 (37.7%)
                  </span>
                </div>
              </div>
            </div>

            <div className="lg:col-span-6">
              <ShowcaseImage
                src="/showcase-assets/test490_severity.png"
                alt="test490 严重度分层官方结果图"
                caption="real490 (48,695 GT) 轻/中/重/合计官方三指标柱图"
                className="h-80"
                onZoom={onZoomFigure}
              />
            </div>
          </div>

          <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
            <ShowcaseImage
              src="/showcase-assets/FS159_autohdr_audit.jpg"
              alt="FS159 FP-HDR AutoHDR 审计"
              caption="AutoHDR 覆盖 7,944/8,033 轻损（筛框环节骤降至 760）"
              className="h-64"
              onZoom={onZoomFigure}
            />
            <ShowcaseImage
              src="/showcase-assets/FS159_fusion_audit.jpg"
              alt="FS159 多通道融合审计"
              caption="FS159 晶格融合 A6 审计（补回重白斑漏检至 R=1.00）"
              className="h-64"
              onZoom={onZoomFigure}
            />
            <ShowcaseImage
              src="/showcase-assets/hsr_fs159_errors.jpg"
              alt="HSR50 FS159 错例分型"
              caption="HSR50 实测：前 3 页 HSR F1 86.32% / 联合 80.30%"
              className="h-64"
              onZoom={onZoomFigure}
            />
          </div>
        </div>
      )}

      {/* TRACK 5: GGL TinyRegionUNet & 3D Turntable */}
      {activeTrackId === 'ggl_agent3d' && (
        <div className="mt-6 space-y-6">
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            <div className="border border-[#DDD6C8] bg-white p-6 lg:col-span-6">
              <div className="font-mono-tabular text-xs text-[#1D6B5C] uppercase">
                TinyRegionUNet (0.71M, &lt;15 ms/page · n=85,683 Unseen)
              </div>
              <h3 className="mt-1 font-display text-lg font-bold text-[#1B2430]">
                三模型集成 AUC = 0.9356 / PR = 0.8784 · 0/112 空掩码
              </h3>
              <div className="mt-5 space-y-3">
                {GGL_MODEL_SERIES.map((item, idx) => (
                  <div key={item.ver}>
                    <div className="flex justify-between text-xs">
                      <span className={idx === GGL_MODEL_SERIES.length - 1 ? 'font-bold text-[#1D6B5C]' : 'text-[#1B2430]'}>
                        {item.ver}
                      </span>
                      <span className="font-mono-tabular font-semibold text-[#1B2430]">
                        AUC {item.auc.toFixed(4)} · PR {item.pr.toFixed(4)}
                      </span>
                    </div>
                    <div className="mt-1 h-2.5 w-full bg-[#EFEAE0]">
                      <div
                        className={idx === GGL_MODEL_SERIES.length - 1 ? 'h-full bg-[#1D6B5C]' : 'h-full bg-[#77A39A]'}
                        style={{ width: `${item.auc * 100}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>
              <div className="mt-6 flex items-center justify-between gap-3 border-t border-[#EEE9DF] pt-4">
                <span className="text-xs text-[#5F6875]">
                  R3 v2 3D 转台实现 <strong>96.7%</strong> FP 拒识率（29/30 TN）；T6 疑难子集较 T5 +21.3 pp F1。
                </span>
                <button
                  type="button"
                  onClick={onOpenWorkbench3D}
                  className="inline-flex shrink-0 items-center gap-1.5 bg-[#1B2430] px-3.5 py-2 text-xs font-semibold text-white hover:bg-[#1D6B5C]"
                >
                  <Layers className="h-3.5 w-3.5" />
                  <span>打开 3D 碑刻台</span>
                  <ArrowRight className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>

            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:col-span-6">
              <ShowcaseImage
                src="/showcase-assets/ggl_f1_progression.png"
                alt="GGL F1 演进官方图"
                caption="GGL 各阶段定位与 Agent 复核 F1 进展"
                className="h-56"
                onZoom={onZoomFigure}
              />
              <ShowcaseImage
                src="/showcase-assets/tool_raking_4dir_smooth.png"
                alt="T6 四向平滑低角度侧光重采样"
                caption="T6 四向平滑侧光（疑难子集 +21.3 pp F1）"
                className="h-56"
                onZoom={onZoomFigure}
              />
            </div>
          </div>

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <ShowcaseImage
              src="/showcase-assets/v2_tp_large_FS_21_270_2.png"
              alt="大块剥落真阳 FS_21_270_2"
              caption="R3 v2 真阳（大面积剥落）FS_21_270_2"
              className="h-52"
              onZoom={onZoomFigure}
            />
            <ShowcaseImage
              src="/showcase-assets/v2_tp_med_FS_21_51_1.png"
              alt="中等缺损真阳 FS_21_51_1"
              caption="R3 v2 真阳（中等缺损）FS_21_51_1"
              className="h-52"
              onZoom={onZoomFigure}
            />
            <ShowcaseImage
              src="/showcase-assets/v2_fp_FS_2_176_1.png"
              alt="完好字误报被拒 FS_2_176_1"
              caption="R3 v2 假阳拒识（96.7% 拒识）FS_2_176_1"
              className="h-52"
              onZoom={onZoomFigure}
            />
            <ShowcaseImage
              src="/showcase-assets/FS_2_284_1_region.jpg"
              alt="FS_2_284_1 TinyRegionUNet 整页分割"
              caption="FS_2_284_1 TinyRegionUNet 整页定位"
              className="h-52"
              onZoom={onZoomFigure}
            />
          </div>
        </div>
      )}

      {/* TRACK 6: VLM, Edge v9.4.2 & BAGEL */}
      {activeTrackId === 'vlm_edge_bagel' && (
        <div className="mt-6 space-y-6">
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            {/* VLM G1-G3 + FULL Bar Chart */}
            <div className="border border-[#DDD6C8] bg-white p-6 lg:col-span-6">
              <div className="font-mono-tabular text-xs text-[#1D6B5C] uppercase">
                Frontend VLM Granularity &amp; Agent Loop (FS159 / FS138)
              </div>
              <h3 className="mt-1 font-display text-lg font-bold text-[#1B2430]">
                G3 整列 plain（91.7% / 94.3%）显著领先逐格；FULL 达 99.1% / 100%
              </h3>
              <div className="mt-5 space-y-3">
                {VLM_GRANULARITY_SERIES.map((g, idx) => (
                  <div key={g.level}>
                    <div className="flex justify-between text-xs">
                      <span className={idx >= 3 ? 'font-bold text-[#1D6B5C]' : 'text-[#1B2430]'}>
                        {g.level}
                      </span>
                      <span className="font-mono-tabular font-semibold text-[#1B2430]">
                        {g.fs159.toFixed(2)}% / {g.fs138.toFixed(2)}%
                      </span>
                    </div>
                    <div className="mt-1 space-y-1">
                      <div className="h-2.5 w-full bg-[#EFEAE0]">
                        <div
                          className={idx === 4 ? 'h-full bg-[#1D6B5C]' : idx === 0 ? 'h-full bg-[#B23A2E]/75' : 'h-full bg-[#5F9A8E]'}
                          style={{ width: `${g.fs159}%` }}
                        />
                      </div>
                      <div className="h-1.5 w-full bg-[#F3EFE6]">
                        <div className="h-full bg-[#B36B16]/75" style={{ width: `${g.fs138}%` }} />
                      </div>
                    </div>
                  </div>
                ))}
              </div>
              <p className="mt-4 border-t border-[#EEE9DF] pt-3 text-xs text-[#5F6875]">
                墨迹紧框中心误差 2.24 / 2.55 px（R=0.996）；弹性网格在无搜索下使空白拒识由 3/11 升至 11/11。
              </p>
            </div>

            {/* BAGEL E2 Audit */}
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:col-span-6">
              <ShowcaseImage
                src="/showcase-assets/bagel_e2_text_vs_gen.jpg"
                alt="BAGEL E2 文本规划 vs 直接图像生成"
                caption="BAGEL E2：纯文本状态 0.708 稳态 vs 生图回灌跌回 0.625"
                className="h-72"
                onZoom={onZoomFigure}
              />
              <ShowcaseImage
                src="/showcase-assets/bagel_fs159_c15_r17_final.jpg"
                alt="BAGEL FS159 c15_r17 终态"
                caption="FS159 c15_r17 原生工具链修复终态"
                className="h-72"
                onZoom={onZoomFigure}
              />
            </div>
          </div>

          {/* Edge Agent v9.4.2 Gallery */}
          <section className="border border-[#DDD6C8] bg-white p-6">
            <div className="flex flex-wrap items-baseline justify-between gap-2 border-b border-[#EEE9DF] pb-3">
              <div>
                <h3 className="font-display text-lg font-bold text-[#1B2430]">
                  Edge Agent v9.4.2：白斑免疫弹性网格、M4_stele 掩码与跨列桥接
                </h3>
                <p className="mt-0.5 text-xs text-[#5F6875]">
                  未提交高白斑泄漏 18/7 → 0/0 · FS159 正文对齐 447/459（FS138 458/459）· steles_test_60 全量 60 碑 0 重叠 · 28/28 单测全过
                </p>
              </div>
              <button
                type="button"
                onClick={() => onOpenDoc('04-vlm-and-agents/edge-and-rollouts/edge-agent-v94-chalk.md')}
                className="text-xs font-medium text-[#1D6B5C] hover:underline"
              >
                阅读 Edge v9.4.2 详细报告
              </button>
            </div>
            <div className="mt-4 grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-5">
              <ShowcaseImage
                src="/showcase-assets/v94d_FS159_left.jpg"
                alt="FS159 左缘 v9.4.2"
                caption="FS159 左缘白斑免疫网格"
                className="h-52"
                onZoom={onZoomFigure}
              />
              <ShowcaseImage
                src="/showcase-assets/v94d_FS159_right.jpg"
                alt="FS159 右缘 v9.4.2"
                caption="FS159 右缘跨列尾段桥接"
                className="h-52"
                onZoom={onZoomFigure}
              />
              <ShowcaseImage
                src="/showcase-assets/v94d_FS159_c14_c17_bot.jpg"
                alt="FS159 底部 c14-c17"
                caption="FS159 底部累积漂移锚定"
                className="h-52"
                onZoom={onZoomFigure}
              />
              <ShowcaseImage
                src="/showcase-assets/v94d_FS138_right.jpg"
                alt="FS138 右缘泛化"
                caption="FS138 右缘对齐 458/459"
                className="h-52"
                onZoom={onZoomFigure}
              />
              <ShowcaseImage
                src="/showcase-assets/FS159_mask_m4_stele.jpg"
                alt="FS159 M4_stele 掩膜"
                caption="M4_stele 掩膜（泄漏 0/0）"
                className="h-52"
                onZoom={onZoomFigure}
              />
            </div>
          </section>
        </div>
      )}
    </div>
  );
}
