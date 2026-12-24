import { useEffect, useMemo, useState } from 'react';
import {
  BookOpen,
  ChevronLeft,
  ChevronRight,
  Download,
  FileCode2,
  Maximize2,
  Minimize2,
  SlidersHorizontal,
  StickyNote,
} from 'lucide-react';
import {
  PRESENTATION_SLIDES,
  type ExperimentTrackId,
  type PresentationSlide,
} from '../../data/showcaseData';
import {
  clampSlideIndex,
  filterSlidesByChapter,
  stepSlideIndex,
  type SlideChapterId,
} from '../../utils/showcaseLogic';
import { ShowcaseImage, type LightboxAsset } from './FigureLightbox';

interface SlideDeckSectionProps {
  initialSlideNumber?: number;
  initialFullscreen?: boolean;
  onOpenTrack: (trackId: ExperimentTrackId) => void;
  onOpenDoc: (docPath: string) => void;
  onZoomFigure: (asset: LightboxAsset) => void;
}

const CHAPTER_FILTERS: Array<{ id: SlideChapterId; label: string }> = [
  { id: 'all', label: '全部 16 页' },
  { id: 'overview', label: '总览与路线' },
  { id: 'data', label: '残损构数' },
  { id: 'generation', label: '单字修复' },
  { id: 'eval', label: '真实评测' },
  { id: 'agent', label: '3D 与 Agent' },
];

export function SlideDeckSection({
  initialSlideNumber = 1,
  initialFullscreen = false,
  onOpenTrack,
  onOpenDoc,
  onZoomFigure,
}: SlideDeckSectionProps) {
  const [chapter, setChapter] = useState<SlideChapterId>('all');
  const [slideIdx, setSlideIdx] = useState<number>(() =>
    clampSlideIndex(initialSlideNumber - 1, PRESENTATION_SLIDES.length),
  );
  const [showNotes, setShowNotes] = useState<boolean>(true);
  const [isFullscreen, setIsFullscreen] = useState<boolean>(initialFullscreen);

  useEffect(() => {
    setChapter('all');
    setSlideIdx(clampSlideIndex(initialSlideNumber - 1, PRESENTATION_SLIDES.length));
  }, [initialSlideNumber]);

  useEffect(() => {
    if (initialFullscreen) setIsFullscreen(true);
  }, [initialFullscreen]);

  const visibleSlides = useMemo(
    () => filterSlidesByChapter(PRESENTATION_SLIDES, chapter),
    [chapter],
  );

  const safeIdx = clampSlideIndex(slideIdx, visibleSlides.length);
  const currentSlide = visibleSlides[safeIdx] ?? PRESENTATION_SLIDES[0];

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return;
      if (e.key === 'ArrowRight' || e.key === 'PageDown') {
        e.preventDefault();
        setSlideIdx((prev) => stepSlideIndex(prev, 1, visibleSlides.length));
      } else if (e.key === 'ArrowLeft' || e.key === 'PageUp') {
        e.preventDefault();
        setSlideIdx((prev) => stepSlideIndex(prev, -1, visibleSlides.length));
      } else if (e.key === 'Escape' && isFullscreen) {
        setIsFullscreen(false);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [visibleSlides.length, isFullscreen]);

  const handleSelectChapter = (nextChapter: SlideChapterId) => {
    setChapter(nextChapter);
    setSlideIdx(0);
  };

  const renderSlideCanvas = (slide: PresentationSlide, compact = false) => {
    const toneClass = (tone?: 'teal' | 'amber' | 'crimson' | 'ink') => {
      if (tone === 'amber') return 'text-[#B36B16]';
      if (tone === 'crimson') return 'text-[#B23A2E]';
      if (tone === 'ink') return 'text-[#1B2430]';
      return 'text-[#1D6B5C]';
    };

    return (
      <div
        className={`flex flex-col border border-[#DDD6C8] bg-[#FBF9F4] shadow-[0_14px_40px_rgba(27,36,48,0.08)] ${
          compact ? 'min-h-[540px]' : 'min-h-[600px]'
        }`}
      >
        {/* Archival Slide Header */}
        <div className="flex items-start justify-between gap-4 border-b border-[#DDD6C8] bg-white px-6 py-4 sm:px-8">
          <div className="min-w-0">
            <div className="flex items-center gap-2 font-mono-tabular text-[11px] font-medium tracking-[0.12em] text-[#1D6B5C] uppercase">
              <span>SLIDE {String(slide.id).padStart(2, '0')} / 16</span>
              <span className="text-[#C7BEB0]">/</span>
              <span>{slide.chapterLabel}</span>
            </div>
            <h2 className="mt-1 font-display text-xl font-bold leading-snug text-[#1B2430] sm:text-[24px]">
              {slide.title}
            </h2>
            <p className="mt-1 text-xs leading-relaxed text-[#5F6875] sm:text-[13px]">
              {slide.subtitle}
            </p>
          </div>
          <div className="hidden shrink-0 text-right font-mono-tabular text-[11px] text-[#7A828E] sm:block">
            <div>docs/ppt/1224</div>
            <div>2026-12-24</div>
          </div>
        </div>

        {/* Dynamic Slide Body */}
        <div className="flex-1 p-5 sm:p-7">
          {slide.layout === 'cover' && (
            <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
              <div className="flex flex-col justify-between gap-5 lg:col-span-5">
                <div className="grid grid-cols-2 gap-3">
                  {slide.metrics?.map((m) => (
                    <div key={m.label} className="border border-[#DDD6C8] bg-white p-4">
                      <div className={`font-mono-tabular text-2xl font-bold ${toneClass(m.tone)}`}>
                        {m.value}
                      </div>
                      <div className="mt-1 text-xs font-semibold text-[#1B2430]">{m.label}</div>
                      <div className="mt-1 text-[11px] text-[#5F6875]">{m.detail}</div>
                    </div>
                  ))}
                </div>
                <div className="border border-[#DDD6C8] bg-[#E8F3F0]/65 p-4 text-xs leading-relaxed text-[#1B2430]">
                  本汇报对应 <span className="font-mono-tabular font-semibold">stele_damage_data_construction.pptx</span>（16 页精修版）与{' '}
                  <span className="font-mono-tabular font-semibold">stele_progress_1224.tex</span>，所有图像均可在下方点击放大审阅。
                </div>
              </div>
              <div className="grid grid-cols-2 gap-3 lg:col-span-7">
                {slide.images?.map((img) => (
                  <ShowcaseImage
                    key={img.src}
                    src={img.src}
                    alt={img.caption}
                    caption={img.caption}
                    className="h-44 sm:h-48"
                    onZoom={onZoomFigure}
                  />
                ))}
              </div>
            </div>
          )}

          {slide.layout === 'kpi-pillars' && (
            <div className="space-y-5">
              <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
                {slide.metrics?.map((m) => (
                  <div key={m.label} className="border border-[#DDD6C8] bg-white p-4">
                    <div className="text-[11px] text-[#5F6875]">{m.label}</div>
                    <div className={`mt-1.5 font-mono-tabular text-2xl font-bold ${toneClass(m.tone)}`}>
                      {m.value}
                    </div>
                    <div className="mt-1 text-[11px] leading-snug text-[#4E5764]">{m.detail}</div>
                  </div>
                ))}
              </div>
              {slide.table && (
                <div className="overflow-x-auto border border-[#DDD6C8] bg-white">
                  <table className="w-full border-collapse text-left text-xs sm:text-[13px]">
                    <thead>
                      <tr className="border-b border-[#DDD6C8] bg-[#F3EFE6] font-semibold text-[#1B2430]">
                        {slide.table.headers.map((h) => (
                          <th key={h} className="px-3.5 py-2.5">
                            {h}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#ECE7DC]">
                      {slide.table.rows.map((row, rIdx) => (
                        <tr
                          key={rIdx}
                          className={slide.table?.highlightRow === rIdx ? 'bg-[#E8F3F0]/60' : ''}
                        >
                          {row.map((cell, cIdx) => (
                            <td
                              key={cIdx}
                              className={`px-3.5 py-2.5 ${
                                cIdx === 0
                                  ? 'font-semibold text-[#1B2430]'
                                  : cIdx === 2
                                    ? 'font-mono-tabular font-medium text-[#1D6B5C]'
                                    : 'text-[#4A5360]'
                              }`}
                            >
                              {cell}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          )}

          {slide.layout === 'six-step' && (
            <div className="space-y-5">
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
                {slide.images?.map((img) => (
                  <ShowcaseImage
                    key={img.src}
                    src={img.src}
                    alt={img.caption}
                    caption={img.caption}
                    className="h-44 sm:h-48"
                    onZoom={onZoomFigure}
                  />
                ))}
              </div>
              {slide.bullets && (
                <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                  {slide.bullets.map((b, idx) => (
                    <div key={idx} className="border border-[#DDD6C8] bg-white p-3.5 text-xs leading-relaxed">
                      {b.heading && (
                        <div className={`font-semibold ${toneClass(b.tone)}`}>{b.heading}</div>
                      )}
                      <p className="mt-1 text-[#4A5360]">{b.text}</p>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}

          {slide.layout === 'depth-sweep' && (
            <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
              <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4 lg:col-span-8">
                {slide.images?.slice(0, 8).map((img) => (
                  <ShowcaseImage
                    key={img.src}
                    src={img.src}
                    alt={img.caption}
                    caption={img.caption}
                    className="h-40"
                    onZoom={onZoomFigure}
                  />
                ))}
              </div>
              <div className="flex flex-col lg:col-span-4">
                {slide.images?.[8] && (
                  <ShowcaseImage
                    src={slide.images[8].src}
                    alt={slide.images[8].caption}
                    caption={slide.images[8].caption}
                    className="h-full min-h-[260px]"
                    onZoom={onZoomFigure}
                  />
                )}
              </div>
            </div>
          )}

          {slide.layout === 'table-visual' && (
            <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
              <div className="space-y-4 lg:col-span-6">
                {slide.table && (
                  <div className="overflow-x-auto border border-[#DDD6C8] bg-white">
                    <table className="w-full border-collapse text-left text-xs">
                      <thead>
                        <tr className="border-b border-[#DDD6C8] bg-[#F3EFE6] font-semibold text-[#1B2430]">
                          {slide.table.headers.map((h) => (
                            <th key={h} className="px-3 py-2.5">
                              {h}
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#ECE7DC]">
                        {slide.table.rows.map((row, rIdx) => (
                          <tr
                            key={rIdx}
                            className={slide.table?.highlightRow === rIdx ? 'bg-[#E8F3F0]/65' : ''}
                          >
                            {row.map((cell, cIdx) => (
                              <td
                                key={cIdx}
                                className={`px-3 py-2.5 ${
                                  cIdx === 0
                                    ? 'font-mono-tabular font-semibold text-[#1B2430] whitespace-nowrap'
                                    : 'text-[#4A5360]'
                                }`}
                              >
                                {cell}
                              </td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
                {slide.images && slide.images.length > 2 && (
                  <div className="grid grid-cols-2 gap-3">
                    {slide.images.slice(2).map((img) => (
                      <ShowcaseImage
                        key={img.src}
                        src={img.src}
                        alt={img.caption}
                        caption={img.caption}
                        className="h-44"
                        onZoom={onZoomFigure}
                      />
                    ))}
                  </div>
                )}
              </div>
              <div className="grid grid-cols-1 gap-3 lg:col-span-6">
                {slide.images?.slice(0, 2).map((img) => (
                  <ShowcaseImage
                    key={img.src}
                    src={img.src}
                    alt={img.caption}
                    caption={img.caption}
                    className="h-56"
                    onZoom={onZoomFigure}
                  />
                ))}
              </div>
            </div>
          )}

          {slide.layout === 'split-visual' && (
            <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
              <div className="space-y-3 lg:col-span-7">
                {slide.images && slide.images.length > 0 && (
                  <ShowcaseImage
                    src={slide.images[0].src}
                    alt={slide.images[0].caption}
                    caption={slide.images[0].caption}
                    className="h-64 sm:h-72"
                    onZoom={onZoomFigure}
                  />
                )}
                {slide.images && slide.images.length > 1 && (
                  <div
                    className={`grid gap-3 ${
                      slide.images.length === 2
                        ? 'grid-cols-1'
                        : slide.images.length === 3
                          ? 'grid-cols-2'
                          : 'grid-cols-2 sm:grid-cols-3'
                    }`}
                  >
                    {slide.images.slice(1).map((img) => (
                      <ShowcaseImage
                        key={img.src}
                        src={img.src}
                        alt={img.caption}
                        caption={img.caption}
                        className="h-40"
                        onZoom={onZoomFigure}
                      />
                    ))}
                  </div>
                )}
              </div>

              <div className="flex flex-col gap-3.5 lg:col-span-5">
                {slide.table && (
                  <div className="overflow-x-auto border border-[#DDD6C8] bg-white">
                    <table className="w-full border-collapse text-left text-xs">
                      <thead>
                        <tr className="border-b border-[#DDD6C8] bg-[#F3EFE6] font-semibold text-[#1B2430]">
                          {slide.table.headers.map((h) => (
                            <th key={h} className="px-3 py-2">
                              {h}
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#ECE7DC]">
                        {slide.table.rows.map((row, rIdx) => (
                          <tr
                            key={rIdx}
                            className={slide.table?.highlightRow === rIdx ? 'bg-[#E8F3F0]/65' : ''}
                          >
                            {row.map((cell, cIdx) => (
                              <td
                                key={cIdx}
                                className={`px-3 py-2 ${
                                  cIdx === 0 ? 'font-semibold text-[#1B2430]' : 'text-[#4A5360]'
                                }`}
                              >
                                {cell}
                              </td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
                {slide.bullets?.map((b, idx) => (
                  <div key={idx} className="border border-[#DDD6C8] bg-white p-4">
                    {b.heading && (
                      <div className={`text-xs font-semibold ${toneClass(b.tone)}`}>{b.heading}</div>
                    )}
                    <p className="mt-1 text-xs leading-relaxed text-[#4A5360]">{b.text}</p>
                  </div>
                ))}
              </div>
            </div>
          )}

          {slide.layout === 'multi-card' && (
            <div className="space-y-4">
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-4">
                {slide.images?.slice(0, slide.images.length > 6 ? 6 : slide.images.length).map((img) => (
                  <ShowcaseImage
                    key={img.src}
                    src={img.src}
                    alt={img.caption}
                    caption={img.caption}
                    className="h-44"
                    onZoom={onZoomFigure}
                  />
                ))}
              </div>
              {slide.images && slide.images.length > 6 && (
                <ShowcaseImage
                  src={slide.images[6].src}
                  alt={slide.images[6].caption}
                  caption={slide.images[6].caption}
                  className="h-36"
                  onZoom={onZoomFigure}
                />
              )}
              {slide.bullets && (
                <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                  {slide.bullets.map((b, idx) => (
                    <div key={idx} className="border border-[#DDD6C8] bg-white p-3.5 text-xs">
                      {b.heading && (
                        <div className={`font-semibold ${toneClass(b.tone)}`}>{b.heading}</div>
                      )}
                      <p className="mt-1 leading-relaxed text-[#4A5360]">{b.text}</p>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}

          {slide.layout === 'two-col-tables' && (
            <div className="space-y-5">
              <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
                {slide.table && (
                  <div className="overflow-x-auto border border-[#DDD6C8] bg-white">
                    <table className="w-full border-collapse text-left text-xs sm:text-[13px]">
                      <thead>
                        <tr className="border-b border-[#DDD6C8] bg-[#F3EFE6] font-semibold text-[#1B2430]">
                          {slide.table.headers.map((h) => (
                            <th key={h} className="px-3.5 py-2.5">
                              {h}
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#ECE7DC]">
                        {slide.table.rows.map((row, rIdx) => (
                          <tr
                            key={rIdx}
                            className={slide.table?.highlightRow === rIdx ? 'bg-[#E8F3F0]/65' : ''}
                          >
                            {row.map((cell, cIdx) => (
                              <td
                                key={cIdx}
                                className={`px-3.5 py-2.5 ${
                                  cIdx === 0 ? 'font-semibold text-[#1B2430]' : 'text-[#4A5360]'
                                }`}
                              >
                                {cell}
                              </td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
                {slide.secondaryTable && (
                  <div className="overflow-x-auto border border-[#DDD6C8] bg-white">
                    <table className="w-full border-collapse text-left text-xs sm:text-[13px]">
                      <thead>
                        <tr className="border-b border-[#DDD6C8] bg-[#F3EFE6] font-semibold text-[#1B2430]">
                          {slide.secondaryTable.headers.map((h) => (
                            <th key={h} className="px-3.5 py-2.5">
                              {h}
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#ECE7DC]">
                        {slide.secondaryTable.rows.map((row, rIdx) => (
                          <tr
                            key={rIdx}
                            className={slide.secondaryTable?.highlightRow === rIdx ? 'bg-[#E8F3F0]/65' : ''}
                          >
                            {row.map((cell, cIdx) => (
                              <td
                                key={cIdx}
                                className={`px-3.5 py-2.5 ${
                                  cIdx === 0 ? 'font-semibold text-[#1B2430]' : 'text-[#4A5360]'
                                }`}
                              >
                                {cell}
                              </td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
              {slide.images && slide.images.length > 0 && (
                <ShowcaseImage
                  src={slide.images[0].src}
                  alt={slide.images[0].caption}
                  caption={slide.images[0].caption}
                  className="h-52"
                  onZoom={onZoomFigure}
                />
              )}
            </div>
          )}
        </div>

        {/* Bottom Dark Archival Takeaway Strip (mirrors PPTX footer bar) */}
        <div className="flex flex-wrap items-center justify-between gap-3 bg-[#1B2430] px-6 py-3.5 text-xs text-[#F4EFE6] sm:px-8">
          <div className="flex items-start gap-2.5">
            <span className="mt-0.5 shrink-0 font-mono-tabular text-[11px] font-semibold tracking-wider text-[#79C7B7] uppercase">
              Takeaway
            </span>
            <span className="leading-relaxed text-[#E9E4DA]">{slide.takeaway}</span>
          </div>
          <div className="flex items-center gap-3 shrink-0">
            {slide.relatedTrackId && (
              <button
                type="button"
                onClick={() => {
                  setIsFullscreen(false);
                  onOpenTrack(slide.relatedTrackId!);
                }}
                className="inline-flex items-center gap-1 text-[11px] font-medium text-[#8ED4C5] hover:underline"
              >
                <SlidersHorizontal className="h-3 w-3" />
                <span>交互实验台</span>
              </button>
            )}
            {slide.relatedDocPath && (
              <button
                type="button"
                onClick={() => {
                  setIsFullscreen(false);
                  onOpenDoc(slide.relatedDocPath!);
                }}
                className="inline-flex items-center gap-1 text-[11px] font-medium text-[#E8C48B] hover:underline"
              >
                <BookOpen className="h-3 w-3" />
                <span>原始文档</span>
              </button>
            )}
          </div>
        </div>
      </div>
    );
  };

  if (isFullscreen) {
    return (
      <div className="fixed inset-0 z-40 flex flex-col overflow-y-auto bg-[#EFEAE0] p-4 sm:p-6">
        <div className="mx-auto flex w-full max-w-[1380px] items-center justify-between gap-3 pb-3">
          <div className="font-mono-tabular text-xs font-semibold text-[#1B2430]">
            演示模式 · Slide {String(currentSlide.id).padStart(2, '0')} / 16 · 支持方向键 ← → 翻页
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setSlideIdx((p) => stepSlideIndex(p, -1, visibleSlides.length))}
              disabled={safeIdx === 0}
              className="inline-flex items-center gap-1 border border-[#DDD6C8] bg-white px-3 py-1.5 text-xs font-medium text-[#1B2430] disabled:opacity-40"
            >
              <ChevronLeft className="h-3.5 w-3.5" />
              上一页
            </button>
            <button
              type="button"
              onClick={() => setSlideIdx((p) => stepSlideIndex(p, 1, visibleSlides.length))}
              disabled={safeIdx >= visibleSlides.length - 1}
              className="inline-flex items-center gap-1 border border-[#DDD6C8] bg-white px-3 py-1.5 text-xs font-medium text-[#1B2430] disabled:opacity-40"
            >
              下一页
              <ChevronRight className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={() => setIsFullscreen(false)}
              className="inline-flex items-center gap-1 bg-[#1B2430] px-3 py-1.5 text-xs font-medium text-white"
            >
              <Minimize2 className="h-3.5 w-3.5" />
              退出全屏
            </button>
          </div>
        </div>
        <div className="mx-auto w-full max-w-[1380px] flex-1">
          {renderSlideCanvas(currentSlide, false)}
        </div>
      </div>
    );
  }

  return (
    <div className="mx-auto max-w-[1380px] px-5 pb-20 pt-8 sm:px-8 lg:px-10">
      {/* Deck Toolbar */}
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-[#DDD6C8] pb-5">
        <div>
          <div className="font-mono-tabular text-xs tracking-[0.12em] text-[#1D6B5C] uppercase">
            docs/ppt/1224 · 16-Slide Refined Presentation
          </div>
          <h1 className="mt-1 font-display text-2xl font-bold text-[#1B2430] sm:text-3xl">
            1224 精修与扩充汇报演示（16 页完整版）
          </h1>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <a
            href="/api/ppt/download/stele_damage_data_construction.pptx"
            download="stele_damage_data_construction.pptx"
            className="inline-flex items-center gap-1.5 bg-[#1D6B5C] px-3.5 py-2 text-xs font-semibold text-white transition-colors hover:bg-[#165448]"
          >
            <Download className="h-3.5 w-3.5" />
            <span>下载 PPTX (14 MB)</span>
          </a>
          <a
            href="/api/ppt/download/stele_progress_1224.tex"
            download="stele_progress_1224.tex"
            className="inline-flex items-center gap-1.5 border border-[#DDD6C8] bg-white px-3 py-2 text-xs font-medium text-[#1B2430] hover:border-[#1B2430]"
          >
            <FileCode2 className="h-3.5 w-3.5" />
            <span>下载 XeLaTeX .tex</span>
          </a>
          <button
            type="button"
            onClick={() => setShowNotes((v) => !v)}
            className={`inline-flex items-center gap-1.5 border px-3 py-2 text-xs font-medium transition-colors ${
              showNotes
                ? 'border-[#1D6B5C] bg-[#E8F3F0] text-[#1D6B5C]'
                : 'border-[#DDD6C8] bg-white text-[#4A5360]'
            }`}
          >
            <StickyNote className="h-3.5 w-3.5" />
            <span>演讲备注</span>
          </button>
          <button
            type="button"
            onClick={() => setIsFullscreen(true)}
            className="inline-flex items-center gap-1.5 border border-[#1B2430] bg-[#1B2430] px-3 py-2 text-xs font-medium text-white hover:bg-[#2C3747]"
          >
            <Maximize2 className="h-3.5 w-3.5" />
            <span>全屏播放</span>
          </button>
        </div>
      </div>

      {/* Chapter Filter + Prev/Next Bar */}
      <div className="mt-5 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-1 border border-[#DDD6C8] bg-white p-1">
          {CHAPTER_FILTERS.map((cf) => {
            const active = chapter === cf.id;
            return (
              <button
                key={cf.id}
                type="button"
                onClick={() => handleSelectChapter(cf.id)}
                className={`px-3 py-1.5 text-xs font-medium transition-colors ${
                  active
                    ? 'bg-[#1D6B5C] text-white'
                    : 'text-[#4A5360] hover:bg-[#F3EFE6] hover:text-[#1B2430]'
                }`}
              >
                {cf.label}
              </button>
            );
          })}
        </div>

        <div className="flex items-center gap-2">
          <span className="font-mono-tabular text-xs text-[#5F6875]">
            第 {safeIdx + 1} / {visibleSlides.length} 页（总第 {String(currentSlide.id).padStart(2, '0')} 页）
          </span>
          <button
            type="button"
            onClick={() => setSlideIdx((p) => stepSlideIndex(p, -1, visibleSlides.length))}
            disabled={safeIdx === 0}
            aria-label="上一页"
            className="inline-flex h-8 w-8 items-center justify-center border border-[#DDD6C8] bg-white text-[#1B2430] hover:border-[#1D6B5C] disabled:opacity-35"
          >
            <ChevronLeft className="h-4 w-4" />
          </button>
          <button
            type="button"
            onClick={() => setSlideIdx((p) => stepSlideIndex(p, 1, visibleSlides.length))}
            disabled={safeIdx >= visibleSlides.length - 1}
            aria-label="下一页"
            className="inline-flex h-8 w-8 items-center justify-center border border-[#DDD6C8] bg-white text-[#1B2430] hover:border-[#1D6B5C] disabled:opacity-35"
          >
            <ChevronRight className="h-4 w-4" />
          </button>
        </div>
      </div>

      {/* Main Slide Canvas */}
      <div className="mt-4">{renderSlideCanvas(currentSlide, true)}</div>

      {/* Presenter Notes Drawer */}
      {showNotes && (
        <div className="mt-4 border border-[#DDD6C8] bg-white px-6 py-4">
          <div className="flex items-center justify-between gap-2 text-xs font-semibold text-[#1D6B5C]">
            <span>演讲讲稿与图表要点（Slide {String(currentSlide.id).padStart(2, '0')}）</span>
            <span className="font-mono-tabular font-normal text-[#7A828E]">
              键盘 ← / → 切换页面 · 点击任意图片可放大
            </span>
          </div>
          <p className="mt-2 text-[13.5px] leading-relaxed text-[#3E4652]">
            {currentSlide.presenterNotes}
          </p>
        </div>
      )}

      {/* 16-Slide Filmstrip Navigation */}
      <div className="mt-6">
        <div className="mb-2.5 flex items-center justify-between text-xs text-[#5F6875]">
          <span className="font-medium text-[#1B2430]">全册页面目录索引</span>
          <span>点击缩略卡片快速跳转</span>
        </div>
        <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4 lg:grid-cols-8">
          {visibleSlides.map((s, idx) => {
            const active = idx === safeIdx;
            return (
              <button
                key={s.id}
                type="button"
                onClick={() => setSlideIdx(idx)}
                className={`flex flex-col border p-2.5 text-left transition-colors ${
                  active
                    ? 'border-[#1D6B5C] bg-[#E8F3F0] text-[#1B2430]'
                    : 'border-[#DDD6C8] bg-white text-[#4A5360] hover:border-[#1B2430]/40'
                }`}
              >
                <div className="flex items-center justify-between font-mono-tabular text-[11px]">
                  <span className={active ? 'font-bold text-[#1D6B5C]' : 'text-[#7A828E]'}>
                    {String(s.id).padStart(2, '0')}
                  </span>
                  <span className="truncate text-[10px] text-[#7A828E]">{s.chapterLabel.split(' · ')[0]}</span>
                </div>
                <div className="mt-1 line-clamp-2 text-[11.5px] font-medium leading-snug text-[#1B2430]">
                  {s.title}
                </div>
              </button>
            );
          })}
        </div>
      </div>
    </div>
  );
}
