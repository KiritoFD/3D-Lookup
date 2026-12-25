import { lazy, Suspense, useState } from 'react';
import { Landmark, Presentation } from 'lucide-react';
import type { ExperimentTrackId } from './data/showcaseData';
import type { ShowcaseSectionId } from './utils/showcaseLogic';
import { DocsHubSection } from './components/showcase/DocsHubSection';
import { ExperimentsLabSection } from './components/showcase/ExperimentsLabSection';
import { FigureLightbox, type LightboxAsset } from './components/showcase/FigureLightbox';
import { OverviewSection } from './components/showcase/OverviewSection';
import { SlideDeckSection } from './components/showcase/SlideDeckSection';

const Workbench3DView = lazy(() => import('./components/Workbench3DView'));

const NAV_ITEMS: Array<{ id: ShowcaseSectionId; label: string }> = [
  { id: 'overview', label: '总览' },
  { id: 'deck', label: '精修演示' },
  { id: 'experiments', label: '实验数据' },
  { id: 'docs', label: '文档中心' },
  { id: 'workbench3d', label: '3D 碑刻台' },
];

export default function App() {
  const [activeSection, setActiveSection] = useState<ShowcaseSectionId>('overview');
  const [deckSlideNumber, setDeckSlideNumber] = useState<number>(1);
  const [deckFullscreen, setDeckFullscreen] = useState<boolean>(false);
  const [selectedTrackId, setSelectedTrackId] = useState<ExperimentTrackId>('damage_data');
  const [selectedDocPath, setSelectedDocPath] = useState<string>(
    '01-overview/RESEARCH_SUMMARY_AND_NEXT_PLAN.md',
  );
  const [lightboxAsset, setLightboxAsset] = useState<LightboxAsset | null>(null);

  const handleOpenDeck = (slideNumber = 1, fullscreen = false) => {
    setDeckSlideNumber(slideNumber);
    setDeckFullscreen(fullscreen);
    setActiveSection('deck');
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const handleOpenTrack = (trackId: ExperimentTrackId) => {
    setSelectedTrackId(trackId);
    setActiveSection('experiments');
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const handleOpenDoc = (docPath: string) => {
    setSelectedDocPath(docPath);
    setActiveSection('docs');
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  return (
    <div className="min-h-screen bg-[#F6F3EC] text-[#1B2430]">
      {/* Clean 3-Zone Editorial Top Bar */}
      <header className="sticky top-0 z-30 border-b border-[#DDD6C8] bg-[#FAF8F4]/95 backdrop-blur-sm">
        <div className="mx-auto flex h-16 max-w-[1380px] items-center justify-between gap-4 px-4 sm:px-8 lg:px-10">
          {/* Zone 1: Brand Wordmark */}
          <a
            href="#overview"
            onClick={(e) => {
              e.preventDefault();
              setDeckFullscreen(false);
              setActiveSection('overview');
            }}
            className="flex shrink-0 items-center gap-2.5 whitespace-nowrap"
          >
            <span className="grid h-8 w-8 place-items-center bg-[#1D6B5C] text-white">
              <Landmark className="h-4 w-4" strokeWidth={1.9} />
            </span>
            <span className="font-display text-[17px] font-bold tracking-tight text-[#1B2430]">
              3D-Lookup
            </span>
            <span className="hidden font-mono-tabular text-xs text-[#7A828E] sm:inline">
              / 1224
            </span>
          </a>

          {/* Zone 2: Desktop Single-Row Navigation */}
          <nav
            aria-label="主导航"
            className="hidden items-center gap-2 md:flex"
          >
            {NAV_ITEMS.map((item) => {
              const active = activeSection === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => {
                    setDeckFullscreen(false);
                    setActiveSection(item.id);
                  }}
                  className={`relative shrink-0 whitespace-nowrap px-3 py-2 text-[13.5px] font-medium transition-colors ${
                    active
                      ? 'font-semibold text-[#1D6B5C]'
                      : 'text-[#4A5360] hover:text-[#1B2430]'
                  }`}
                >
                  {item.label}
                  {active && (
                    <span className="absolute right-3 bottom-0 left-3 h-[2px] bg-[#1D6B5C]" />
                  )}
                </button>
              );
            })}
          </nav>

          {/* Zone 3: Single Primary Action */}
          <button
            type="button"
            onClick={() => handleOpenDeck(deckSlideNumber, true)}
            className="inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap bg-[#1D6B5C] px-3.5 py-2 text-xs font-semibold text-white transition-colors hover:bg-[#165448] sm:px-4"
          >
            <Presentation className="h-3.5 w-3.5" />
            <span>全屏演示</span>
          </button>
        </div>

        {/* Mobile Secondary Scrollable Nav (visible only < md so zero clipped tabs) */}
        <nav
          aria-label="移动端主导航"
          className="flex items-center gap-1 overflow-x-auto border-t border-[#EAE4D8] bg-[#FAF8F4] px-3 py-1.5 md:hidden"
        >
          {NAV_ITEMS.map((item) => {
            const active = activeSection === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => {
                  setDeckFullscreen(false);
                  setActiveSection(item.id);
                }}
                className={`shrink-0 whitespace-nowrap px-2.5 py-1 text-xs font-medium ${
                  active
                    ? 'bg-[#1D6B5C] text-white'
                    : 'text-[#4A5360] hover:text-[#1B2430]'
                }`}
              >
                {item.label}
              </button>
            );
          })}
        </nav>
      </header>

      {/* Active View */}
      <main>
        {activeSection === 'overview' && (
          <OverviewSection
            onOpenDeck={handleOpenDeck}
            onOpenTrack={handleOpenTrack}
            onOpenDoc={handleOpenDoc}
            onOpenWorkbench3D={() => setActiveSection('workbench3d')}
            onZoomFigure={setLightboxAsset}
          />
        )}

        {activeSection === 'deck' && (
          <SlideDeckSection
            initialSlideNumber={deckSlideNumber}
            initialFullscreen={deckFullscreen}
            onOpenTrack={handleOpenTrack}
            onOpenDoc={handleOpenDoc}
            onZoomFigure={setLightboxAsset}
          />
        )}

        {activeSection === 'experiments' && (
          <ExperimentsLabSection
            initialTrackId={selectedTrackId}
            onOpenDeck={(slideNum) => handleOpenDeck(slideNum, false)}
            onOpenDoc={handleOpenDoc}
            onOpenWorkbench3D={() => setActiveSection('workbench3d')}
            onZoomFigure={setLightboxAsset}
          />
        )}

        {activeSection === 'docs' && (
          <DocsHubSection initialDocPath={selectedDocPath} />
        )}

        {activeSection === 'workbench3d' && (
          <Suspense
            fallback={
              <div className="flex h-[calc(100vh-64px)] items-center justify-center bg-[#11100f] text-sm text-[#ece7de]">
                正在载入三维碑刻取证工作台…
              </div>
            }
          >
            <Workbench3DView />
          </Suspense>
        )}
      </main>

      {/* Lightbox Modal for High-Res Experimental Figures */}
      <FigureLightbox asset={lightboxAsset} onClose={() => setLightboxAsset(null)} />
    </div>
  );
}
