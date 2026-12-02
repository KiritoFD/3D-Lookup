import { useEffect, useMemo, useState } from 'react';
import {
  ChevronDown,
  ChevronUp,
  Eye,
  EyeOff,
  Layers,
  PanelRightClose,
  PanelRightOpen,
  Play,
  Sun,
} from 'lucide-react';
import { ActiveViewPanel } from './components/ActiveViewPanel';
import { BenchmarksView } from './components/BenchmarksView';
import { DirectorPanel } from './components/DirectorPanel';
import { ProfileChart1D, SensorPreview2D } from './components/SensorPreview2D';
import { SteleViewport3D, type CameraPresetTarget } from './components/SteleViewport3D';
import { buildDirectorTrace } from './engine/directorData';
import {
  buildSteleField,
  sampleProfile1D,
  STELE_SCENARIOS,
} from './engine/steleField';
import type {
  AgentEngineVersion,
  DamageFeature,
  GlyphSlot,
  RenderMode,
  ScenarioId,
  WorkspaceTab,
} from './engine/types';

const RENDER_MODES: { id: RenderMode; label: string }[] = [
  { id: 'raking_light', label: '侧光 raking' },
  { id: 'relief_local', label: '凹凸 relief' },
  { id: 'height_layered', label: '分层 height' },
  { id: 'validity', label: '有效 validity' },
  { id: 'rubbing', label: '拓片 rubbing' },
  { id: 'normal_rgb', label: '法线 normal' },
  { id: 'neutral', label: '中性 neutral' },
];

const CAMERA_PRESETS: { id: string; label: string; yaw: number; pitch: number; dist: number; y: number }[] = [
  { id: 'front', label: '正面 0°', yaw: 0, pitch: -4, dist: 3.65, y: 1.32 },
  { id: 'oblique_pos', label: '绕拍 +40°', yaw: 40, pitch: -4, dist: 3.15, y: 1.32 },
  { id: 'oblique_neg', label: '绕拍 −40°', yaw: -40, pitch: -4, dist: 3.15, y: 1.32 },
  { id: 'back', label: '背面 180°', yaw: 180, pitch: -4, dist: 3.65, y: 1.32 },
  { id: 'overview', label: '三轴概览', yaw: 24, pitch: 14, dist: 4.15, y: 1.28 },
];

const PROFILE_PRESETS: { id: string; label: string; line: [[number, number], [number, number]] }[] = [
  { id: 'crack', label: '横跨裂纹槽', line: [[195, 510], [360, 510]] },
  { id: 'cover', label: '横跨遮挡区', line: [[440, 405], [755, 405]] },
  { id: 'spall', label: '横跨浅剥落', line: [[355, 905], [585, 905]] },
  { id: 'void', label: '横跨缺面洞', line: [[760, 885], [960, 885]] },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<WorkspaceTab>('inspect');
  const [scenarioId, setScenarioId] = useState<ScenarioId>('curved_occluded');
  const [engineVersion, setEngineVersion] = useState<AgentEngineVersion>('optimized');

  const [renderMode, setRenderMode] = useState<RenderMode>('raking_light');
  const [azimuthDeg, setAzimuthDeg] = useState<number>(38);
  const [elevationDeg, setElevationDeg] = useState<number>(22);
  const [sensorYawDeg, setSensorYawDeg] = useState<number>(0);
  const [sensorPitchDeg, setSensorPitchDeg] = useState<number>(0);
  const [useBackPanel, setUseBackPanel] = useState<boolean>(false);

  const [showCoverFragment, setShowCoverFragment] = useState<boolean>(true);
  const [coverGhostMode, setCoverGhostMode] = useState<boolean>(false);
  const [showFrustum, setShowFrustum] = useState<boolean>(true);
  const [dockOpen, setDockOpen] = useState<boolean>(true);
  const [drawerOpen, setDrawerOpen] = useState<boolean>(true);

  const [selectedGlyphId, setSelectedGlyphId] = useState<string | null>('g_00006');
  const [selectedDamageId, setSelectedDamageId] = useState<string | null>(null);
  const [profilePresetId, setProfilePresetId] = useState<string>('crack');
  const [cameraPreset, setCameraPreset] = useState<CameraPresetTarget | null>(null);

  // Bounded Director playback state
  const [directorStepIdx, setDirectorStepIdx] = useState<number>(0);
  const [isPlayingDirector, setIsPlayingDirector] = useState<boolean>(false);

  const field = useMemo(() => buildSteleField(scenarioId), [scenarioId]);
  const directorSteps = useMemo(
    () => buildDirectorTrace(scenarioId, engineVersion),
    [scenarioId, engineVersion],
  );

  const selectedGlyph: GlyphSlot | null = useMemo(
    () => field.glyphs.find((g) => g.id === selectedGlyphId) ?? null,
    [field, selectedGlyphId],
  );

  const selectedDamage: DamageFeature | null = useMemo(
    () => field.damages.find((d) => d.id === selectedDamageId) ?? null,
    [field, selectedDamageId],
  );

  const activeProfileLine = useMemo(
    () => (PROFILE_PRESETS.find((p) => p.id === profilePresetId) ?? PROFILE_PRESETS[0]).line,
    [profilePresetId],
  );

  const profileSamples = useMemo(
    () => sampleProfile1D(field, activeProfileLine[0], activeProfileLine[1], 72, sensorYawDeg),
    [field, activeProfileLine, sensorYawDeg],
  );

  const triggerCamera = (yawDeg: number, pitchDeg: number, distance = 3.5, targetY = 1.32) => {
    setCameraPreset({
      id: `cam_${yawDeg}_${pitchDeg}`,
      yawDeg,
      pitchDeg,
      distance,
      targetY,
      nonce: Date.now() + Math.random(),
    });
  };

  // Sync 3D viewport & sensor when stepping through Bounded Director
  const applyDirectorStep = (idx: number) => {
    const safeIdx = Math.max(0, Math.min(directorSteps.length - 1, idx));
    setDirectorStepIdx(safeIdx);
    const step = directorSteps[safeIdx];
    if (!step) return;
    setRenderMode(step.renderMode);
    const isBack = Math.abs(step.cameraYaw) >= 150;
    setUseBackPanel(isBack);
    setSensorYawDeg(isBack ? 0 : step.cameraYaw);
    setSensorPitchDeg(step.cameraPitch);
    setSelectedGlyphId(step.glyphId ?? null);
    setSelectedDamageId(step.damageId ?? null);
    triggerCamera(
      step.cameraYaw,
      step.cameraPitch === 0 ? -4 : step.cameraPitch,
      step.focusRect ? 3.0 : 3.65,
      1.32,
    );
  };

  // Auto-advance timer when Director playback is active
  useEffect(() => {
    if (!isPlayingDirector) return;
    const timer = window.setInterval(() => {
      setDirectorStepIdx((prev) => {
        const next = prev + 1;
        if (next >= directorSteps.length) {
          setIsPlayingDirector(false);
          return prev;
        }
        applyDirectorStep(next);
        return next;
      });
    }, 2400);
    return () => window.clearInterval(timer);
  }, [isPlayingDirector, directorSteps]);

  // Keyboard shortcut 'H' to toggle bottom control dock (Zen / Cinema inspection mode)
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return;
      if (e.key === 'h' || e.key === 'H') {
        setDockOpen((v) => !v);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);

  const handleSelectSurfacePoint = (u1000: number, v1000: number) => {
    // Match glyph box first, then damage polygon bbox
    const hitGlyph = field.glyphs.find(
      (g) =>
        u1000 >= g.bbox1000[0] &&
        u1000 <= g.bbox1000[2] &&
        v1000 >= g.bbox1000[1] &&
        v1000 <= g.bbox1000[3],
    );
    if (hitGlyph) {
      setSelectedGlyphId(hitGlyph.id);
      setSelectedDamageId(null);
      return;
    }
    const hitDamage = field.damages.find(
      (d) =>
        u1000 >= d.bbox1000[0] &&
        u1000 <= d.bbox1000[2] &&
        v1000 >= d.bbox1000[1] &&
        v1000 <= d.bbox1000[3],
    );
    if (hitDamage) {
      setSelectedDamageId(hitDamage.id);
      setSelectedGlyphId(null);
    }
  };

  const handleChangeScenario = (nextId: ScenarioId) => {
    setIsPlayingDirector(false);
    setScenarioId(nextId);
    setDirectorStepIdx(0);
    setUseBackPanel(false);
    setSensorYawDeg(0);
    setSensorPitchDeg(0);
    if (nextId === 'yuanmi_open_mesh') {
      setSelectedGlyphId('g_00001');
      setSelectedDamageId(null);
      setRenderMode('raking_light');
      triggerCamera(20, -4, 3.65, 1.32);
    } else {
      setSelectedGlyphId('g_00006');
      setSelectedDamageId(null);
      setRenderMode('height_layered');
      triggerCamera(16, -4, 3.55, 1.32);
    }
  };

  const handleStartLiveDemo = () => {
    setActiveTab('director');
    setDrawerOpen(true);
    applyDirectorStep(0);
    setIsPlayingDirector(true);
  };

  const focusRect: [number, number, number, number] | undefined =
    activeTab === 'director'
      ? directorSteps[directorStepIdx]?.focusRect
      : activeTab === 'active_view'
        ? [492, 304, 700, 696]
        : selectedGlyph?.bbox1000 ?? selectedDamage?.bbox1000;

  return (
    <div className="flex h-screen w-screen flex-col overflow-hidden bg-[#0e1115] text-[#e6eaf0]">
      {/* Strictly 3-Zone Top Bar Contract */}
      <header className="flex h-14 shrink-0 items-center justify-between gap-8 border-b border-white/8 bg-[#12161c] px-6">
        <a
          href="#top"
          onClick={(e) => {
            e.preventDefault();
            setActiveTab('inspect');
          }}
          className="font-display text-lg font-bold tracking-tight text-[#f8fafc] whitespace-nowrap shrink-0"
        >
          Stele3D
        </a>

        <nav className="flex items-center gap-6 overflow-x-auto text-sm font-medium">
          {(
            [
              { id: 'inspect', label: '三维查验' },
              { id: 'director', label: '有界循环' },
              { id: 'active_view', label: '主动视角' },
              { id: 'benchmarks', label: '优化对比' },
            ] as { id: WorkspaceTab; label: string }[]
          ).map((item) => {
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => {
                  setActiveTab(item.id);
                  if (item.id !== 'benchmarks') setDrawerOpen(true);
                  if (item.id === 'active_view') {
                    setSensorYawDeg(40);
                    setSensorPitchDeg(0);
                    setUseBackPanel(false);
                    triggerCamera(38, -4, 3.15, 1.32);
                  }
                }}
                className={`relative py-4 transition-colors whitespace-nowrap shrink-0 ${
                  active ? 'text-[#f8fafc]' : 'text-[#8b96a6] hover:text-[#e6eaf0]'
                }`}
              >
                {item.label}
                {active && (
                  <span className="absolute right-0 bottom-0 left-0 h-[2px] bg-[#d99b43]" />
                )}
              </button>
            );
          })}
        </nav>

        <div className="flex items-center shrink-0">
          <button
            type="button"
            onClick={handleStartLiveDemo}
            className="inline-flex items-center gap-1.5 bg-[#d99b43] px-4 py-2 text-xs font-semibold text-[#0e1115] transition-colors hover:bg-[#e5aa52] whitespace-nowrap shrink-0"
          >
            <Play className="h-3.5 w-3.5 fill-current" />
            <span>运行取证演示</span>
          </button>
        </div>
      </header>

      {/* Main Content Area */}
      <main className="relative flex min-h-0 flex-1 overflow-hidden">
        {activeTab === 'benchmarks' ? (
          <div className="w-full">
            <BenchmarksView
              onLaunchScenario={(id) => {
                handleChangeScenario(id);
                setActiveTab('inspect');
              }}
            />
          </div>
        ) : (
          <>
            {/* Center / Left: Unobstructed 3D WebGL Viewport */}
            <div className="relative flex-1 min-w-0 bg-[#0e1115]">
              <SteleViewport3D
                field={field}
                renderMode={renderMode}
                azimuthDeg={azimuthDeg}
                elevationDeg={elevationDeg}
                sensorYawDeg={sensorYawDeg}
                sensorPitchDeg={sensorPitchDeg}
                focusRect={focusRect}
                selectedGlyph={selectedGlyph}
                selectedDamage={selectedDamage}
                profileLine={activeProfileLine}
                showFrustum={showFrustum}
                showCoverFragment={showCoverFragment}
                coverGhostMode={coverGhostMode}
                cameraPreset={cameraPreset}
                onSelectSurfacePoint={handleSelectSurfacePoint}
              />

              {/* Minimal Top-Left Specimen Title (Clean unboxed metadata, no pills, no pulsing dots) */}
              <div className="pointer-events-none absolute top-4 left-5 z-10 max-w-md">
                <div className="text-sm font-semibold text-[#f1f5f9]">{field.scenario.name}</div>
                <div className="mt-0.5 font-mono-tabular text-xs text-[#94a3b8]">
                  {field.scenario.meshFaces.toLocaleString()} 三角面 · 单位 {field.scenario.unitLabel} ·{' '}
                  {sensorYawDeg === 0 ? '正射 0°' : `斜视 ${sensorYawDeg > 0 ? `+${sensorYawDeg}` : sensorYawDeg}°`}
                </div>
              </div>

              {/* Top-Right Compact Drawer Toggle Only (zero floating cards covering model) */}
              <div className="absolute top-4 right-4 z-10">
                <button
                  type="button"
                  onClick={() => setDrawerOpen((v) => !v)}
                  className="inline-flex items-center gap-1.5 border border-white/12 bg-[#141921]/95 px-3 py-1.5 text-xs font-medium text-[#cbd5e1] transition-colors hover:text-[#f8fafc] whitespace-nowrap"
                >
                  {drawerOpen ? (
                    <>
                      <PanelRightClose className="h-3.5 w-3.5" />
                      <span>收起侧栏</span>
                    </>
                  ) : (
                    <>
                      <PanelRightOpen className="h-3.5 w-3.5" />
                      <span>展开取证面板</span>
                    </>
                  )}
                </button>
              </div>

              {/* Unified Collapsible Bottom Control Dock (Zero backdrop-filter over WebGL!) */}
              <div className="pointer-events-none absolute right-4 bottom-4 left-4 z-10 flex flex-col items-center">
                <button
                  type="button"
                  onClick={() => setDockOpen((v) => !v)}
                  className="pointer-events-auto inline-flex items-center gap-1.5 border border-b-0 border-white/12 bg-[#141921]/95 px-3 py-1 text-[11px] font-medium text-[#94a3b8] transition-colors hover:text-[#f1f5f9] whitespace-nowrap"
                >
                  {dockOpen ? <ChevronDown className="h-3 w-3" /> : <ChevronUp className="h-3 w-3" />}
                  <span>{dockOpen ? '收起控制栏 (H)' : '展开控制栏 (H)'}</span>
                </button>

                {dockOpen && (
                  <div className="pointer-events-auto w-full max-w-[900px] border border-white/12 bg-[#141921]/95 px-4 py-3">
                    {/* Row 1: Render Modes */}
                    <div className="flex flex-wrap items-center justify-between gap-3">
                      <div className="flex flex-wrap items-center gap-1">
                        {RENDER_MODES.map((m) => (
                          <button
                            key={m.id}
                            type="button"
                            onClick={() => setRenderMode(m.id)}
                            className={`px-2.5 py-1 text-xs font-medium transition-colors whitespace-nowrap ${
                              renderMode === m.id
                                ? 'bg-[#d99b43] text-[#0e1115]'
                                : 'bg-[#1c222c] text-[#cbd5e1] hover:bg-[#252d3a]'
                            }`}
                          >
                            {m.label}
                          </button>
                        ))}
                      </div>

                      {/* Visibility toggles */}
                      <div className="flex items-center gap-2 text-xs">
                        {field.scenario.hasCoverFragment && (
                          <>
                            <button
                              type="button"
                              onClick={() => setShowCoverFragment((v) => !v)}
                              className={`inline-flex items-center gap-1 border px-2.5 py-1 transition-colors whitespace-nowrap ${
                                showCoverFragment
                                  ? 'border-white/16 bg-[#1e2530] text-[#f1f5f9]'
                                  : 'border-white/8 bg-transparent text-[#7b8796]'
                              }`}
                            >
                              {showCoverFragment ? (
                                <Eye className="h-3 w-3" />
                              ) : (
                                <EyeOff className="h-3 w-3" />
                              )}
                              <span>遮挡片</span>
                            </button>
                            <button
                              type="button"
                              onClick={() => setCoverGhostMode((v) => !v)}
                              className={`inline-flex items-center gap-1 border px-2.5 py-1 transition-colors whitespace-nowrap ${
                                coverGhostMode
                                  ? 'border-[#d99b43]/50 bg-[#d99b43]/15 text-[#f1f5f9]'
                                  : 'border-white/8 bg-transparent text-[#94a3b8]'
                              }`}
                            >
                              <Layers className="h-3 w-3" />
                              <span>半透对比</span>
                            </button>
                          </>
                        )}
                        <button
                          type="button"
                          onClick={() => setShowFrustum((v) => !v)}
                          className={`border px-2.5 py-1 transition-colors whitespace-nowrap ${
                            showFrustum
                              ? 'border-[#3fb97f]/40 bg-[#3fb97f]/12 text-[#d1fae5]'
                              : 'border-white/8 bg-transparent text-[#7b8796]'
                          }`}
                        >
                          采样视锥
                        </button>
                      </div>
                    </div>

                    {/* Row 2: Camera Presets + Raking Light Sliders */}
                    <div className="mt-2.5 flex flex-wrap items-center justify-between gap-4 border-t border-white/8 pt-2.5">
                      <div className="flex flex-wrap items-center gap-1.5">
                        {CAMERA_PRESETS.map((cp) => (
                          <button
                            key={cp.id}
                            type="button"
                            onClick={() => {
                              const back = cp.id === 'back';
                              setUseBackPanel(back);
                              setSensorYawDeg(back ? 0 : cp.id === 'overview' ? 0 : cp.yaw);
                              setSensorPitchDeg(0);
                              triggerCamera(cp.yaw, cp.pitch, cp.dist, cp.y);
                            }}
                            className="border border-white/10 bg-[#1a2029] px-2.5 py-1 text-[11px] font-medium text-[#cbd5e1] transition-colors hover:border-white/20 hover:text-[#f8fafc] whitespace-nowrap"
                          >
                            {cp.label}
                          </button>
                        ))}
                      </div>

                      <div className="flex items-center gap-4 text-[11px] text-[#94a3b8]">
                        <label className="flex items-center gap-2 whitespace-nowrap">
                          <Sun className="h-3.5 w-3.5 text-[#d99b43]" />
                          <span>方位</span>
                          <input
                            type="range"
                            min={-90}
                            max={90}
                            value={azimuthDeg}
                            onChange={(e) => setAzimuthDeg(Number(e.target.value))}
                            className="w-20 accent-[#d99b43]"
                          />
                          <span className="font-mono-tabular w-8 text-right text-[#e6eaf0]">
                            {azimuthDeg}°
                          </span>
                        </label>
                        <label className="flex items-center gap-2 whitespace-nowrap">
                          <span>仰角</span>
                          <input
                            type="range"
                            min={10}
                            max={75}
                            value={elevationDeg}
                            onChange={(e) => setElevationDeg(Number(e.target.value))}
                            className="w-20 accent-[#d99b43]"
                          />
                          <span className="font-mono-tabular w-8 text-right text-[#e6eaf0]">
                            {elevationDeg}°
                          </span>
                        </label>
                      </div>
                    </div>
                  </div>
                )}
              </div>
            </div>

            {/* Docked Right-Hand Evidence & Agent Inspector */}
            {drawerOpen && (
              <aside className="flex w-[390px] xl:w-[420px] shrink-0 flex-col border-l border-white/8 bg-[#13171d]">
                {/* Scenario Selector Strip */}
                <div className="border-b border-white/8 p-3.5">
                  <div className="text-[11px] font-medium text-[#8b96a6]">测试标本场景</div>
                  <div className="mt-2 grid grid-cols-3 gap-1 bg-[#0e1115] p-1 border border-white/8">
                    {(Object.keys(STELE_SCENARIOS) as ScenarioId[]).map((id) => {
                      const sc = STELE_SCENARIOS[id];
                      const active = scenarioId === id;
                      return (
                        <button
                          key={id}
                          type="button"
                          onClick={() => handleChangeScenario(id)}
                          className={`px-2 py-1.5 text-xs font-medium transition-colors whitespace-nowrap truncate ${
                            active
                              ? 'bg-[#222833] text-[#f8fafc]'
                              : 'text-[#8b96a6] hover:text-[#e6eaf0]'
                          }`}
                        >
                          {sc.shortName}
                        </button>
                      );
                    })}
                  </div>
                  <p className="mt-2 text-[11px] leading-relaxed text-[#94a3b8]">
                    {field.scenario.description}
                  </p>
                </div>

                {/* Contextual Scrollable Drawer Body */}
                <div className="min-h-0 flex-1 overflow-y-auto">
                  {activeTab === 'director' ? (
                    <DirectorPanel
                      steps={directorSteps}
                      currentStepIdx={directorStepIdx}
                      isPlaying={isPlayingDirector}
                      engineVersion={engineVersion}
                      onChangeEngineVersion={(v) => {
                        setEngineVersion(v);
                        setIsPlayingDirector(false);
                        setDirectorStepIdx(0);
                      }}
                      onSelectStep={(idx) => {
                        setIsPlayingDirector(false);
                        applyDirectorStep(idx);
                      }}
                      onTogglePlay={() => {
                        if (!isPlayingDirector && directorStepIdx >= directorSteps.length - 1) {
                          applyDirectorStep(0);
                        }
                        setIsPlayingDirector((p) => !p);
                      }}
                      onStepForward={() => {
                        setIsPlayingDirector(false);
                        applyDirectorStep((directorStepIdx + 1) % directorSteps.length);
                      }}
                      onReset={() => {
                        setIsPlayingDirector(false);
                        applyDirectorStep(0);
                      }}
                    />
                  ) : activeTab === 'active_view' ? (
                    <ActiveViewPanel
                      field={field}
                      engineVersion={engineVersion}
                      onChangeEngineVersion={setEngineVersion}
                      sensorYawDeg={sensorYawDeg}
                      sensorPitchDeg={sensorPitchDeg}
                      azimuthDeg={azimuthDeg}
                      elevationDeg={elevationDeg}
                      onSelectPose={(yaw, pitch) => {
                        setUseBackPanel(false);
                        setSensorYawDeg(yaw);
                        setSensorPitchDeg(pitch);
                        triggerCamera(yaw, pitch === 0 ? -4 : pitch, 3.1, 1.32);
                      }}
                    />
                  ) : (
                    /* Default Tab: 3D Inspection & Sensor Evidence Ledger */
                    <div className="flex flex-col gap-5 p-4">
                      {/* Live 2D Resampled Sensor Viewport */}
                      <div className="grid grid-cols-2 gap-3">
                        <SensorPreview2D
                          field={field}
                          mode={renderMode}
                          yawDeg={sensorYawDeg}
                          pitchDeg={sensorPitchDeg}
                          azimuthDeg={azimuthDeg}
                          elevationDeg={elevationDeg}
                          useBackPanel={useBackPanel}
                          selectedGlyph={selectedGlyph}
                          selectedDamage={selectedDamage}
                          profileLine={activeProfileLine}
                          onClickPoint={handleSelectSurfacePoint}
                          title={useBackPanel ? '背面重采样 (back)' : '原网格重采样视图'}
                          subtitle={`${renderMode}`}
                        />

                        {/* Zoomed Slot / Damage Crop */}
                        <SensorPreview2D
                          field={field}
                          mode={
                            selectedDamage?.kind === 'missing_surface'
                              ? 'validity'
                              : selectedGlyph?.occludedByCover && sensorYawDeg === 0
                                ? 'height_layered'
                                : 'relief_local'
                          }
                          yawDeg={selectedGlyph?.occludedByCover ? (sensorYawDeg === 0 ? 40 : sensorYawDeg) : sensorYawDeg}
                          pitchDeg={sensorPitchDeg}
                          azimuthDeg={azimuthDeg}
                          elevationDeg={elevationDeg}
                          rect1000={
                            selectedGlyph?.bbox1000 ??
                            selectedDamage?.bbox1000 ?? [492, 304, 700, 696]
                          }
                          maskCoverToGrey={Boolean(selectedGlyph?.occludedByCover)}
                          useBackPanel={useBackPanel}
                          title={
                            selectedGlyph
                              ? `局部重采样 · ${selectedGlyph.id}`
                              : selectedDamage
                                ? `损伤特写 · ${selectedDamage.id}`
                                : '遮挡区斜视 (+40°)'
                          }
                          subtitle={
                            selectedGlyph?.occludedByCover
                              ? `绕拍 +40° 掩码`
                              : '高密原面采样'
                          }
                        />
                      </div>

                      {/* Selected Glyph or Damage Provenance Metadata */}
                      {selectedGlyph && (
                        <div className="border border-white/10 bg-[#181d25] p-3 text-xs">
                          <div className="flex items-center justify-between">
                            <div className="flex items-baseline gap-2">
                              <span className="font-glyph text-xl font-bold text-[#f8fafc]">
                                {selectedGlyph.trueChar ?? '□'}
                              </span>
                              <span className="font-mono-tabular text-[#d99b43]">
                                {selectedGlyph.id}
                              </span>
                            </div>
                            <span className="text-[11px] text-[#94a3b8]">
                              {selectedGlyph.occludedByCover
                                ? selectedGlyph.trueChar
                                  ? '曲面斜视绕拍恢复'
                                  : '反事实物理擦除 · 弃答 null'
                                : '正射原生命中'}
                            </span>
                          </div>
                          <div className="mt-2 grid grid-cols-2 gap-y-1 font-mono-tabular text-[11px] text-[#94a3b8]">
                            <span>bbox_1000: [{selectedGlyph.bbox1000.join(', ')}]</span>
                            <span className="text-right">
                              面片数: {selectedGlyph.faceCount.toLocaleString()}
                            </span>
                            <span>示例三角面: #{selectedGlyph.sampleFaceId}</span>
                            <span className="text-right">
                              重心: ({selectedGlyph.barycentric[0]}, {selectedGlyph.barycentric[1]})
                            </span>
                          </div>
                        </div>
                      )}

                      {selectedDamage && (
                        <div className="border border-white/10 bg-[#181d25] p-3 text-xs">
                          <div className="flex items-center justify-between">
                            <span className="font-semibold text-[#f1f5f9]">
                              {selectedDamage.label} ({selectedDamage.id})
                            </span>
                            <span className="font-mono-tabular text-[11px] text-[#3fb97f]">
                              IoU {selectedDamage.iouBaseline.toFixed(3)} → {selectedDamage.iouOptimized.toFixed(3)}
                            </span>
                          </div>
                          <p className="mt-1.5 text-[11px] leading-relaxed text-[#94a3b8]">
                            {selectedDamage.note}
                          </p>
                        </div>
                      )}

                      {/* 4x4 Inscription Grid Ledger (Vertical Right-to-Left) */}
                      <div>
                        <div className="flex items-baseline justify-between text-xs">
                          <span className="font-semibold text-[#e6eaf0]">
                            碑文字位账本（竖排右起 · 点击聚焦）
                          </span>
                          <span className="font-mono-tabular text-[11px] text-[#8b96a6]">
                            {field.glyphs.filter((g) => g.trueChar).length}/16 有刻痕
                          </span>
                        </div>
                        <div className="mt-2 grid grid-cols-4 gap-1.5">
                          {[0, 1, 2, 3].map((row) =>
                            [3, 2, 1, 0].map((col) => {
                              const g = field.glyphs.find((x) => x.col === col && x.row === row)!;
                              const isSel = selectedGlyphId === g.id;
                              return (
                                <button
                                  key={g.id}
                                  type="button"
                                  onClick={() => {
                                    setSelectedGlyphId(g.id);
                                    setSelectedDamageId(null);
                                    if (g.occludedByCover) {
                                      setSensorYawDeg(40);
                                      triggerCamera(38, -4, 3.05, 1.32);
                                    } else {
                                      setSensorYawDeg(0);
                                      triggerCamera(0, -4, 3.3, 1.32);
                                    }
                                  }}
                                  className={`flex flex-col items-center justify-center border py-2 transition-colors ${
                                    isSel
                                      ? 'border-[#d99b43] bg-[#d99b43]/15 text-[#f8fafc]'
                                      : g.occludedByCover
                                        ? 'border-[#e89b33]/40 bg-[#1a1f28] text-[#f1f5f9] hover:border-[#e89b33]'
                                        : 'border-white/8 bg-[#181d25] text-[#cbd5e1] hover:border-white/20'
                                  }`}
                                >
                                  <span className="font-glyph text-lg leading-none">
                                    {g.trueChar ?? '□'}
                                  </span>
                                  <span className="mt-1 font-mono-tabular text-[10px] text-[#8b96a6]">
                                    {g.occludedByCover ? (g.trueChar ? '+40°' : '擦除') : g.id.slice(-2)}
                                  </span>
                                </button>
                              );
                            }),
                          )}
                        </div>
                      </div>

                      {/* Independent Geometric Damage Channels */}
                      {field.damages.length > 0 && (
                        <div className="border-t border-white/8 pt-3">
                          <div className="flex items-baseline justify-between text-xs">
                            <span className="font-semibold text-[#e6eaf0]">独立几何损伤通道</span>
                            <span className="text-[11px] text-[#8b96a6]">不与 OCR 混淆</span>
                          </div>
                          <div className="mt-2 flex flex-col gap-1.5">
                            {field.damages.map((d) => {
                              const isSel = selectedDamageId === d.id;
                              return (
                                <button
                                  key={d.id}
                                  type="button"
                                  onClick={() => {
                                    setSelectedDamageId(d.id);
                                    setSelectedGlyphId(null);
                                    setRenderMode(
                                      d.kind === 'missing_surface' ? 'validity' : 'relief_local',
                                    );
                                    setProfilePresetId(
                                      d.kind === 'missing_surface'
                                        ? 'void'
                                        : d.kind === 'suspected_crack'
                                          ? 'crack'
                                          : 'spall',
                                    );
                                  }}
                                  className={`flex items-center justify-between border px-3 py-2 text-left text-xs transition-colors ${
                                    isSel
                                      ? 'border-[#d99b43] bg-[#d99b43]/12 text-[#f8fafc]'
                                      : 'border-white/8 bg-[#181d25] text-[#cbd5e1] hover:border-white/20'
                                  }`}
                                >
                                  <div>
                                    <div className="font-medium">{d.label}</div>
                                    <div className="font-mono-tabular text-[10px] text-[#8b96a6]">
                                      {d.channel}
                                    </div>
                                  </div>
                                  <div className="text-right font-mono-tabular text-[11px]">
                                    <div className="text-[#3fb97f]">
                                      IoU {d.iouOptimized.toFixed(2)}
                                    </div>
                                    <div className="text-[10px] text-[#7b8796]">
                                      {d.detectedBaseline ? '基线已检' : '优化新增'}
                                    </div>
                                  </div>
                                </button>
                              );
                            })}
                          </div>
                        </div>
                      )}

                      {/* 1D Profile Ray Sampler */}
                      <div>
                        <div className="mb-2 flex flex-wrap gap-1">
                          {PROFILE_PRESETS.map((p) => (
                            <button
                              key={p.id}
                              type="button"
                              onClick={() => setProfilePresetId(p.id)}
                              className={`px-2 py-1 text-[11px] font-medium transition-colors whitespace-nowrap ${
                                profilePresetId === p.id
                                  ? 'bg-[#222833] text-[#60a5fa]'
                                  : 'bg-[#181d25] text-[#8b96a6] hover:text-[#e6eaf0]'
                              }`}
                            >
                              {p.label}
                            </button>
                          ))}
                        </div>
                        <ProfileChart1D
                          points={profileSamples}
                          unitLabel={field.scenario.unitLabel}
                        />
                      </div>
                    </div>
                  )}
                </div>
              </aside>
            )}
          </>
        )}
      </main>
    </div>
  );
}
