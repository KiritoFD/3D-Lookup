import { useEffect, useMemo, useState } from 'react';
import {
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  ChevronUp,
  PanelRightClose,
  PanelRightOpen,
  Play,
  Sun,
} from 'lucide-react';
import { ActiveViewPanel } from './components/ActiveViewPanel';
import { BenchmarksView } from './components/BenchmarksView';
import { DirectorPanel } from './components/DirectorPanel';
import { HypothesisLoopPanel } from './components/HypothesisLoopPanel';
import { ProfileChart1D, SensorPreview2D } from './components/SensorPreview2D';
import { SteleViewport3D, type CameraPresetTarget } from './components/SteleViewport3D';
import { buildDirectorTrace } from './engine/directorData';
import {
  CALIBRATED_SPECIMENS_36,
  type CalibratedSpecimenSpec,
} from './engine/calibratedDataset36';
import { EXEMPLAR_TRAJECTORIES } from './engine/exemplarTrajectories';
import {
  buildCalibratedSpecimenField,
  buildSteleField,
  sampleProfile1D,
  STELE_SCENARIOS,
} from './engine/steleField';
import type {
  AgentEngineVersion,
  DamageFeature,
  DirectorStep,
  ExemplarTrajectory,
  GlyphSlot,
  RenderMode,
  ScenarioId,
  WorkspaceTab,
} from './engine/types';

const RENDER_MODES: { id: RenderMode; label: string }[] = [
  { id: 'raking_light', label: '侧光 raking' },
  { id: 'relief_local', label: '凹凸 relief' },
  { id: 'height_layered', label: '深度 height' },
  { id: 'validity', label: '空洞 validity' },
  { id: 'rubbing', label: '拓片 rubbing' },
  { id: 'normal_rgb', label: '法线 normal' },
  { id: 'neutral', label: '中性 neutral' },
];

const CAMERA_PRESETS: { id: string; label: string; yaw: number; pitch: number; dist: number; y: number }[] = [
  { id: 'front', label: '正面 0°', yaw: 0, pitch: -4, dist: 3.65, y: 1.32 },
  { id: 'flank_pos', label: '右侧弧 +28°', yaw: 28, pitch: -4, dist: 3.25, y: 1.32 },
  { id: 'flank_neg', label: '左侧弧 −28°', yaw: -28, pitch: -4, dist: 3.25, y: 1.32 },
  { id: 'back', label: '背面 180°', yaw: 180, pitch: -4, dist: 3.65, y: 1.32 },
  { id: 'overview', label: '三轴概览', yaw: 22, pitch: 12, dist: 4.1, y: 1.28 },
];

const PROFILE_PRESETS: { id: string; label: string; line: [[number, number], [number, number]] }[] = [
  { id: 'half_abraded', label: '横跨半字磨蚀', line: [[88, 812], [262, 812]] },
  { id: 'crack', label: '横跨裂纹槽', line: [[195, 510], [360, 510]] },
  { id: 'weathered', label: '横跨风化浅刻', line: [[500, 405], [705, 405]] },
  { id: 'spall', label: '横跨浅剥落', line: [[355, 905], [585, 905]] },
  { id: 'void', label: '横跨掉块空洞', line: [[705, 825], [965, 825]] },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<WorkspaceTab>('inspect');
  const [scenarioId, setScenarioId] = useState<ScenarioId>('half_abraded_loop');
  const [engineVersion, setEngineVersion] = useState<AgentEngineVersion>('optimized');

  const [renderMode, setRenderMode] = useState<RenderMode>('raking_light');
  const [azimuthDeg, setAzimuthDeg] = useState<number>(38);
  const [elevationDeg, setElevationDeg] = useState<number>(20);
  const [sensorYawDeg, setSensorYawDeg] = useState<number>(0);
  const [sensorPitchDeg, setSensorPitchDeg] = useState<number>(0);
  const [useBackPanel, setUseBackPanel] = useState<boolean>(false);

  const [showFrustum, setShowFrustum] = useState<boolean>(true);
  const [dockOpen, setDockOpen] = useState<boolean>(true);
  const [drawerOpen, setDrawerOpen] = useState<boolean>(true);

  const [selectedGlyphId, setSelectedGlyphId] = useState<string | null>('g_00016');
  const [selectedDamageId, setSelectedDamageId] = useState<string | null>(null);
  const [profilePresetId, setProfilePresetId] = useState<string>('half_abraded');
  const [cameraPreset, setCameraPreset] = useState<CameraPresetTarget | null>(null);

  const [activeBenchmarkSpec, setActiveBenchmarkSpec] = useState<CalibratedSpecimenSpec | null>(null);
  const [specimenGroupFilter, setSpecimenGroupFilter] = useState<
    'all' | 'tier1' | 'qin_han' | 'wei_jin' | 'tang' | 'track6'
  >('all');
  const [activeTrajectoryId, setActiveTrajectoryId] = useState<string | null>(null);
  const [directorStepIdx, setDirectorStepIdx] = useState<number>(0);
  const [isPlayingDirector, setIsPlayingDirector] = useState<boolean>(false);

  const filteredSpecimens = useMemo(() => {
    if (specimenGroupFilter === 'all') return CALIBRATED_SPECIMENS_36;
    if (specimenGroupFilter === 'tier1') {
      return CALIBRATED_SPECIMENS_36.filter(
        (s) => s.provenance.gtTier === 'tier1_real_3d_scan_locked',
      );
    }
    if (specimenGroupFilter === 'qin_han') {
      return CALIBRATED_SPECIMENS_36.filter(
        (s) => s.provenance.scriptFamily === 'qin_seal' || s.provenance.scriptFamily === 'han_clerical',
      );
    }
    if (specimenGroupFilter === 'wei_jin') {
      return CALIBRATED_SPECIMENS_36.filter(
        (s) =>
          s.provenance.scriptFamily === 'wei_regular' ||
          s.provenance.scriptFamily === 'jin_transitional',
      );
    }
    if (specimenGroupFilter === 'tang') {
      return CALIBRATED_SPECIMENS_36.filter(
        (s) =>
          s.provenance.scriptFamily === 'tang_regular' ||
          s.provenance.scriptFamily === 'tang_running',
      );
    }
    return CALIBRATED_SPECIMENS_36.filter((s) => s.track === 'track6_passage_reattribution');
  }, [specimenGroupFilter]);

  const field = useMemo(
    () =>
      activeBenchmarkSpec
        ? buildCalibratedSpecimenField(activeBenchmarkSpec)
        : buildSteleField(scenarioId),
    [activeBenchmarkSpec, scenarioId],
  );
  const activeTrajectory = useMemo(
    () => EXEMPLAR_TRAJECTORIES.find((t) => t.id === activeTrajectoryId) ?? null,
    [activeTrajectoryId],
  );
  const directorSteps = useMemo(
    () => (activeTrajectory ? activeTrajectory.steps : buildDirectorTrace(scenarioId, engineVersion)),
    [activeTrajectory, scenarioId, engineVersion],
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

  const applyDirectorStep = (idx: number, stepsOverride?: DirectorStep[]) => {
    const activeList = stepsOverride ?? directorSteps;
    const safeIdx = Math.max(0, Math.min(activeList.length - 1, idx));
    setDirectorStepIdx(safeIdx);
    const step = activeList[safeIdx];
    if (!step) return;
    setRenderMode(step.renderMode);
    const isBack = Math.abs(step.cameraYaw) >= 150;
    setUseBackPanel(isBack);
    setSensorYawDeg(isBack ? 0 : step.cameraYaw);
    setSensorPitchDeg(step.cameraPitch);
    setSelectedGlyphId(step.glyphId ?? null);
    setSelectedDamageId(step.damageId ?? null);

    const azMatch = step.tool.match(/az=(-?\d+)/);
    const elMatch = step.tool.match(/el=(\d+)/);
    if (azMatch || elMatch) {
      if (azMatch) setAzimuthDeg(Number(azMatch[1]));
      if (elMatch) setElevationDeg(Number(elMatch[1]));
    } else {
      setAzimuthDeg(38);
      setElevationDeg(20);
    }

    triggerCamera(
      step.cameraYaw,
      step.cameraPitch === 0 ? -4 : step.cameraPitch,
      step.focusRect ? 3.05 : 3.65,
      1.32,
    );
  };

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
    setActiveTrajectoryId(null);
    setActiveBenchmarkSpec(null);
    setScenarioId(nextId);
    setDirectorStepIdx(0);
    setUseBackPanel(false);
    setSensorYawDeg(0);
    setSensorPitchDeg(0);
    setAzimuthDeg(38);
    setElevationDeg(20);
    if (nextId === 'yuanmi_open_mesh') {
      setSelectedGlyphId('g_00001');
      setSelectedDamageId(null);
      setRenderMode('raking_light');
      triggerCamera(20, -4, 3.65, 1.32);
    } else if (nextId === 'half_abraded_loop') {
      setSelectedGlyphId('g_00016');
      setSelectedDamageId(null);
      setRenderMode('raking_light');
      setProfilePresetId('half_abraded');
      triggerCamera(-16, -6, 3.35, 1.15);
    } else {
      setSelectedGlyphId('g_00006');
      setSelectedDamageId(null);
      setRenderMode('raking_light');
      setProfilePresetId('weathered');
      triggerCamera(14, -4, 3.55, 1.32);
    }
  };

  const handleSelectBenchmarkSpecimen = (
    spec: CalibratedSpecimenSpec | null,
    switchToInspect = true,
  ) => {
    setIsPlayingDirector(false);
    setActiveTrajectoryId(null);
    setActiveBenchmarkSpec(spec);
    if (!spec) {
      setSelectedGlyphId(scenarioId === 'half_abraded_loop' ? 'g_00016' : 'g_00006');
      setSelectedDamageId(null);
      return;
    }
    setSelectedGlyphId(spec.targetGlyphId);
    setSelectedDamageId(null);
    setUseBackPanel(false);
    setSensorYawDeg(0);
    setSensorPitchDeg(0);
    setAzimuthDeg(38);
    setElevationDeg(18);
    setRenderMode(
      spec.abrasionMode === 'chipped_void' || spec.abrasionMode === 'corner_chip_partial'
        ? 'validity'
        : 'relief_local',
    );
    if (switchToInspect) {
      setActiveTab('inspect');
      setDrawerOpen(true);
    }
    const col = Math.floor(spec.targetSlotIdx / 4);
    triggerCamera(col >= 2 ? -16 : 14, -5, 3.2, 1.24);
  };

  const handleInspectBenchmarkSpecimen = (spec: CalibratedSpecimenSpec) => {
    handleSelectBenchmarkSpecimen(spec, true);
  };

  const handleStepSpecimen = (delta: -1 | 1) => {
    const list = filteredSpecimens.length > 0 ? filteredSpecimens : CALIBRATED_SPECIMENS_36;
    const curIdx = activeBenchmarkSpec
      ? list.findIndex((s) => s.id === activeBenchmarkSpec.id)
      : -1;
    const nextIdx =
      curIdx < 0
        ? delta > 0
          ? 0
          : list.length - 1
        : (curIdx + delta + list.length) % list.length;
    handleSelectBenchmarkSpecimen(list[nextIdx], false);
  };

  const handleLaunchTrajectory = (traj: ExemplarTrajectory | null, autoPlay = false) => {
    setIsPlayingDirector(false);
    setActiveBenchmarkSpec(null);
    if (!traj) {
      setActiveTrajectoryId(null);
      const fallbackSteps = buildDirectorTrace(scenarioId, engineVersion);
      applyDirectorStep(0, fallbackSteps);
      return;
    }
    setActiveTrajectoryId(traj.id);
    setScenarioId(traj.scenarioId);
    setActiveTab('director');
    setDrawerOpen(true);
    applyDirectorStep(0, traj.steps);
    if (autoPlay) {
      setIsPlayingDirector(true);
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
        ? [505, 305, 705, 695]
        : selectedGlyph?.bbox1000 ?? selectedDamage?.bbox1000;

  const glyphConditionLabel = (g: GlyphSlot): string => {
    if (g.condition === 'half_abraded') {
      return g.halfAbrasion === 'right_half'
        ? `半字磨蚀 · 左留「弓」右磨平`
        : `半字磨蚀 · 上留「艹」下磨平`;
    }
    if (g.condition === 'weathered_shallow') return `风化浅刻 · 残深 ${g.carveDepthMm.toFixed(2)}mm`;
    if (g.condition === 'abraded_blank') return '重度磨平 · 凹深 0.00mm · 弃答 null';
    if (g.condition === 'chipped_loss') return '石块崩落缺面 · 弃答 null';
    return `清晰刻痕 · 凹深 ${g.carveDepthMm.toFixed(2)}mm`;
  };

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
              { id: 'loop', label: '半字闭环' },
              { id: 'director', label: '有界循环' },
              { id: 'active_view', label: '主动视角' },
              { id: 'benchmarks', label: '调研与基准' },
            ] as { id: WorkspaceTab; label: string }[]
          ).map((item) => {
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => {
                  setActiveTab(item.id);
                  if (item.id !== 'benchmarks' && item.id !== 'loop') setDrawerOpen(true);
                  if (item.id === 'active_view') {
                    setSensorYawDeg(20);
                    setSensorPitchDeg(0);
                    setUseBackPanel(false);
                    triggerCamera(22, -4, 3.2, 1.32);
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
              onInspectSpecimen={handleInspectBenchmarkSpecimen}
              onOpenLoop={() => {
                handleChangeScenario('half_abraded_loop');
                setActiveTab('loop');
              }}
            />
          </div>
        ) : activeTab === 'loop' ? (
          <div className="w-full">
            <HypothesisLoopPanel
              field={field}
              scenarioId={scenarioId}
              activeBenchmarkSpec={activeBenchmarkSpec}
              onSwitchScenario={(id) => handleChangeScenario(id)}
              onSelectSpecimen={(spec) => handleSelectBenchmarkSpecimen(spec, false)}
              onFocusGlyphIn3D={(glyph) => {
                setSelectedGlyphId(glyph.id);
                setSelectedDamageId(null);
                setRenderMode('relief_local');
                setProfilePresetId('half_abraded');
                setActiveTab('inspect');
                setDrawerOpen(true);
                triggerCamera(glyph.col >= 2 ? -18 : 14, -6, 3.05, 1.02);
              }}
              onLaunchTrajectory={(traj) => handleLaunchTrajectory(traj, true)}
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
                cameraPreset={cameraPreset}
                onSelectSurfacePoint={handleSelectSurfacePoint}
              />

              {/* Minimal Top-Left Specimen Title */}
              <div className="pointer-events-none absolute top-4 left-5 z-10 max-w-md">
                <div className="text-sm font-semibold text-[#f1f5f9]">{field.scenario.name}</div>
                <div className="mt-0.5 font-mono-tabular text-xs text-[#94a3b8]">
                  {field.scenario.meshFaces.toLocaleString()} 三角面 · 单位 {field.scenario.unitLabel} ·{' '}
                  {sensorYawDeg === 0 ? '正射 0°' : `法向角 ${sensorYawDeg > 0 ? `+${sensorYawDeg}` : sensorYawDeg}°`}
                </div>
              </div>

              {/* Top-Right Compact Drawer Toggle Only */}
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

              {/* Unified Collapsible Bottom Control Dock */}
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

                      <div className="flex items-center gap-2 text-xs">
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
                          <span>侧光方位</span>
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
              <aside className="flex w-[390px] shrink-0 flex-col border-l border-white/8 bg-[#13171d] xl:w-[420px]">
                {/* Scenario & 36-Stele Museum Library Selector Strip */}
                <div className="border-b border-white/8 p-3.5">
                  <div className="flex items-center justify-between gap-2 text-[11px] font-medium text-[#8b96a6]">
                    <span>基础取证场景（4 例）</span>
                    {activeBenchmarkSpec && (
                      <button
                        type="button"
                        onClick={() => handleSelectBenchmarkSpecimen(null, false)}
                        className="font-mono-tabular text-[#f2c376] hover:underline"
                      >
                        返回基础场景
                      </button>
                    )}
                  </div>
                  <div className="mt-1.5 grid grid-cols-2 gap-1 border border-white/8 bg-[#0e1115] p-1">
                    {(Object.keys(STELE_SCENARIOS) as ScenarioId[]).map((id) => {
                      const sc = STELE_SCENARIOS[id];
                      const active = !activeBenchmarkSpec && scenarioId === id;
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

                  {/* 36 Authentic Historical Steles Picker (S01-S36) */}
                  <div className="mt-3 border-t border-white/8 pt-3">
                    <div className="flex items-center justify-between gap-2 text-[11px] font-medium text-[#d99b43]">
                      <span>历代馆藏碑刻标本库（36 碑 · S01–S36）</span>
                      <span className="font-mono-tabular text-[10px] text-[#8b96a6]">
                        {activeBenchmarkSpec ? `${activeBenchmarkSpec.id} 已载入` : '点击切换'}
                      </span>
                    </div>

                    <div className="mt-1.5 flex flex-wrap gap-1">
                      {(
                        [
                          { id: 'all', label: '全部 36' },
                          { id: 'tier1', label: '实扫 T1' },
                          { id: 'qin_han', label: '秦汉' },
                          { id: 'wei_jin', label: '魏晋南朝' },
                          { id: 'tang', label: '隋唐' },
                          { id: 'track6', label: '重归因' },
                        ] as const
                      ).map((tab) => (
                        <button
                          key={tab.id}
                          type="button"
                          onClick={() => setSpecimenGroupFilter(tab.id)}
                          className={`border px-1.5 py-0.5 text-[10px] font-medium transition-colors whitespace-nowrap ${
                            specimenGroupFilter === tab.id
                              ? 'border-[#d99b43]/60 bg-[#d99b43]/15 text-[#f2c376]'
                              : 'border-white/8 bg-[#0e1115] text-[#8b96a6] hover:text-[#e6eaf0]'
                          }`}
                        >
                          {tab.label}
                        </button>
                      ))}
                    </div>

                    <div className="mt-2 flex items-center gap-1">
                      <button
                        type="button"
                        onClick={() => handleStepSpecimen(-1)}
                        title="上一通碑刻"
                        className="flex h-8 w-7 shrink-0 items-center justify-center border border-white/12 bg-[#0e1115] text-[#cbd5e1] transition-colors hover:border-[#d99b43]/60 hover:text-[#f2c376]"
                      >
                        <ChevronLeft className="h-3.5 w-3.5" />
                      </button>
                      <select
                        value={activeBenchmarkSpec?.id ?? ''}
                        onChange={(e) => {
                          const found = CALIBRATED_SPECIMENS_36.find((s) => s.id === e.target.value);
                          if (found) handleSelectBenchmarkSpecimen(found, false);
                        }}
                        className="h-8 min-w-0 flex-1 border border-white/12 bg-[#0e1115] px-2 text-xs text-[#f1f5f9] focus:border-[#d99b43] focus:outline-none"
                      >
                        <option value="" disabled>
                          选择 36 份馆藏历史碑刻（当前：基础场景）
                        </option>
                        {filteredSpecimens.map((sp) => (
                          <option key={sp.id} value={sp.id}>
                            {sp.id} · {sp.name}
                          </option>
                        ))}
                      </select>
                      <button
                        type="button"
                        onClick={() => handleStepSpecimen(1)}
                        title="下一通碑刻"
                        className="flex h-8 w-7 shrink-0 items-center justify-center border border-white/12 bg-[#0e1115] text-[#cbd5e1] transition-colors hover:border-[#d99b43]/60 hover:text-[#f2c376]"
                      >
                        <ChevronRight className="h-3.5 w-3.5" />
                      </button>
                    </div>

                    {activeBenchmarkSpec && (
                      <div className="mt-2 border border-[#d99b43]/30 bg-[#0e1115] p-2 text-[10px]">
                        <div className="flex items-center justify-between gap-2">
                          <span className="font-semibold text-[#f2c376] truncate">
                            {activeBenchmarkSpec.provenance.museumOrSite}
                          </span>
                          <span className="shrink-0 font-mono-tabular text-[#3fb97f]">
                            {activeBenchmarkSpec.provenance.gtTier === 'tier1_real_3d_scan_locked'
                              ? 'TIER-1 实扫'
                              : 'TIER-2 拓本GT'}
                          </span>
                        </div>
                        <div className="mt-0.5 text-[#8b96a6]">
                          {activeBenchmarkSpec.provenance.carvingYear} · {activeBenchmarkSpec.dynastyStyle}
                        </div>
                        <button
                          type="button"
                          onClick={() => setActiveTab('loop')}
                          className="mt-2 w-full border border-[#d99b43]/50 bg-[#d99b43]/14 py-1 text-center text-[11px] font-medium text-[#f2c376] transition-colors hover:bg-[#d99b43]/24"
                        >
                          在「半字闭环」用 Loop v4 实测此碑 →
                        </button>
                      </div>
                    )}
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
                      activeTrajectoryId={activeTrajectoryId}
                      trajectories={EXEMPLAR_TRAJECTORIES}
                      onSelectTrajectory={(traj) => handleLaunchTrajectory(traj, false)}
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
                        triggerCamera(yaw, pitch === 0 ? -4 : pitch, 3.15, 1.32);
                      }}
                    />
                  ) : (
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

                        {/* Zoomed High-Sensitivity Local Resampling Crop */}
                        <SensorPreview2D
                          field={field}
                          mode={
                            selectedDamage?.kind === 'missing_surface' ||
                            selectedGlyph?.condition === 'chipped_loss'
                              ? 'validity'
                              : 'relief_local'
                          }
                          yawDeg={sensorYawDeg}
                          pitchDeg={sensorPitchDeg}
                          azimuthDeg={azimuthDeg}
                          elevationDeg={elevationDeg}
                          rect1000={
                            selectedGlyph?.bbox1000 ??
                            selectedDamage?.bbox1000 ?? [505, 305, 705, 695]
                          }
                          localContrastBoost={
                            selectedGlyph?.condition === 'weathered_shallow' ||
                            selectedGlyph?.condition === 'abraded_blank'
                          }
                          useBackPanel={useBackPanel}
                          title={
                            selectedGlyph
                              ? `局部去趋势 · ${selectedGlyph.id}`
                              : selectedDamage
                                ? `残损特写 · ${selectedDamage.id}`
                                : '风化区局部凹凸'
                          }
                          subtitle={
                            selectedGlyph?.condition === 'weathered_shallow'
                              ? '亚毫米浅刻增强'
                              : selectedGlyph?.condition === 'chipped_loss'
                                ? 'validity 缺面验证'
                                : '原面高密采样'
                          }
                        />
                      </div>

                      {/* Selected Glyph or Damage Provenance Metadata */}
                      {selectedGlyph && (
                        <div className="border border-white/10 bg-[#181d25] p-3 text-xs">
                          <div className="flex items-center justify-between gap-2">
                            <div className="flex items-baseline gap-2">
                              <span className="font-glyph text-xl font-bold text-[#f8fafc]">
                                {selectedGlyph.trueChar ?? '□'}
                              </span>
                              <span className="font-mono-tabular text-[#d99b43]">
                                {selectedGlyph.id}
                              </span>
                            </div>
                            <span className="text-[11px] text-[#94a3b8]">
                              {glyphConditionLabel(selectedGlyph)}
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
                          {selectedGlyph.condition === 'half_abraded' && (
                            <button
                              type="button"
                              onClick={() => setActiveTab('loop')}
                              className="mt-2.5 w-full border border-[#d99b43]/50 bg-[#d99b43]/15 py-1.5 text-center text-[11px] font-medium text-[#f2c376] transition-colors hover:bg-[#d99b43]/25"
                            >
                              打开「检索 → 回碑 3D 物理反证」闭环验证此半残字位
                            </button>
                          )}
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
                            {field.glyphs.filter((g) => g.trueChar).length}/16 存刻痕
                          </span>
                        </div>
                        <div className="mt-2 grid grid-cols-4 gap-1.5">
                          {[0, 1, 2, 3].map((row) =>
                            [3, 2, 1, 0].map((col) => {
                              const g = field.glyphs.find((x) => x.col === col && x.row === row)!;
                              const isSel = selectedGlyphId === g.id;
                              const subTag =
                                g.condition === 'half_abraded'
                                  ? '半残'
                                  : g.condition === 'weathered_shallow'
                                    ? '浅刻'
                                    : g.condition === 'abraded_blank'
                                      ? '磨平'
                                      : g.condition === 'chipped_loss'
                                        ? '掉块'
                                        : g.id.slice(-2);
                              return (
                                <button
                                  key={g.id}
                                  type="button"
                                  onClick={() => {
                                    setSelectedGlyphId(g.id);
                                    setSelectedDamageId(null);
                                    if (g.condition === 'chipped_loss') {
                                      setRenderMode('validity');
                                      setProfilePresetId('void');
                                      triggerCamera(14, -10, 3.15, 1.0);
                                    } else if (g.condition === 'half_abraded') {
                                      setRenderMode('relief_local');
                                      setProfilePresetId('half_abraded');
                                      triggerCamera(g.col >= 2 ? -18 : 14, -6, 3.05, 1.02);
                                    } else if (
                                      g.condition === 'weathered_shallow' ||
                                      g.condition === 'abraded_blank'
                                    ) {
                                      setRenderMode('relief_local');
                                      setProfilePresetId('weathered');
                                      triggerCamera(18, -4, 3.1, 1.32);
                                    } else {
                                      setSensorYawDeg(0);
                                      triggerCamera(0, -4, 3.35, 1.32);
                                    }
                                  }}
                                  className={`flex flex-col items-center justify-center border py-2 transition-colors ${
                                    isSel
                                      ? 'border-[#d99b43] bg-[#d99b43]/15 text-[#f8fafc]'
                                      : g.condition === 'chipped_loss'
                                        ? 'border-[#e62c96]/40 bg-[#1a1f28] text-[#f1f5f9] hover:border-[#e62c96]'
                                        : g.condition !== 'clear'
                                          ? 'border-[#5aa7e8]/35 bg-[#1a1f28] text-[#f1f5f9] hover:border-[#5aa7e8]'
                                          : 'border-white/8 bg-[#181d25] text-[#cbd5e1] hover:border-white/20'
                                  }`}
                                >
                                  <span className="font-glyph text-lg leading-none">
                                    {g.trueChar ?? '□'}
                                  </span>
                                  <span className="mt-1 font-mono-tabular text-[10px] text-[#8b96a6]">
                                    {subTag}
                                  </span>
                                </button>
                              );
                            }),
                          )}
                        </div>
                      </div>

                      {/* Independent Geometric Subtractive Damage Channels */}
                      {field.damages.length > 0 && (
                        <div className="border-t border-white/8 pt-3">
                          <div className="flex items-baseline justify-between text-xs">
                            <span className="font-semibold text-[#e6eaf0]">独立减材残损几何通道</span>
                            <span className="text-[11px] text-[#8b96a6]">缺面 · 裂纹 · 剥落分离</span>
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
