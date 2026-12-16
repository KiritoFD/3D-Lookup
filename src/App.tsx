import { useEffect, useMemo, useState, type ReactNode } from 'react';
import {
  BookOpen,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  ChevronUp,
  Cpu,
  Landmark,
  PanelRightClose,
  PanelRightOpen,
  Pause,
  Play,
  Sun,
} from 'lucide-react';
import { ActiveAgentView } from './components/ActiveAgentView';
import type { ActiveTrajectory, ActiveTrajectoryStep } from './engine/activeTrajectories';
import { searchClientCorpusLocal } from './engine/clientCorpus';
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

const SCENARIO_ORDER: ScenarioId[] = [
  'severe_compound_damage',
  'half_abraded_loop',
  'weathered_damaged',
  'abraded_loss_control',
  'yuanmi_open_mesh',
];

const RENDER_MODES: { id: RenderMode; label: string }[] = [
  { id: 'raking_light', label: '低角度侧光' },
  { id: 'relief_local', label: '局部浮雕' },
  { id: 'height_layered', label: '深度分层' },
  { id: 'validity', label: '有效面域' },
  { id: 'rubbing', label: '虚拟拓片' },
  { id: 'normal_rgb', label: '表面法线' },
  { id: 'neutral', label: '石面原色' },
];

const RENDER_MODE_LABEL: Record<RenderMode, string> = {
  raking_light: '低角度侧光',
  relief_local: '局部浮雕',
  height_layered: '深度分层',
  validity: '有效面域',
  rubbing: '虚拟拓片',
  normal_rgb: '表面法线',
  neutral: '石面原色',
};

const CAMERA_PRESETS: { id: string; label: string; yaw: number; pitch: number; dist: number; y: number }[] = [
  { id: 'front', label: '正面 0°', yaw: 0, pitch: -2, dist: 4.85, y: 1.24 },
  { id: 'flank_pos', label: '右侧弧 +28°', yaw: 28, pitch: -2, dist: 4.2, y: 1.24 },
  { id: 'flank_neg', label: '左侧弧 −28°', yaw: -28, pitch: -2, dist: 4.2, y: 1.24 },
  { id: 'back', label: '背面 180°', yaw: 180, pitch: -2, dist: 4.85, y: 1.24 },
  { id: 'overview', label: '斜轴全貌', yaw: 18, pitch: 8, dist: 5.05, y: 1.24 },
];

const PROFILE_PRESETS: { id: string; label: string; line: [[number, number], [number, number]] }[] = [
  { id: 'crack', label: '斜穿主裂纹', line: [[180, 480], [450, 480]] },
  { id: 'spall', label: '阶梯起皮剥落', line: [[305, 595], [640, 595]] },
  { id: 'void', label: '崩角缺面崖壁', line: [[660, 825], [965, 825]] },
  { id: 'half_abraded', label: '半字磨蚀槽位', line: [[88, 812], [262, 812]] },
  { id: 'weathered', label: '风化浅刻区', line: [[500, 405], [705, 405]] },
];

/**
 * Highlight every query character that appears in a retrieved snippet.
 * The query may contain spaces or non-contiguous anchors, so match per character.
 */
function highlightSnippet(snippet: string, query: string): ReactNode {
  const chars = Array.from(new Set(Array.from(query).filter((ch) => /\p{L}|\p{N}/u.test(ch))));
  if (chars.length === 0) return snippet;
  const pattern = new RegExp(`(${chars.map((ch) => ch.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|')})`, 'gu');
  return snippet.split(pattern).map((part, i) =>
    chars.includes(part) ? (
      <mark key={i} className="rounded bg-[#e9c080]/35 px-0.5 text-[#ffe6b0] ring-1 ring-[#e9c080]/60">
        {part}
      </mark>
    ) : (
      <span key={i}>{part}</span>
    ),
  );
}

export default function App() {
  const [activeTab, setActiveTab] = useState<WorkspaceTab>('active_agent');
  const [scenarioId, setScenarioId] = useState<ScenarioId>('severe_compound_damage');
  const [engineVersion, setEngineVersion] = useState<AgentEngineVersion>('optimized');

  const [renderMode, setRenderMode] = useState<RenderMode>('raking_light');
  const [azimuthDeg, setAzimuthDeg] = useState<number>(36);
  const [elevationDeg, setElevationDeg] = useState<number>(18);
  const [sensorYawDeg, setSensorYawDeg] = useState<number>(0);
  const [sensorPitchDeg, setSensorPitchDeg] = useState<number>(0);
  const [useBackPanel, setUseBackPanel] = useState<boolean>(false);

  const [showFrustum, setShowFrustum] = useState<boolean>(false);
  const [dockOpen, setDockOpen] = useState<boolean>(true);
  const [drawerOpen, setDrawerOpen] = useState<boolean>(true);

  const [selectedGlyphId, setSelectedGlyphId] = useState<string | null>(null);
  const [selectedDamageId, setSelectedDamageId] = useState<string | null>(null);
  const [profilePresetId, setProfilePresetId] = useState<string>('crack');
  const [cameraPreset, setCameraPreset] = useState<CameraPresetTarget | null>(null);

  const [activeBenchmarkSpec, setActiveBenchmarkSpec] = useState<CalibratedSpecimenSpec | null>(null);
  const [specimenGroupFilter, setSpecimenGroupFilter] = useState<
    'all' | 'tier1' | 'qin_han' | 'wei_jin' | 'tang' | 'track6'
  >('all');
  const [activeTrajectoryId, setActiveTrajectoryId] = useState<string | null>(null);
  const [directorStepIdx, setDirectorStepIdx] = useState<number>(0);
  const [isPlayingDirector, setIsPlayingDirector] = useState<boolean>(false);
  const [isPlayingActive, setIsPlayingActive] = useState<boolean>(false);
  const [activeContext, setActiveContext] = useState<{
    trajectory: ActiveTrajectory;
    step: ActiveTrajectoryStep;
  } | null>(null);
  const [modelStatus, setModelStatus] = useState<'checking' | 'online' | 'offline'>('checking');
  const [corpusQuery, setCorpusQuery] = useState('');
  const [corpusHits, setCorpusHits] = useState<ReturnType<typeof searchClientCorpusLocal>['documents']>([]);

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

  const triggerCamera = (yawDeg: number, pitchDeg: number, distance = 3.55, targetY = 1.32) => {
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
      setAzimuthDeg(36);
      setElevationDeg(18);
    }

    triggerCamera(
      step.cameraYaw,
      step.cameraPitch === 0 ? -4 : step.cameraPitch,
      step.focusRect ? 3.1 : 3.65,
      1.32,
    );
  };

  useEffect(() => {
    let active = true;
    const checkModel = () => {
      fetch('/api/model/status')
        .then((response) => (response.ok ? response.json() : null))
        .then((status) => {
          if (active) setModelStatus(status?.connected ? 'online' : 'offline');
        })
        .catch(() => {
          if (active) setModelStatus('offline');
        });
    };
    checkModel();
    const timer = window.setInterval(checkModel, 30000);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, []);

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

  // Playback drives the literature search box: only when a search_text step is
  // active do we fill its query and run the live local engine. The last result
  // stays visible afterwards so the loop's "查" phase remains readable.
  useEffect(() => {
    const step = activeContext?.step;
    if (step?.tool !== 'search_text') return;
    const q = String((step.args as { query?: unknown })?.query ?? '').trim();
    setCorpusQuery(q);
    if (q) setCorpusHits(searchClientCorpusLocal(q, 5).documents);
    // Playback drives the box when a search step becomes current.
  }, [activeContext?.step]);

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
    setAzimuthDeg(36);
    setElevationDeg(18);
    if (nextId === 'severe_compound_damage') {
      setSelectedGlyphId(null);
      setSelectedDamageId(null);
      setRenderMode('raking_light');
      setProfilePresetId('crack');
      triggerCamera(14, -2, 4.88, 1.24);
    } else if (nextId === 'yuanmi_open_mesh') {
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
      setSelectedGlyphId(scenarioId === 'half_abraded_loop' ? 'g_00016' : null);
      setSelectedDamageId(null);
      return;
    }
    setSelectedGlyphId(spec.targetGlyphId);
    setSelectedDamageId(null);
    setUseBackPanel(false);
    setSensorYawDeg(0);
    setSensorPitchDeg(0);
    setAzimuthDeg(36);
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
    if (activeTab === 'active_agent') {
      setIsPlayingActive((v) => !v);
      return;
    }
    if (activeTab === 'director') {
      setIsPlayingDirector((v) => !v);
      return;
    }
    setActiveTab('active_agent');
    setIsPlayingActive(true);
  };

  const focusRect: [number, number, number, number] | undefined =
    activeTab === 'director'
      ? directorSteps[directorStepIdx]?.focusRect
      : activeTab === 'active_view'
        ? [505, 305, 705, 695]
        : selectedGlyph?.bbox1000 ?? selectedDamage?.bbox1000;

  const glyphConditionLabel = (g: GlyphSlot): string => {
    if (g.condition === 'half_abraded') {
      return g.visibleHint ?? (g.halfAbrasion === 'right_half' ? '半字磨蚀 · 右半磨平' : '半字磨蚀 · 下半剥落');
    }
    if (g.condition === 'weathered_shallow') return `风化浅刻 · 残深 ${g.carveDepthMm.toFixed(2)}mm`;
    if (g.condition === 'abraded_blank') return '重度磨平 · 凹深 0.00mm · 保持弃答';
    if (g.condition === 'chipped_loss') return '石块崩落缺面 · 保持弃答';
    return `清晰刻痕 · 凹深 ${g.carveDepthMm.toFixed(2)}mm`;
  };

  const defaultDetailRect: [number, number, number, number] =
    scenarioId === 'severe_compound_damage' ? [185, 165, 575, 645] : [505, 305, 705, 695];

  return (
    <div className="flex h-screen w-screen flex-col overflow-hidden bg-[#11100f] text-[#ece7de]">
      {/* 3-Zone Archival Studio Top Bar */}
      <header className="relative z-20 flex h-[60px] shrink-0 items-center justify-between gap-4 border-b border-[#c8924a]/18 bg-gradient-to-r from-[#1d1914] via-[#151311] to-[#11100f] px-5 shadow-[0_8px_28px_rgba(0,0,0,0.28)]">
        <a
          href="#top"
          onClick={(e) => {
            e.preventDefault();
            setActiveTab('active_agent');
          }}
          className="flex items-center gap-3 whitespace-nowrap shrink-0"
        >
          <span className="grid h-8 w-8 place-items-center rounded-xl border border-[#c8924a]/30 bg-[#c8924a]/12 text-[#e9c080] shadow-[inset_0_1px_0_rgba(255,255,255,0.08)]">
            <Landmark className="h-[17px] w-[17px]" strokeWidth={1.8} />
          </span>
          <span className="flex flex-col gap-0.5">
            <span className="font-display text-[14.5px] font-bold leading-none tracking-tight text-[#f4efe6]">
              Stele3D
            </span>
            <span className="hidden text-[10px] tracking-[0.08em] text-[#8f877b] md:inline">
              石刻三维取证与 Agent Loop 工作台
            </span>
          </span>
        </a>

        <nav className="flex items-center gap-1 overflow-x-auto rounded-xl border border-[#ece7de]/10 bg-black/25 p-1 text-[12.5px] font-medium">
          {(
            [
              { id: 'active_agent', label: '轨迹回放' },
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
                className={`rounded-lg px-3 py-1.5 transition-all duration-200 whitespace-nowrap shrink-0 ${
                  active
                    ? 'bg-[#c8924a]/20 text-[#f4efe6] shadow-[inset_0_0_0_1px_rgba(200,146,74,0.3)]'
                    : 'text-[#9b9387] hover:bg-white/[0.04] hover:text-[#ece7de]'
                }`}
              >
                {item.label}
              </button>
            );
          })}
        </nav>

        <div className="flex items-center gap-3 shrink-0">
          <div
            title={modelStatus === 'online' ? '本地 OpenAI-compatible 模型 API 已连接' : '通过 deploy/3090/connect-tunnel.sh 建立 SSH 隧道'}
            className="hidden items-center gap-2 rounded-full border border-[#ece7de]/10 bg-black/20 px-3 py-2 text-[11px] xl:flex"
          >
            <span className={`relative flex h-2 w-2 rounded-full ${modelStatus === 'online' ? 'bg-[#75c99a] shadow-[0_0_10px_rgba(117,201,154,0.6)]' : modelStatus === 'checking' ? 'bg-[#c8924a]' : 'bg-[#766f65]'}`} />
            <Cpu className="h-3.5 w-3.5 text-[#c8924a]" />
            <span className="text-[#b8afa2]">Qwen API</span>
            <span className={modelStatus === 'online' ? 'font-medium text-[#9adab4]' : 'text-[#81796e]'}>
              {modelStatus === 'online' ? '已连接' : modelStatus === 'checking' ? '检测中' : '未连接'}
            </span>
          </div>
          <button
            type="button"
            onClick={handleStartLiveDemo}
            className="inline-flex items-center gap-2 rounded-xl border border-[#e9c080]/30 bg-gradient-to-b from-[#d9aa66] to-[#bd8640] px-4 py-2 text-xs font-semibold text-[#191510] shadow-[0_5px_18px_rgba(200,146,74,0.16)] transition-all hover:-translate-y-px hover:from-[#e5b977] hover:to-[#cb9550] hover:shadow-[0_7px_22px_rgba(200,146,74,0.24)] whitespace-nowrap shrink-0"
          >
            {(activeTab === 'active_agent' ? isPlayingActive : isPlayingDirector) ? (
              <Pause className="h-3.5 w-3.5" />
            ) : (
              <Play className="h-3.5 w-3.5 fill-current" />
            )}
            <span>
              {(activeTab === 'active_agent' ? isPlayingActive : isPlayingDirector) ? '暂停播放' : '播放轨迹'}
            </span>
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
        ) : activeTab === 'active_agent' ? (
          <div className="flex min-h-0 w-full flex-1 flex-col md:flex-row">
            {/* LEFT HALF (50%): 3D Stele + Bottom-Right Literature Search Results with Alternating Loop Highlight */}
            {(() => {
              const tool = activeContext?.step?.tool ?? '';
              const isSearching = tool === 'search_text';
              const isSteleActive = Boolean(tool) && !isSearching && tool !== 'finish';
              // Show only results produced by an explicit/live search. Trajectory
              // metadata must not pre-fill the list before the "查" step happens.
              const displayDocs = corpusHits;

              const runCorpusSearch = () => {
                const query = corpusQuery.trim();
                if (!query) {
                  setCorpusHits([]);
                  return;
                }
                setCorpusHits(searchClientCorpusLocal(query, 5).documents);
              };

              return (
                <div
                  className={`relative h-[42vh] w-full shrink-0 border-b border-[#ece7de]/10 bg-[#0d0c0b] transition-all duration-300 md:h-auto md:w-1/2 md:border-r md:border-b-0 ${
                    isSteleActive
                      ? 'ring-2 ring-inset ring-[#c8924a]/70 shadow-[inset_0_0_48px_rgba(200,146,74,0.18)]'
                      : ''
                  }`}
                >
                  <div className={`h-full w-full transition-opacity duration-300 ${isSearching ? 'opacity-55' : 'opacity-100'}`}>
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
                  </div>

                  {/* Top-Left Stele Info + Live Agent Focus Badge */}
                  <div className="pointer-events-none absolute top-3.5 left-3.5 right-3.5 z-10 flex items-start justify-between gap-2">
                    <div className="rounded-xl border border-[#ece7de]/12 bg-[#141210]/85 px-3 py-2 backdrop-blur-md">
                      <div className="text-[12px] font-semibold text-[#f4efe6]">{field.scenario.shortName}</div>
                      <div className="mt-0.5 font-mono-tabular text-[10px] text-[#9b9387]">
                        {field.scenario.meshFaces.toLocaleString()} 面 · {RENDER_MODE_LABEL[renderMode]}
                      </div>
                    </div>

                    {isSteleActive && (
                      <div className="inline-flex items-center gap-1.5 rounded-full border border-[#c8924a]/55 bg-[#1a1510]/90 px-3 py-1.5 text-[10.5px] font-medium text-[#f0cb90] shadow-[0_0_18px_rgba(200,146,74,0.28)] backdrop-blur-md">
                        <span className="h-2 w-2 animate-pulse rounded-full bg-[#e9c080]" />
                        <span>Agent 正在观察 / 量测三维碑刻</span>
                      </div>
                    )}
                  </div>

                  {/* Bottom-Left Compact Render Mode & Camera Controls */}
                  <div className="absolute bottom-3.5 left-3.5 z-10 max-w-[260px] rounded-2xl border border-[#ece7de]/12 bg-[#141210]/88 p-2 backdrop-blur-md shadow-xl">
                    <div className="flex flex-wrap gap-1">
                      {RENDER_MODES.slice(0, 5).map((m) => (
                        <button
                          key={m.id}
                          type="button"
                          onClick={() => setRenderMode(m.id)}
                          className={`rounded-lg px-2 py-1 text-[10px] font-medium transition-colors ${
                            renderMode === m.id
                              ? 'bg-[#c8924a] text-[#141210]'
                              : 'bg-white/[0.04] text-[#c3b9aa] hover:bg-white/[0.08]'
                          }`}
                        >
                          {m.label}
                        </button>
                      ))}
                    </div>
                    <div className="mt-1.5 flex items-center gap-1 border-t border-[#ece7de]/10 pt-1.5">
                      {CAMERA_PRESETS.slice(0, 4).map((cp) => (
                        <button
                          key={cp.id}
                          type="button"
                          onClick={() => {
                            const back = cp.id === 'back';
                            setUseBackPanel(back);
                            setSensorYawDeg(back ? 0 : cp.yaw);
                            setSensorPitchDeg(0);
                            triggerCamera(cp.yaw, cp.pitch, cp.dist, cp.y);
                          }}
                          className="flex-1 rounded-md border border-[#ece7de]/10 bg-black/30 py-1 text-[9.5px] text-[#b8afa2] transition-colors hover:border-[#c8924a]/40 hover:text-[#f4efe6]"
                        >
                          {cp.label.replace(/\s.*/, '')}
                        </button>
                      ))}
                    </div>
                  </div>

                  {/* Bottom-Right of Left Half: Literature Search Results (Alternating Highlight) */}
                  <div
                    className={`absolute right-3.5 bottom-3.5 z-10 w-[300px] max-w-[48%] rounded-2xl border p-3 backdrop-blur-md transition-all duration-300 ${
                      isSearching
                        ? 'border-[#6da4cc]/85 bg-[#101820]/96 ring-2 ring-[#6da4cc]/55 shadow-[0_0_32px_rgba(109,164,204,0.38)]'
                        : isSteleActive
                          ? 'border-[#8fb8d8]/20 bg-[#121518]/78 opacity-80 shadow-xl'
                          : 'border-[#8fb8d8]/28 bg-[#121518]/92 shadow-2xl'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2 border-b border-[#ece7de]/10 pb-2">
                      <span className="flex items-center gap-1.5 text-[11px] font-semibold text-[#9ec8e6]">
                        {isSearching && <span className="h-2 w-2 animate-pulse rounded-full bg-[#8fb8d8]" />}
                        <BookOpen className="h-3.5 w-3.5" />
                        {isSearching ? '正在检索文献…' : '文献搜索结果'}
                      </span>
                      <span className="rounded-full bg-[#8fb8d8]/15 px-1.5 py-[0.5px] font-mono-tabular text-[9.5px] text-[#b7d4e8]">
                        {corpusHits.length > 0
                          ? `检索命中 ${corpusHits.length}`
                          : isSearching ? '正在检索…' : '尚未检索'}
                      </span>
                    </div>
                    <div className="mt-2 flex items-center gap-1">
                      <input
                        value={corpusQuery}
                        onChange={(e) => setCorpusQuery(e.target.value)}
                        onKeyDown={(e) => e.key === 'Enter' && runCorpusSearch()}
                        placeholder="检索本地文库，如 永和九年"
                        className="h-7 min-w-0 flex-1 rounded-lg border border-[#8fb8d8]/25 bg-black/45 px-2 text-[10px] text-[#d8e9f5] outline-none placeholder:text-[#66707a] focus:border-[#8fb8d8]/70"
                      />
                      <button
                        type="button"
                        onClick={runCorpusSearch}
                        className="h-7 shrink-0 rounded-lg border border-[#6da4cc]/45 bg-[#6da4cc]/16 px-2 text-[10px] font-medium text-[#b7d4e8] hover:bg-[#6da4cc]/28"
                      >
                        检索
                      </button>
                      {corpusHits.length > 0 && (
                        <button
                          type="button"
                          onClick={() => { setCorpusHits([]); setCorpusQuery(''); }}
                          className="h-7 shrink-0 rounded-lg px-1 text-[10px] text-[#8f877b] hover:text-[#ece7de]"
                        >
                          清除
                        </button>
                      )}
                    </div>
                    <div className="mt-2 max-h-[185px] space-y-1.5 overflow-y-auto pr-0.5">
                      {displayDocs.length > 0 ? (
                        displayDocs.map((doc) => (
                          <div
                            key={doc.id}
                            className="rounded-xl border border-[#8fb8d8]/20 bg-black/35 px-2.5 py-2 text-[10px]"
                          >
                            <div className="flex items-baseline justify-between gap-1.5">
                              <span className="truncate font-semibold text-[#d8e9f5]">
                                {doc.title || doc.id}
                              </span>
                              {'score' in doc && doc.score != null && (
                                <span className="shrink-0 font-mono-tabular text-[9px] text-[#8fb8d8]">
                                  {Number(doc.score).toFixed(2)}
                                </span>
                              )}
                            </div>
                            {doc.edition && (
                              <div className="mt-0.5 truncate text-[9px] text-[#8f877b]">{doc.edition}</div>
                            )}
                            {doc.snippet && (
                              <p className="mt-1 line-clamp-2 leading-relaxed text-[#b7d4e8]/90">
                                {highlightSnippet(doc.snippet ?? '', corpusQuery)}
                              </p>
                            )}
                          </div>
                        ))
                      ) : (
                        <div className="py-4 text-center text-[10px] leading-relaxed text-[#7f8a94]">
                          当前步骤尚未检索文献
                          <br />
                          <span className="text-[9px] text-[#66707a]">
                            播放到「检索文献」步骤，或在上方输入关键词检索
                          </span>
                        </div>
                      )}
                    </div>
                  </div>
                </div>
              );
            })()}

            {/* RIGHT HALF (50%): Agent Trajectory (Top = Step Detail | Bottom = Loop + All Steps) */}
            <div className="min-h-0 w-full flex-1 md:w-1/2">
              <ActiveAgentView
                isPlaying={isPlayingActive}
                onTogglePlay={(next) => setIsPlayingActive((v) => next ?? !v)}
                onStepContextChange={setActiveContext}
              />
            </div>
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
            <div className="relative flex-1 min-w-0 bg-[#11100f]">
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
                <div className="text-sm font-semibold text-[#f4efe6]">{field.scenario.name}</div>
                <div className="mt-0.5 font-mono-tabular text-xs text-[#a59d90]">
                  {field.scenario.meshFaces.toLocaleString()} 三角面 · 单位 {field.scenario.unitLabel} ·{' '}
                  {sensorYawDeg === 0 ? '正射 0°' : `法向角 ${sensorYawDeg > 0 ? `+${sensorYawDeg}` : sensorYawDeg}°`}
                </div>
              </div>

              {/* Top-Right Compact Drawer Toggle */}
              <div className="absolute top-4 right-4 z-10">
                <button
                  type="button"
                  onClick={() => setDrawerOpen((v) => !v)}
                  className="inline-flex items-center gap-1.5 border border-[#ece7de]/14 bg-[#181614]/95 px-3 py-1.5 text-xs font-medium text-[#d5cec2] transition-colors hover:text-[#f4efe6] whitespace-nowrap"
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
                  className="pointer-events-auto inline-flex items-center gap-1.5 border border-b-0 border-[#ece7de]/14 bg-[#181614]/95 px-3 py-1 text-[11px] font-medium text-[#a59d90] transition-colors hover:text-[#f0ebe2] whitespace-nowrap"
                >
                  {dockOpen ? <ChevronDown className="h-3 w-3" /> : <ChevronUp className="h-3 w-3" />}
                  <span>{dockOpen ? '收起控制栏 (H)' : '展开控制栏 (H)'}</span>
                </button>

                {dockOpen && (
                  <div className="pointer-events-auto w-full max-w-[900px] border border-[#ece7de]/14 bg-[#181614]/95 px-4 py-3">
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
                                ? 'bg-[#c8924a] text-[#141210]'
                                : 'bg-[#211e1b] text-[#d5cec2] hover:bg-[#2c2824]'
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
                              ? 'border-[#5ea680]/45 bg-[#5ea680]/14 text-[#b7e2ca]'
                              : 'border-[#ece7de]/12 bg-transparent text-[#8f877b] hover:text-[#ece7de]'
                          }`}
                        >
                          采样视锥
                        </button>
                      </div>
                    </div>

                    {/* Row 2: Camera Presets + Raking Light Sliders */}
                    <div className="mt-2.5 flex flex-wrap items-center justify-between gap-4 border-t border-[#ece7de]/10 pt-2.5">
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
                            className="border border-[#ece7de]/12 bg-[#201d1a] px-2.5 py-1 text-[11px] font-medium text-[#d5cec2] transition-colors hover:border-[#ece7de]/24 hover:text-[#f4efe6] whitespace-nowrap"
                          >
                            {cp.label}
                          </button>
                        ))}
                      </div>

                      <div className="flex items-center gap-4 text-[11px] text-[#a59d90]">
                        <label className="flex items-center gap-2 whitespace-nowrap">
                          <Sun className="h-3.5 w-3.5 text-[#c8924a]" />
                          <span>侧光方位</span>
                          <input
                            type="range"
                            min={-90}
                            max={90}
                            value={azimuthDeg}
                            onChange={(e) => setAzimuthDeg(Number(e.target.value))}
                            className="w-20 accent-[#c8924a]"
                          />
                          <span className="font-mono-tabular w-8 text-right text-[#ece7de]">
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
                            className="w-20 accent-[#c8924a]"
                          />
                          <span className="font-mono-tabular w-8 text-right text-[#ece7de]">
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
              <aside className="flex w-[390px] shrink-0 flex-col border-l border-[#ece7de]/10 bg-[#171513] xl:w-[420px]">
                {/* Scenario & 36-Stele Museum Library Selector Strip */}
                <div className="border-b border-[#ece7de]/10 p-3.5">
                  <div className="flex items-center justify-between gap-2 text-[11px] font-medium text-[#9b9387]">
                    <span>碑刻查验样本（{SCENARIO_ORDER.length} 通）</span>
                    {activeBenchmarkSpec && (
                      <button
                        type="button"
                        onClick={() => handleSelectBenchmarkSpecimen(null, false)}
                        className="font-mono-tabular text-[#e9c080] hover:underline"
                      >
                        返回主样本
                      </button>
                    )}
                  </div>
                  <div className="mt-1.5 grid grid-cols-2 gap-1 border border-[#ece7de]/10 bg-[#11100f] p-1">
                    {SCENARIO_ORDER.map((id, idx) => {
                      const sc = STELE_SCENARIOS[id];
                      const active = !activeBenchmarkSpec && scenarioId === id;
                      return (
                        <button
                          key={id}
                          type="button"
                          onClick={() => handleChangeScenario(id)}
                          className={`px-2 py-1.5 text-xs font-medium transition-colors whitespace-nowrap truncate ${
                            idx === 0 ? 'col-span-2 text-left flex items-center justify-between px-2.5' : ''
                          } ${
                            active
                              ? 'bg-[#28241f] text-[#f4efe6]'
                              : 'text-[#9b9387] hover:text-[#ece7de]'
                          }`}
                        >
                          <span className="truncate">{sc.shortName}</span>
                          {idx === 0 && (
                            <span className="font-mono-tabular text-[10px] text-[#c8924a] shrink-0">
                              崩角 · 裂网 · 起皮 · 淋蚀
                            </span>
                          )}
                        </button>
                      );
                    })}
                  </div>

                  {/* 36 Historical Steles Picker (S01-S36) */}
                  <div className="mt-3 border-t border-[#ece7de]/10 pt-3">
                    <div className="flex items-center justify-between gap-2 text-[11px] font-medium text-[#d8a762]">
                      <span>历代馆藏碑刻标本库（36 通）</span>
                      <span className="font-mono-tabular text-[10px] text-[#9b9387]">
                        {activeBenchmarkSpec ? `${activeBenchmarkSpec.id} 已载入` : '按朝代筛选'}
                      </span>
                    </div>

                    <div className="mt-1.5 flex flex-wrap gap-1">
                      {(
                        [
                          { id: 'all', label: '全部 36' },
                          { id: 'tier1', label: '实扫网格' },
                          { id: 'qin_han', label: '秦汉' },
                          { id: 'wei_jin', label: '魏晋南朝' },
                          { id: 'tang', label: '隋唐' },
                          { id: 'track6', label: '跨碑重归因' },
                        ] as const
                      ).map((tab) => (
                        <button
                          key={tab.id}
                          type="button"
                          onClick={() => setSpecimenGroupFilter(tab.id)}
                          className={`border px-1.5 py-0.5 text-[10px] font-medium transition-colors whitespace-nowrap ${
                            specimenGroupFilter === tab.id
                              ? 'border-[#c8924a]/60 bg-[#c8924a]/16 text-[#f0cb90]'
                              : 'border-[#ece7de]/10 bg-[#11100f] text-[#9b9387] hover:text-[#ece7de]'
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
                        className="flex h-8 w-7 shrink-0 items-center justify-center border border-[#ece7de]/14 bg-[#11100f] text-[#d5cec2] transition-colors hover:border-[#c8924a]/60 hover:text-[#f0cb90]"
                      >
                        <ChevronLeft className="h-3.5 w-3.5" />
                      </button>
                      <select
                        value={activeBenchmarkSpec?.id ?? ''}
                        onChange={(e) => {
                          const found = CALIBRATED_SPECIMENS_36.find((s) => s.id === e.target.value);
                          if (found) handleSelectBenchmarkSpecimen(found, false);
                        }}
                        className="h-8 min-w-0 flex-1 border border-[#ece7de]/14 bg-[#11100f] px-2 text-xs text-[#f0ebe2] focus:border-[#c8924a] focus:outline-none"
                      >
                        <option value="" disabled>
                          选择 36 通馆藏标定碑刻（当前为主样本）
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
                        className="flex h-8 w-7 shrink-0 items-center justify-center border border-[#ece7de]/14 bg-[#11100f] text-[#d5cec2] transition-colors hover:border-[#c8924a]/60 hover:text-[#f0cb90]"
                      >
                        <ChevronRight className="h-3.5 w-3.5" />
                      </button>
                    </div>

                    {activeBenchmarkSpec && (
                      <div className="mt-2 border border-[#c8924a]/30 bg-[#141210] p-2.5 text-[11px]">
                        <div className="flex items-center justify-between gap-2">
                          <span className="font-medium text-[#e9c080] truncate">
                            {activeBenchmarkSpec.provenance.museumOrSite}
                          </span>
                          <span className="shrink-0 font-mono-tabular text-[10px] text-[#7ec7a0]">
                            {activeBenchmarkSpec.provenance.gtTier === 'tier1_real_3d_scan_locked'
                              ? '实扫网格锁定'
                              : '善本拓本标定'}
                          </span>
                        </div>
                        <div className="mt-0.5 text-[10px] text-[#9b9387]">
                          {activeBenchmarkSpec.provenance.carvingYear} · {activeBenchmarkSpec.dynastyStyle}
                        </div>
                        <button
                          type="button"
                          onClick={() => setActiveTab('loop')}
                          className="mt-2 w-full border border-[#c8924a]/45 bg-[#c8924a]/14 py-1 text-center text-[11px] font-medium text-[#f0cb90] transition-colors hover:bg-[#c8924a]/24"
                        >
                          在半字闭环中核验此碑 →
                        </button>
                      </div>
                    )}
                  </div>

                  <p className="mt-2 text-[11px] leading-relaxed text-[#a59d90]">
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
                          title={useBackPanel ? '背面重采样视图' : '原网格重采样视图'}
                          subtitle={RENDER_MODE_LABEL[renderMode]}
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
                            selectedDamage?.bbox1000 ??
                            defaultDetailRect
                          }
                          localContrastBoost={
                            selectedGlyph?.condition === 'weathered_shallow' ||
                            selectedGlyph?.condition === 'abraded_blank' ||
                            scenarioId === 'severe_compound_damage'
                          }
                          useBackPanel={useBackPanel}
                          title={
                            selectedGlyph
                              ? `局部浮雕 · ${selectedGlyph.id}`
                              : selectedDamage
                                ? `残损局部 · ${selectedDamage.id}`
                                : '复合残损局部浮雕'
                          }
                          subtitle={
                            selectedGlyph?.condition === 'weathered_shallow'
                              ? '浅刻增强'
                              : selectedGlyph?.condition === 'chipped_loss'
                                ? '缺面验证'
                                : '原面高密采样'
                          }
                        />
                      </div>

                      {/* Selected Glyph or Damage Provenance Metadata */}
                      {selectedGlyph && (
                        <div className="border border-[#ece7de]/12 bg-[#1c1a17] p-3 text-xs">
                          <div className="flex items-center justify-between gap-2">
                            <div className="flex items-baseline gap-2">
                              <span className="font-glyph text-xl font-bold text-[#f4efe6]">
                                {selectedGlyph.trueChar ?? '□'}
                              </span>
                              <span className="font-mono-tabular text-[#c8924a]">
                                {selectedGlyph.id}
                              </span>
                            </div>
                            <span className="text-[11px] text-[#a59d90]">
                              {glyphConditionLabel(selectedGlyph)}
                            </span>
                          </div>
                          <div className="mt-2 grid grid-cols-2 gap-y-1 font-mono-tabular text-[11px] text-[#9b9387]">
                            <span>框选坐标: [{selectedGlyph.bbox1000.join(', ')}]</span>
                            <span className="text-right">
                              面片数: {selectedGlyph.faceCount.toLocaleString()}
                            </span>
                            <span>示例面片: #{selectedGlyph.sampleFaceId}</span>
                            <span className="text-right">
                              重心: ({selectedGlyph.barycentric[0]}, {selectedGlyph.barycentric[1]})
                            </span>
                          </div>
                          {selectedGlyph.condition === 'half_abraded' && (
                            <button
                              type="button"
                              onClick={() => setActiveTab('loop')}
                              className="mt-2.5 w-full border border-[#c8924a]/45 bg-[#c8924a]/14 py-1.5 text-center text-[11px] font-medium text-[#f0cb90] transition-colors hover:bg-[#c8924a]/24"
                            >
                              在「半字闭环」回碑核验此半残字位
                            </button>
                          )}
                        </div>
                      )}

                      {selectedDamage && (
                        <div className="border border-[#ece7de]/12 bg-[#1c1a17] p-3 text-xs">
                          <div className="flex items-center justify-between gap-2">
                            <span className="font-medium text-[#f0ebe2]">
                              {selectedDamage.label} ({selectedDamage.id})
                            </span>
                            <span className="font-mono-tabular text-[11px] text-[#7ec7a0] shrink-0">
                              IoU {selectedDamage.iouBaseline.toFixed(2)} → {selectedDamage.iouOptimized.toFixed(2)}
                            </span>
                          </div>
                          <p className="mt-1.5 text-[11px] leading-relaxed text-[#a59d90]">
                            {selectedDamage.note}
                          </p>
                        </div>
                      )}

                      {/* 4x4 Inscription Grid Ledger (Vertical Right-to-Left) */}
                      <div>
                        <div className="flex items-baseline justify-between text-xs">
                          <span className="font-medium text-[#ece7de]">
                            碑文字位账本（竖排右起）
                          </span>
                          <span className="font-mono-tabular text-[11px] text-[#9b9387]">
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
                                        ? '崩缺'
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
                                      ? 'border-[#c8924a] bg-[#c8924a]/16 text-[#f4efe6]'
                                      : g.condition === 'chipped_loss'
                                        ? 'border-[#c96256]/40 bg-[#1d1816] text-[#ece7de] hover:border-[#c96256]'
                                        : g.condition !== 'clear'
                                          ? 'border-[#6b9ac0]/35 bg-[#1c1a17] text-[#ece7de] hover:border-[#6b9ac0]'
                                          : 'border-[#ece7de]/10 bg-[#1b1916] text-[#d5cec2] hover:border-[#ece7de]/22'
                                  }`}
                                >
                                  <span className="font-glyph text-lg leading-none">
                                    {g.trueChar ?? '□'}
                                  </span>
                                  <span className="mt-1 font-mono-tabular text-[10px] text-[#9b9387]">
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
                        <div className="border-t border-[#ece7de]/10 pt-3">
                          <div className="flex items-baseline justify-between text-xs">
                            <span className="font-medium text-[#ece7de]">减材残损几何通道</span>
                            <span className="text-[11px] text-[#9b9387]">
                              共 {field.damages.length} 处独立实例
                            </span>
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
                                      ? 'border-[#c8924a] bg-[#c8924a]/14 text-[#f4efe6]'
                                      : 'border-[#ece7de]/10 bg-[#1b1916] text-[#d5cec2] hover:border-[#ece7de]/22'
                                  }`}
                                >
                                  <div className="min-w-0 pr-2">
                                    <div className="font-medium truncate">{d.label}</div>
                                    <div className="font-mono-tabular text-[10px] text-[#8f877b] truncate">
                                      {d.channel}
                                    </div>
                                  </div>
                                  <div className="text-right font-mono-tabular text-[11px] shrink-0">
                                    <div className="text-[#7ec7a0]">
                                      IoU {d.iouOptimized.toFixed(2)}
                                    </div>
                                    <div className="text-[10px] text-[#847c70]">
                                      {d.detectedBaseline ? '基线已检' : '独立通道检出'}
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
                                  ? 'bg-[#28241f] text-[#9fc2df]'
                                  : 'bg-[#1b1916] text-[#9b9387] hover:text-[#ece7de]'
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
