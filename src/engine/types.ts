export type RenderMode =
  | 'neutral'
  | 'raking_light'
  | 'relief_local'
  | 'height_layered'
  | 'validity'
  | 'rubbing'
  | 'normal_rgb';

export type PanelId = 'front' | 'back' | 'left' | 'right' | 'top' | 'bottom';

export type ScenarioId = 'curved_occluded' | 'erased_control' | 'yuanmi_open_mesh';

export type AgentEngineVersion = 'optimized' | 'baseline';

export type WorkspaceTab = 'inspect' | 'director' | 'active_view' | 'benchmarks';

export interface BBox1000 {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

export interface GlyphSlot {
  id: string;
  col: number; // 0..3 from right to left
  row: number; // 0..3 from top to bottom
  trueChar: string | null; // null in erased_control behind cover
  bbox1000: [number, number, number, number];
  occludedByCover: boolean;
  initiallyMissed: boolean;
  faceCount: number;
  sampleFaceId: number;
  barycentric: [number, number];
}

export interface DamageFeature {
  id: string;
  kind: 'missing_surface' | 'suspected_crack' | 'shallow_spall';
  label: string;
  channel: 'validity_hole' | 'narrow_grooves' | 'shallow_spall_candidates';
  bbox1000: [number, number, number, number];
  polygon1000: [number, number][];
  detectedBaseline: boolean;
  detectedOptimized: boolean;
  iouBaseline: number;
  iouOptimized: number;
  strongSectionFraction?: number;
  medianWidthPx?: number;
  meanDepressionSigma?: number;
  note: string;
}

export interface ActiveViewCandidate {
  yawDeg: number;
  pitchDeg: number;
  occludedFraction: number;
  unexploredFraction: number;
  roiHitFraction: number;
  foreshorteningCos: number;
  previewPixels: number;
  stage: 'coarse_only' | 'refined_112' | 'uniform_112';
  score: number;
}

export interface ActiveViewResult {
  strategy: 'coarse_to_fine_2stage' | 'uniform_112px';
  candidates: ActiveViewCandidate[];
  previewPixelsProcessed: number;
  totalInternalRasters: number;
  bestYawDeg: number;
  bestPitchDeg: number;
  computeSavingPct: number;
}

export interface DirectorStep {
  step: number;
  phase:
    | 'prime'
    | 'surface_identity'
    | 'survey'
    | 'prepare_grid'
    | 'gap'
    | 'prepare_slots'
    | 'slot'
    | 'damage'
    | 'prepare_fractures'
    | 'fracture'
    | 'prepare_spall'
    | 'verify_gap'
    | 'finish';
  actor: 'host' | 'model' | 'guard';
  title: string;
  tool: string;
  summary: string;
  viewId: string;
  renderMode: RenderMode;
  cameraYaw: number;
  cameraPitch: number;
  focusRect?: [number, number, number, number];
  glyphId?: string;
  damageId?: string;
  status: 'ok' | 'rejected_guarded' | 'unresolved' | 'optimized_gain';
  evidenceBinding?: {
    faceCount: number;
    sampleFaceId: number;
    barycentric: [number, number];
    shaPrefix: string;
  };
  baselineNote?: string;
  optimizedNote?: string;
}

export interface ProfilePoint {
  t: number; // 0..1
  distMm: number;
  depthMm: number | null;
  baseMm: number | null;
  reliefMm: number | null;
  faceId: number;
  isCover: boolean;
}

export interface ScenarioConfig {
  id: ScenarioId;
  name: string;
  shortName: string;
  subtitle: string;
  seedLabel: string;
  curved: boolean;
  hasCoverFragment: boolean;
  eraseBehindCover: boolean;
  openSingleSurface: boolean;
  meshFaces: number;
  meshVertices: number;
  unitLabel: string;
  description: string;
}
