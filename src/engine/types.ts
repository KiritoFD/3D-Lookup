export type RenderMode =
  | 'neutral'
  | 'raking_light'
  | 'relief_local'
  | 'height_layered'
  | 'validity'
  | 'rubbing'
  | 'normal_rgb';

export type PanelId = 'front' | 'back' | 'left' | 'right' | 'top' | 'bottom';

export type ScenarioId =
  | 'severe_compound_damage'
  | 'half_abraded_loop'
  | 'weathered_damaged'
  | 'abraded_loss_control'
  | 'yuanmi_open_mesh';

export type AgentEngineVersion = 'optimized' | 'baseline';

export type WorkspaceTab = 'inspect' | 'loop' | 'director' | 'active_view' | 'active_agent' | 'benchmarks';

export type GlyphCondition =
  | 'clear'
  | 'half_abraded'
  | 'weathered_shallow'
  | 'abraded_blank'
  | 'chipped_loss';

export type HalfAbrasionSide = 'right_half' | 'bottom_half';

export interface GlyphSlot {
  id: string;
  col: number; // 0..3 from right to left
  row: number; // 0..3 from top to bottom
  trueChar: string | null; // null when physically abraded flat or chipped away
  condition: GlyphCondition;
  halfAbrasion?: HalfAbrasionSide;
  visibleHint?: string;
  contextTemplate?: string;
  carveDepthMm: number; // 0.0 for abraded/missing, ~0.18 for shallow weathered, ~0.32 for half-abraded surviving half, ~0.62 for clear
  bbox1000: [number, number, number, number];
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
  grazingGainFraction: number;
  normalAlignmentCos: number;
  roiHitFraction: number;
  effectiveStrokeContrast: number;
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
    | 'retrieve_corpus'
    | 'verify_hypothesis'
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
}

export interface ProfilePoint {
  t: number; // 0..1
  distMm: number;
  depthMm: number | null;
  baseMm: number | null;
  reliefMm: number | null;
  faceId: number;
}

export type HypothesisVerdict =
  | 'supported_partial_residue'
  | 'weak_partial_match'
  | 'rejected_intact_conflict'
  | 'inconclusive_over_abraded';

export type LoopBranchAction =
  | 'commit_supported_hypothesis'
  | 'active_discriminating_resample'
  | 'reattribute_passage_source'
  | 'abstain_over_abraded';

export type ReattributionHypothesisKind =
  | 'different_source_text'
  | 'alternate_edition_recension'
  | 'anchor_misread_correction';

export interface PassageSlotAudit {
  slotIdx: number;
  glyphId: string;
  proposedChar: string;
  observedAnchor: string | null;
  isTargetSlot: boolean;
  verdict: HypothesisVerdict;
  residueRecall: number;
  intactConflict: number;
  compositeScore: number;
}

export interface PassageAttributionHypothesis {
  id: string;
  sourceTitle: string;
  edition: string;
  reattributionKind: ReattributionHypothesisKind;
  revisedPassage: string; // 16-char or window passage aligned to fragment
  targetChar: string;
  changedAnchorNotes: string[];
  rationale: string;
  groundingUrl?: string;
}

export interface PassageBacktestResult {
  hypothesis: PassageAttributionHypothesis;
  targetSlotAudit: PassageSlotAudit;
  slotAudits: PassageSlotAudit[];
  confirmedSlots: number;
  falsifiedSlots: number;
  abradedSlots: number;
  evaluatedSlots: number;
  passageAgreementRate: number; // confirmed / evaluated
  passageScore: number; // joint target + surrounding 3D score
  verdict: 'passage_confirmed' | 'passage_falsified' | 'passage_ambiguous';
}

export interface PassageReattributionPlan {
  scope: 'full_passage_attribution';
  invalidateCurrentSource: boolean;
  failedSlotId: string;
  rejectedChar: string;
  observedFragmentTemplate: string;
  negativePhysicalConstraint: string;
  recheckAxes: ReattributionHypothesisKind[];
  softAnchorSlotIds: string[];
}

export interface HypothesisVerificationResult {
  char: string;
  verdict: HypothesisVerdict;
  compositeScore: number;
  residueRecall: number; // 0..1: fraction of 3D intact carved strokes explained by candidate
  strokePrecision: number; // 0..1: fraction of candidate strokes in observable zone landing on 3D grooves
  intactConflict: number; // 0..1: fraction of candidate strokes landing on undamaged smooth stone (falsification!)
  ridgeAlignment: number; // 0..1: directional alignment between 3D groove walls and candidate stroke edges
  abradedFraction: number; // 0..1: fraction of candidate lying in unobservable abraded zone
  observableFraction: number;
  observableCarvedPixels: number;
  crackExcludedPixels: number;
  depittedPixels?: number;
  adaptiveThresh?: number;
  guardRimPixels?: number;
  engineVersion?: 'v2' | 'v3' | 'v4';
  bestShiftPx: [number, number];
  bestScale: number;
  bestScaleXY?: [number, number];
  note: string;
  // Grid buffers (size x size) for 4-color canvas overlay rendering
  gridSize: number;
  zoneGrid: Uint8Array; // 0=intact_smooth, 1=intact_carved, 2=abraded_unobservable, 3=crack_excluded, 4=damage_guard_rim
  candGrid: Uint8Array; // 1=shifted+scaled candidate stroke
  matchGrid: Uint8Array; // 0=bg, 1=matched_stroke, 2=intact_conflict, 3=unexplained_residue, 4=abraded_cand
}

export interface LoopDecision {
  action: LoopBranchAction;
  margin: number;
  top1Char?: string;
  top2Char?: string;
  discriminatingBboxRel?: [number, number, number, number];
  recommendedLight?: { azimuthDeg: number; elevationDeg: number };
  negativeConstraint?: string;
  passageReattribution?: PassageReattributionPlan;
  summary: string;
}

export interface AutonomousLoopTrace {
  engineVersion: 'v4';
  roundsExecuted: 1 | 2;
  round1Results: HypothesisVerificationResult[];
  round1Decision: LoopDecision;
  round2ExecutedKind: 'none' | 'discriminating_roi_resample' | 'passage_source_reattribution';
  round1Margin: number;
  round2Margin?: number;
  roiGainPp?: number;
  reattributionCandidatesChecked: number;
  reattributedPassage?: PassageBacktestResult;
  finalAction: LoopBranchAction;
  finalChar: string | null;
  finalVerdict: HypothesisVerdict;
  summary: string;
}

export interface ExemplarTrajectory {
  id: string;
  code: string;
  name: string;
  shortLabel: string;
  branchTag: string;
  scenarioId: ScenarioId;
  targetGlyphId: string;
  contextTemplate: string;
  outcomeType:
    | 'confirmed'
    | 'round2_resolved'
    | 'source_reattributed'
    | 'crack_decoupled'
    | 'honest_abstain'
    | 'multi_damage_decoupled'
    | 'gap_verified'
    | 'active_view_recovered'
    | 'open_mesh_guarded';
  summary: string;
  steps: DirectorStep[];
}

export interface ScenarioConfig {
  id: ScenarioId;
  name: string;
  shortName: string;
  subtitle: string;
  seedLabel: string;
  curved: boolean;
  abradedZone: boolean;
  openSingleSurface: boolean;
  halfAbradedLoop?: boolean;
  severeCompound?: boolean;
  meshFaces: number;
  meshVertices: number;
  unitLabel: string;
  description: string;
}
