import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildSteleField,
  runActiveViewNomination,
  sampleProfile1D,
  STELE_SCENARIOS,
} from './steleField';
import { EXEMPLAR_TRAJECTORIES } from './exemplarTrajectories';
import { buildDirectorTrace } from './directorData';
import type { RenderMode, ScenarioId } from './types';

const ALL_SCENARIOS: ScenarioId[] = [
  'severe_compound_damage',
  'half_abraded_loop',
  'weathered_damaged',
  'abraded_loss_control',
  'yuanmi_open_mesh',
];

const VALID_RENDER_MODES = new Set<RenderMode>([
  'raking_light',
  'relief_local',
  'height_layered',
  'validity',
  'rubbing',
  'normal_rgb',
  'neutral',
]);

test('all 5 stele scenarios build cleanly and satisfy pure subtractive physics', () => {
  for (const id of ALL_SCENARIOS) {
    const field = buildSteleField(id);
    assert.equal(field.scenario.id, id);
    assert.equal(field.glyphs.length, 16, `${id} should have 16 glyph slots`);

    const n = field.width * field.height;
    let validPixels = 0;
    for (let i = 0; i < n; i++) {
      if (field.voidMask[i]) {
        assert.ok(Number.isNaN(field.surfaceZ[i]), `${id} void pixel must have NaN surfaceZ`);
        continue;
      }
      validPixels++;
      assert.ok(Number.isFinite(field.surfaceZ[i]), `${id} non-void pixel must have finite surfaceZ`);
      assert.ok(Number.isFinite(field.baseZ[i]), `${id} non-void pixel must have finite baseZ`);
      // Pure subtractive invariant: stone surface never protrudes meaningfully above curved baseZ
      assert.ok(
        field.surfaceZ[i] <= field.baseZ[i] + 0.08,
        `${id} pixel ${i} violated subtractive invariant (${field.surfaceZ[i]} > ${field.baseZ[i]})`,
      );
    }
    assert.ok(validPixels > n * 0.5, `${id} should retain majority valid stone surface`);
  }
});

test('severe_compound_damage has significantly broader compound damage than weathered_damaged', () => {
  const severe = buildSteleField('severe_compound_damage');
  const weathered = buildSteleField('weathered_damaged');

  const countMask = (m: Uint8Array) => m.reduce((acc, v) => acc + (v ? 1 : 0), 0);
  const severeVoids = countMask(severe.voidMask);
  const weatheredVoids = countMask(weathered.voidMask);
  const severeCracks = countMask(severe.crackMask);
  const weatheredCracks = countMask(weathered.crackMask);
  const severeSpalls = countMask(severe.spallMask);
  const weatheredSpalls = countMask(weathered.spallMask);

  assert.ok(severeVoids > weatheredVoids * 1.4, 'severe stele should have larger missing stone voids');
  assert.ok(severeCracks > weatheredCracks * 1.3, 'severe stele should have wider branching crack network');
  assert.ok(severeSpalls > weatheredSpalls * 1.5, 'severe stele should have broader stepped spall basins');
  assert.ok(severe.damages.length >= 5, 'severe stele should register at least 5 distinct damage instances');

  const profile = sampleProfile1D(severe, [180, 480], [450, 480], 72, 0);
  assert.equal(profile.length, 72);
  const maxRelief = Math.max(...profile.map((p) => p.reliefMm ?? 0));
  assert.ok(maxRelief > 1.5, 'cross-fracture 1D profile should capture deep crack/spall relief');
});

test('10 pinned exemplar trajectories are structurally valid and free of hype exclamations', () => {
  assert.equal(EXEMPLAR_TRAJECTORIES.length, 10, 'should provide 10 pinned trajectories');
  const seenIds = new Set<string>();
  const seenCodes = new Set<string>();

  for (const traj of EXEMPLAR_TRAJECTORIES) {
    assert.ok(!seenIds.has(traj.id), `duplicate trajectory id ${traj.id}`);
    assert.ok(!seenCodes.has(traj.code), `duplicate trajectory code ${traj.code}`);
    seenIds.add(traj.id);
    seenCodes.add(traj.code);

    assert.ok(traj.scenarioId in STELE_SCENARIOS, `unknown scenario ${traj.scenarioId}`);
    assert.ok(traj.steps.length >= 4, `${traj.code} should have at least 4 steps`);
    assert.ok(!traj.name.includes('！') && !traj.name.includes('!'), `${traj.code} name contains exclamation`);
    assert.ok(!traj.summary.includes('！') && !traj.summary.includes('!'), `${traj.code} summary contains exclamation`);

    traj.steps.forEach((step, idx) => {
      assert.equal(step.step, idx + 1, `${traj.code} step numbering must be 1-based sequential`);
      assert.ok(VALID_RENDER_MODES.has(step.renderMode), `${traj.code} invalid renderMode ${step.renderMode}`);
      assert.ok(!step.summary.includes('！') && !step.summary.includes('!'), `${traj.code} step ${step.step} contains exclamation`);
    });
  }
});

test('director traces and active-view nomination work across all scenarios', () => {
  for (const id of ALL_SCENARIOS) {
    const optSteps = buildDirectorTrace(id, 'optimized');
    const baseSteps = buildDirectorTrace(id, 'baseline');
    assert.ok(optSteps.length >= 5, `${id} optimized trace too short`);
    assert.ok(baseSteps.length >= 5, `${id} baseline trace too short`);
  }

  const severeField = buildSteleField('severe_compound_damage');
  const baseNom = runActiveViewNomination(severeField, [505, 305, 705, 695], 'baseline');
  const optNom = runActiveViewNomination(severeField, [505, 305, 705, 695], 'optimized');
  assert.ok(optNom.computeSavingPct >= 18, 'coarse-to-fine nomination should save >=18% preview pixels');
  assert.ok(optNom.previewPixelsProcessed < baseNom.previewPixelsProcessed);
});
