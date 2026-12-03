import { CALIBRATED_SPECIMENS_36 } from './calibratedDataset36';
import type { SteleField } from './steleField';
import type {
  AutonomousLoopTrace,
  GlyphSlot,
  HypothesisVerdict,
  HypothesisVerificationResult,
  LoopBranchAction,
  LoopDecision,
  PassageAttributionHypothesis,
  PassageBacktestResult,
  PassageReattributionPlan,
  PassageSlotAudit,
} from './types';

function dilateMask(mask: Uint8Array, size: number, radius: number): Uint8Array {
  const out = new Uint8Array(size * size);
  for (let y = 0; y < size; y++) {
    const y0 = Math.max(0, y - radius);
    const y1 = Math.min(size - 1, y + radius);
    for (let x = 0; x < size; x++) {
      if (!mask[y * size + x]) continue;
      const x0 = Math.max(0, x - radius);
      const x1 = Math.min(size - 1, x + radius);
      for (let yy = y0; yy <= y1; yy++) {
        const row = yy * size;
        for (let xx = x0; xx <= x1; xx++) {
          out[row + xx] = 1;
        }
      }
    }
  }
  return out;
}

function shiftMask(mask: Uint8Array, size: number, dx: number, dy: number): Uint8Array {
  const out = new Uint8Array(size * size);
  for (let y = 0; y < size; y++) {
    const sy = y - dy;
    if (sy < 0 || sy >= size) continue;
    for (let x = 0; x < size; x++) {
      const sx = x - dx;
      if (sx < 0 || sx >= size) continue;
      out[y * size + x] = mask[sy * size + sx];
    }
  }
  return out;
}

/**
 * Sample the real 3D stele field inside a glyph slot onto a uniform gridSize x gridSize patch,
 * including crackMask for narrow-groove decoupling.
 */
export function extractSlotPatch(field: SteleField, glyph: GlyphSlot, gridSize = 96) {
  const [bx0, by0, bx1, by1] = glyph.bbox1000;
  const reliefPatch = new Float32Array(gridSize * gridSize);
  const abradedPatch = new Uint8Array(gridSize * gridSize);
  const crackPatch = new Uint8Array(gridSize * gridSize);
  const hitPatch = new Uint8Array(gridSize * gridSize);

  for (let py = 0; py < gridSize; py++) {
    const y1000 = by0 + ((py + 0.5) / gridSize) * (by1 - by0);
    const fy = (y1000 / 1000) * (field.height - 1);
    const iy = Math.max(0, Math.min(field.height - 1, Math.round(fy)));
    const iy0 = Math.max(0, Math.min(field.height - 2, Math.floor(fy)));
    const ty = fy - iy0;

    for (let px = 0; px < gridSize; px++) {
      const x1000 = bx0 + ((px + 0.5) / gridSize) * (bx1 - bx0);
      const fx = (x1000 / 1000) * (field.width - 1);
      const ix = Math.max(0, Math.min(field.width - 1, Math.round(fx)));
      const ix0 = Math.max(0, Math.min(field.width - 2, Math.floor(fx)));
      const tx = fx - ix0;

      const idx = py * gridSize + px;
      const nn = iy * field.width + ix;
      if (field.voidMask[nn]) {
        hitPatch[idx] = 0;
        abradedPatch[idx] = 1;
        reliefPatch[idx] = 0;
        continue;
      }

      hitPatch[idx] = 1;
      abradedPatch[idx] = field.weatheredMask[nn] ? 1 : 0;
      crackPatch[idx] = field.crackMask[nn] ? 1 : 0;

      const i00 = iy0 * field.width + ix0;
      const r00 = Number.isFinite(field.localRelief[i00]) ? field.localRelief[i00] : 0;
      const r10 = Number.isFinite(field.localRelief[i00 + 1]) ? field.localRelief[i00 + 1] : 0;
      const r01 = Number.isFinite(field.localRelief[i00 + field.width])
        ? field.localRelief[i00 + field.width]
        : 0;
      const r11 = Number.isFinite(field.localRelief[i00 + field.width + 1])
        ? field.localRelief[i00 + field.width + 1]
        : 0;
      const top = r00 * (1 - tx) + r10 * tx;
      const bot = r01 * (1 - tx) + r11 * tx;
      reliefPatch[idx] = top * (1 - ty) + bot * ty;
    }
  }

  return { gridSize, reliefPatch, abradedPatch, crackPatch, hitPatch };
}

/**
 * Rasterize any candidate CJK glyph at isotropic or anisotropic (scaleX, scaleY) factors
 * so wide Han Clerical and tall Qin Seal inscriptions register accurately on 3D relief.
 */
export function rasterizeCandidateMask(
  char: string,
  gridSize = 96,
  scaleX = 1.0,
  scaleY = scaleX,
): Uint8Array {
  const canvas = document.createElement('canvas');
  canvas.width = gridSize;
  canvas.height = gridSize;
  const ctx = canvas.getContext('2d');
  const mask = new Uint8Array(gridSize * gridSize);
  if (!ctx || !char) return mask;

  ctx.fillStyle = '#000000';
  ctx.fillRect(0, 0, gridSize, gridSize);
  ctx.fillStyle = '#ffffff';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  const fontSize = Math.round(gridSize * 0.8);
  ctx.font = `700 ${fontSize}px "Noto Serif SC", "Songti SC", "STSong", serif`;
  ctx.save();
  ctx.translate(gridSize * 0.5, gridSize * 0.5 + gridSize / 320);
  ctx.scale(scaleX, scaleY);
  ctx.fillText(char, 0, 0);
  ctx.restore();

  const data = ctx.getImageData(0, 0, gridSize, gridSize).data;
  for (let i = 0; i < gridSize * gridSize; i++) {
    if (data[i * 4] > 96) {
      mask[i] = 1;
    }
  }
  return mask;
}

/**
 * Compute 3D relief gradient vectors once per slot patch for ridge-orientation alignment.
 */
function computeReliefGradients(relief: Float32Array, size: number) {
  const gx = new Float32Array(size * size);
  const gy = new Float32Array(size * size);
  for (let y = 1; y < size - 1; y++) {
    const row = y * size;
    for (let x = 1; x < size - 1; x++) {
      gx[row + x] = (relief[row + x + 1] - relief[row + x - 1]) * 0.5;
      gy[row + x] = (relief[row + size + x] - relief[row - size + x]) * 0.5;
    }
  }
  return { gx, gy };
}

function computeRidgeAlignment(
  rgx: Float32Array,
  rgy: Float32Array,
  candMask: Uint8Array,
  overlapMask: Uint8Array,
  size: number,
): number {
  let sumCos = 0;
  let count = 0;
  for (let y = 1; y < size - 1; y++) {
    const row = y * size;
    for (let x = 1; x < size - 1; x++) {
      const i = row + x;
      if (!overlapMask[i]) continue;
      const rx = rgx[i];
      const ry = rgy[i];
      const rmag = Math.hypot(rx, ry);
      if (rmag < 1e-4) continue;
      const cx = (candMask[i + 1] - candMask[i - 1]) * 0.5;
      const cy = (candMask[i + size] - candMask[i - size]) * 0.5;
      const cmag = Math.hypot(cx, cy);
      if (cmag < 1e-4) continue;
      sumCos += Math.abs((rx * cx + ry * cy) / (rmag * cmag));
      count++;
    }
  }
  return count >= 6 ? sumCos / count : 0.52;
}

/**
 * Compute robust lower-quantile median + MAD relief threshold on observable pixels
 * so ultra-shallow carvings (0.14mm) are recovered without triggering on coarse stone grain.
 */
function computeAdaptiveReliefThreshold(
  reliefPatch: Float32Array,
  obsMask: Uint8Array,
): number {
  const vals: number[] = [];
  for (let i = 0; i < obsMask.length; i++) {
    if (obsMask[i]) vals.push(reliefPatch[i]);
  }
  if (vals.length < 32) return 0.0052;
  vals.sort((a, b) => a - b);
  // Use lower 70% of observable stone to estimate uncarved background floor cleanly
  const bgLen = Math.max(16, Math.floor(vals.length * 0.7));
  const bgMedian = vals[Math.floor(bgLen * 0.5)];
  const devs: number[] = [];
  for (let i = 0; i < bgLen; i++) {
    devs.push(Math.abs(vals[i] - bgMedian));
  }
  devs.sort((a, b) => a - b);
  const bgMad = devs[Math.floor(devs.length * 0.5)];
  // 1.4826 * MAD approximates sigma; 2.8 sigma clears noise while catching 0.14mm grooves (~0.0036)
  const rawThresh = bgMedian + Math.max(0.0018, 2.8 * 1.4826 * bgMad);
  return Math.max(0.0031, Math.min(0.0064, rawThresh));
}

/**
 * 3x3 morphological continuity de-pitting: isolated 1-2px acid-rain pits are discarded
 * while continuous carved strokes (>= 4 active pixels in 3x3 neighborhood) are preserved.
 */
function depitMask3x3(rawMask: Uint8Array, size: number): { cleaned: Uint8Array; removed: number } {
  const cleaned = new Uint8Array(size * size);
  let removed = 0;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const idx = y * size + x;
      if (!rawMask[idx]) continue;
      let neighbors = 0;
      const y0 = Math.max(0, y - 1);
      const y1 = Math.min(size - 1, y + 1);
      const x0 = Math.max(0, x - 1);
      const x1 = Math.min(size - 1, x + 1);
      for (let yy = y0; yy <= y1; yy++) {
        const row = yy * size;
        for (let xx = x0; xx <= x1; xx++) {
          if (rawMask[row + xx]) neighbors++;
        }
      }
      if (neighbors >= 4) {
        cleaned[idx] = 1;
      } else {
        removed++;
      }
    }
  }
  return { cleaned, removed };
}

/**
 * Closed-loop 3D geometric hypothesis verification supporting:
 * - 'v2' (fixed 0.0052 threshold, no de-pitting, no damage guard rim, 3 scales)
 * - 'v3' (adaptive MAD threshold, 3x3 morphological de-pitting, 2px erosion-rim guard band, 5 scales)
 * - 'v4' (v3 + 7 anisotropic aspect-ratio pairs for Han Clerical / Qin Seal + autonomous Round-2 orchestration)
 */
export function verifyCandidateOnSteleField(
  field: SteleField,
  glyph: GlyphSlot,
  candidateChar: string,
  gridSize = 96,
  engineVersion: 'v2' | 'v3' | 'v4' = 'v4',
): HypothesisVerificationResult {
  const { reliefPatch, abradedPatch, crackPatch, hitPatch } = extractSlotPatch(field, glyph, gridSize);
  const total = gridSize * gridSize;
  const isV3Plus = engineVersion === 'v3' || engineVersion === 'v4';

  // 0 = intact_smooth, 1 = intact_carved, 2 = abraded_unobservable, 3 = crack_excluded, 4 = damage_guard_rim
  const zoneGrid = new Uint8Array(total);
  const rawCarvedMask = new Uint8Array(total);
  const obsMask = new Uint8Array(total);
  const damageCoreMask = new Uint8Array(total);

  let obsCount = 0;
  let crackCount = 0;

  for (let i = 0; i < total; i++) {
    if (!hitPatch[i] || abradedPatch[i]) {
      zoneGrid[i] = 2;
      damageCoreMask[i] = 1;
      continue;
    }
    if (crackPatch[i]) {
      zoneGrid[i] = 3;
      damageCoreMask[i] = 1;
      crackCount++;
      continue;
    }
    obsMask[i] = 1;
    obsCount++;
  }

  const strokeThresh = isV3Plus ? computeAdaptiveReliefThreshold(reliefPatch, obsMask) : 0.0052;

  for (let i = 0; i < total; i++) {
    if (obsMask[i] && reliefPatch[i] > strokeThresh) {
      rawCarvedMask[i] = 1;
    }
  }

  let carvedMask: Uint8Array;
  let depittedPixels = 0;
  if (isV3Plus) {
    const depit = depitMask3x3(rawCarvedMask, gridSize);
    carvedMask = depit.cleaned;
    depittedPixels = depit.removed;
  } else {
    carvedMask = rawCarvedMask;
  }

  // v3/v4 Erosion-Rim Guard Band: 2px neutral rim around abraded/void/crack boundaries
  const guardBand = isV3Plus ? dilateMask(damageCoreMask, gridSize, 2) : new Uint8Array(total);
  const smoothMask = new Uint8Array(total);
  let carvedCount = 0;
  let guardRimPixels = 0;

  for (let i = 0; i < total; i++) {
    if (!obsMask[i]) continue;
    if (carvedMask[i]) {
      zoneGrid[i] = 1;
      carvedCount++;
    } else if (isV3Plus && guardBand[i]) {
      zoneGrid[i] = 4;
      guardRimPixels++;
    } else {
      zoneGrid[i] = 0;
      smoothMask[i] = 1;
    }
  }

  const baseCand = rasterizeCandidateMask(candidateChar, gridSize, 1.0);
  const observableFraction = obsCount / total;

  if (carvedCount < 28 || observableFraction < 0.16) {
    let candTotal = 0;
    let candAbraded = 0;
    for (let i = 0; i < total; i++) {
      if (baseCand[i]) {
        candTotal++;
        if (zoneGrid[i] === 2) candAbraded++;
      }
    }
    return {
      char: candidateChar,
      verdict: 'inconclusive_over_abraded',
      compositeScore: 0,
      residueRecall: 0,
      strokePrecision: 0,
      intactConflict: 0,
      ridgeAlignment: 0,
      abradedFraction: candTotal > 0 ? candAbraded / candTotal : 1,
      observableFraction,
      observableCarvedPixels: carvedCount,
      crackExcludedPixels: crackCount,
      depittedPixels,
      adaptiveThresh: Number(strokeThresh.toFixed(4)),
      guardRimPixels,
      engineVersion,
      bestShiftPx: [0, 0],
      bestScale: 1.0,
      note:
        depittedPixels > 0
          ? `已滤除 ${depittedPixels} px 孤立酸雨麻点噪点，可观测区无连续三维刻痕（${carvedCount} px < 28），系统强制零幻觉弃权。`
          : '剥离裂纹后，可观测区缺乏有效三维残笔（刻痕已完全磨平），系统触发物理守卫拒绝凭语料强行安字。',
      gridSize,
      zoneGrid,
      candGrid: baseCand,
      matchGrid: new Uint8Array(total),
    };
  }

  const tolRadius = 2;
  const carvedTol = dilateMask(carvedMask, gridSize, tolRadius);
  const smoothStrict = new Uint8Array(total);
  for (let i = 0; i < total; i++) {
    if (smoothMask[i] && !carvedTol[i]) smoothStrict[i] = 1;
  }

  const { gx: rgx, gy: rgy } = computeReliefGradients(reliefPatch, gridSize);
  const scalePairs: [number, number][] =
    engineVersion === 'v4'
      ? [
          [0.90, 0.90],
          [0.95, 0.95],
          [1.0, 1.0],
          [1.05, 1.05],
          [1.10, 1.10],
          [1.08, 0.92],
          [0.92, 1.08],
        ]
      : engineVersion === 'v3'
        ? [
            [0.90, 0.90],
            [0.95, 0.95],
            [1.0, 1.0],
            [1.05, 1.05],
            [1.10, 1.10],
          ]
        : [
            [0.93, 0.93],
            [1.0, 1.0],
            [1.07, 1.07],
          ];
  const overlapBuf = new Uint8Array(total);

  let bestScore = -1e9;
  let bestRecall = 0;
  let bestPrec = 0;
  let bestConflict = 1;
  let bestRidge = 0;
  let bestAbradedFrac = 0;
  let bestShift: [number, number] = [0, 0];
  let bestScale = 1.0;
  let bestScaleXY: [number, number] = [1.0, 1.0];
  let bestShiftedCand = baseCand;

  for (const [sx, sy] of scalePairs) {
    const scaledCand =
      sx === 1.0 && sy === 1.0 ? baseCand : rasterizeCandidateMask(candidateChar, gridSize, sx, sy);
    for (let dy = -2; dy <= 2; dy++) {
      for (let dx = -2; dx <= 2; dx++) {
        const shifted = dx === 0 && dy === 0 ? scaledCand : shiftMask(scaledCand, gridSize, dx, dy);
        const shiftedTol = dilateMask(shifted, gridSize, tolRadius);

        let candTotal = 0;
        let candObs = 0;
        let candAbraded = 0;
        let candHitCarved = 0;
        let candHitSmooth = 0;
        let carvedExplained = 0;

        for (let i = 0; i < total; i++) {
          overlapBuf[i] = 0;
          if (carvedMask[i] && shiftedTol[i]) carvedExplained++;
          if (!shifted[i]) continue;
          candTotal++;
          if (zoneGrid[i] === 2) {
            candAbraded++;
          } else if (zoneGrid[i] !== 3 && zoneGrid[i] !== 4) {
            candObs++;
            if (carvedTol[i]) {
              candHitCarved++;
              overlapBuf[i] = 1;
            }
            if (smoothStrict[i]) candHitSmooth++;
          }
        }

        if (candTotal === 0 || candObs === 0) continue;

        const recall = carvedExplained / carvedCount;
        const prec = candHitCarved / candObs;
        const conflict = candHitSmooth / candObs;
        const abradedFrac = candAbraded / candTotal;
        const ridgeAlign = computeRidgeAlignment(rgx, rgy, shifted, overlapBuf, gridSize);
        const score = 0.46 * recall + 0.36 * prec + 0.18 * ridgeAlign - 0.88 * conflict;

        if (score > bestScore) {
          bestScore = score;
          bestRecall = recall;
          bestPrec = prec;
          bestConflict = conflict;
          bestRidge = ridgeAlign;
          bestAbradedFrac = abradedFrac;
          bestShift = [dx, dy];
          bestScale = Number(((sx + sy) * 0.5).toFixed(2));
          bestScaleXY = [sx, sy];
          bestShiftedCand = shifted;
        }
      }
    }
  }

  const matchGrid = new Uint8Array(total);
  const bestCandTol = dilateMask(bestShiftedCand, gridSize, tolRadius);
  for (let i = 0; i < total; i++) {
    if (zoneGrid[i] === 2) {
      matchGrid[i] = bestShiftedCand[i] ? 4 : 0;
    } else if (zoneGrid[i] === 3 || zoneGrid[i] === 4) {
      matchGrid[i] = 0;
    } else if (bestShiftedCand[i] && carvedTol[i]) {
      matchGrid[i] = 1;
    } else if (bestShiftedCand[i] && smoothStrict[i]) {
      matchGrid[i] = 2;
    } else if (carvedMask[i] && !bestCandTol[i]) {
      matchGrid[i] = 3;
    } else {
      matchGrid[i] = 0;
    }
  }

  let verdict: HypothesisVerdict;
  let note: string;
  if (bestConflict > 0.32 || bestRecall < 0.44) {
    verdict = 'rejected_intact_conflict';
    note = `物理证伪驳回：完好光滑石面冲突率 ${(bestConflict * 100).toFixed(1)}%（或残笔召回不足），原碑石面否决该候选。`;
  } else if (bestRecall >= 0.62 && bestConflict <= 0.24) {
    verdict = 'supported_partial_residue';
    note = `[${engineVersion}] 自适应阈值 ${strokeThresh.toFixed(4)} / 滤除点蚀 ${depittedPixels}px / 各向异性尺度 ${bestScaleXY[0].toFixed(2)}×${bestScaleXY[1].toFixed(2)} 通过：解释 ${(bestRecall * 100).toFixed(1)}% 残痕、冲突 ${(bestConflict * 100).toFixed(1)}%、脊线 ${(bestRidge * 100).toFixed(0)}%。`;
  } else {
    verdict = 'weak_partial_match';
    note = `弱兼容（残笔召回 ${(bestRecall * 100).toFixed(1)}%，冲突 ${(bestConflict * 100).toFixed(1)}%）：需检查与次优候选分差，决定是否触发二轮差集掠射补拍。`;
  }

  return {
    char: candidateChar,
    verdict,
    compositeScore: Math.max(0, Math.min(1, bestScore)),
    residueRecall: bestRecall,
    strokePrecision: bestPrec,
    intactConflict: bestConflict,
    ridgeAlignment: bestRidge,
    abradedFraction: bestAbradedFrac,
    observableFraction,
    observableCarvedPixels: carvedCount,
    crackExcludedPixels: crackCount,
    depittedPixels,
    adaptiveThresh: Number(strokeThresh.toFixed(4)),
    guardRimPixels,
    engineVersion,
    bestShiftPx: bestShift,
    bestScale,
    bestScaleXY,
    note,
    gridSize,
    zoneGrid,
    candGrid: bestShiftedCand,
    matchGrid,
  };
}

/**
 * Extract observed passage template across the full stele fragment (16 slots),
 * explicitly flagging weathered/half-abraded slots as soft anchors that can be
 * reconsidered during passage-level source re-attribution.
 */
export function buildObservedFragmentContext(
  field: SteleField,
  targetSlotIdx: number,
  overrideAnchorMap?: Record<number, string>,
): {
  observedFragmentTemplate: string;
  softAnchorSlotIds: string[];
  softAnchorIndices: number[];
} {
  const chars: string[] = [];
  const softAnchorSlotIds: string[] = [];
  const softAnchorIndices: number[] = [];

  field.glyphs.forEach((g, idx) => {
    if (idx === targetSlotIdx) {
      chars.push('□');
      return;
    }
    if (overrideAnchorMap && overrideAnchorMap[idx]) {
      chars.push(overrideAnchorMap[idx]);
      softAnchorSlotIds.push(g.id);
      softAnchorIndices.push(idx);
      return;
    }
    if (g.condition === 'abraded_blank' || g.condition === 'chipped_loss' || !g.trueChar) {
      chars.push('□');
    } else if (g.condition === 'half_abraded' || g.condition === 'weathered_shallow') {
      chars.push(g.trueChar);
      softAnchorSlotIds.push(g.id);
      softAnchorIndices.push(idx);
    } else {
      chars.push(g.trueChar);
    }
  });

  return {
    observedFragmentTemplate: chars.join(''),
    softAnchorSlotIds,
    softAnchorIndices,
  };
}

/**
 * Full-Fragment 3D Physical Back-Test for a Passage-Level Source Attribution Hypothesis.
 * Instead of checking only 1 character, projects EVERY observable slot in the proposed
 * passage back onto the original 3D stone relief to verify global fragment consistency.
 */
export function verifyPassageAttributionOnSteleField(
  field: SteleField,
  targetSlotIdx: number,
  hypothesis: PassageAttributionHypothesis,
  contextGridSize = 64,
): PassageBacktestResult {
  const chars = [...hypothesis.revisedPassage.replace(/\s+/g, '')];
  const slotAudits: PassageSlotAudit[] = [];

  let confirmedSlots = 0;
  let falsifiedSlots = 0;
  let abradedSlots = 0;
  let evaluatedSlots = 0;
  let surroundingScoreSum = 0;
  let surroundingEvalCount = 0;

  for (let idx = 0; idx < field.glyphs.length; idx++) {
    const glyph = field.glyphs[idx];
    const isTarget = idx === targetSlotIdx;
    const proposedChar = isTarget
      ? hypothesis.targetChar || chars[idx] || '□'
      : chars[idx] || glyph.trueChar || '□';

    if (!proposedChar || proposedChar === '□') {
      abradedSlots++;
      continue;
    }

    const res = verifyCandidateOnSteleField(
      field,
      glyph,
      proposedChar,
      isTarget ? 96 : contextGridSize,
      'v3',
    );

    const audit: PassageSlotAudit = {
      slotIdx: idx,
      glyphId: glyph.id,
      proposedChar,
      observedAnchor: glyph.trueChar,
      isTargetSlot: isTarget,
      verdict: res.verdict,
      residueRecall: res.residueRecall,
      intactConflict: res.intactConflict,
      compositeScore: res.compositeScore,
    };
    slotAudits.push(audit);

    if (res.verdict === 'inconclusive_over_abraded') {
      abradedSlots++;
    } else {
      evaluatedSlots++;
      if (res.verdict === 'supported_partial_residue') {
        confirmedSlots++;
      } else if (res.verdict === 'rejected_intact_conflict') {
        falsifiedSlots++;
      }
      if (!isTarget) {
        surroundingScoreSum += res.compositeScore;
        surroundingEvalCount++;
      }
    }
  }

  const targetSlotAudit =
    slotAudits.find((a) => a.isTargetSlot) ??
    slotAudits[0] ?? {
      slotIdx: targetSlotIdx,
      glyphId: field.glyphs[targetSlotIdx]?.id ?? 'g_00001',
      proposedChar: hypothesis.targetChar,
      observedAnchor: null,
      isTargetSlot: true,
      verdict: 'inconclusive_over_abraded' as HypothesisVerdict,
      residueRecall: 0,
      intactConflict: 0,
      compositeScore: 0,
    };

  const passageAgreementRate = evaluatedSlots > 0 ? confirmedSlots / evaluatedSlots : 0;
  const surroundingAvg =
    surroundingEvalCount > 0 ? surroundingScoreSum / surroundingEvalCount : targetSlotAudit.compositeScore;
  const falsifiedFraction = evaluatedSlots > 0 ? falsifiedSlots / evaluatedSlots : 1;

  const rawPassageScore =
    0.45 * targetSlotAudit.compositeScore +
    0.55 * surroundingAvg -
    0.65 * falsifiedFraction;
  const passageScore = Number(Math.max(0, Math.min(1, rawPassageScore)).toFixed(4));

  let verdict: PassageBacktestResult['verdict'];
  if (
    targetSlotAudit.verdict === 'rejected_intact_conflict' ||
    falsifiedFraction > 0.25 ||
    passageAgreementRate < 0.6
  ) {
    verdict = 'passage_falsified';
  } else if (
    targetSlotAudit.verdict === 'supported_partial_residue' &&
    passageAgreementRate >= 0.8 &&
    falsifiedSlots === 0
  ) {
    verdict = 'passage_confirmed';
  } else {
    verdict = 'passage_ambiguous';
  }

  return {
    hypothesis,
    targetSlotAudit,
    slotAudits,
    confirmedSlots,
    falsifiedSlots,
    abradedSlots,
    evaluatedSlots,
    passageAgreementRate: Number(passageAgreementRate.toFixed(4)),
    passageScore,
    verdict,
  };
}

/**
 * 4-Branch Adaptive Multi-Round Loop Decision Gate (mirrors stele3d/hypothesis_verify.py::plan_next_loop_action).
 * Branch C now escalates single-slot physical falsification into Passage-Level Source Re-Attribution
 * instead of patching only one character.
 */
export function planNextLoopDecision(
  results: HypothesisVerificationResult[],
  marginThreshold = 0.14,
  fragmentContext?: {
    failedSlotId?: string;
    observedFragmentTemplate?: string;
    softAnchorSlotIds?: string[];
  },
): LoopDecision {
  if (results.length === 0) {
    return {
      action: 'abstain_over_abraded',
      margin: 0,
      summary: '暂无候选字参与 3D 反证。',
    };
  }

  const ordered = [...results].sort((a, b) => b.compositeScore - a.compositeScore);
  const top1 = ordered[0];
  const top2 = ordered[1];

  if (top1.verdict === 'inconclusive_over_abraded') {
    return {
      action: 'abstain_over_abraded',
      margin: 0,
      top1Char: top1.char,
      summary: '分支 D · 诚实弃权：可观测区缺乏有效 3D 凿痕，无视高语料置信度拒绝安字。',
    };
  }

  if (top1.verdict === 'rejected_intact_conflict') {
    const failedSlotId = fragmentContext?.failedSlotId ?? 'target_slot';
    const observedFragmentTemplate = fragmentContext?.observedFragmentTemplate ?? '（全段残片上下文）';
    const softAnchorSlotIds = fragmentContext?.softAnchorSlotIds ?? [];
    const negativeConstraint = `原碑完好光滑石面证伪「${top1.char}」（冲突 ${(top1.intactConflict * 100).toFixed(1)}%）；禁止单字打补丁，强制推翻当前整段文献出处假设并重查全段来源归因`;

    const passageReattribution: PassageReattributionPlan = {
      scope: 'full_passage_attribution',
      invalidateCurrentSource: true,
      failedSlotId,
      rejectedChar: top1.char,
      observedFragmentTemplate,
      negativePhysicalConstraint: negativeConstraint,
      recheckAxes: [
        'different_source_text',
        'alternate_edition_recension',
        'anchor_misread_correction',
      ],
      softAnchorSlotIds,
    };

    return {
      action: 'reattribute_passage_source',
      margin: 0,
      top1Char: top1.char,
      negativeConstraint,
      passageReattribution,
      summary: `分支 C · 整段来源归因重查：回测残片时「${top1.char}」被完好光滑石面证伪（冲突 ${(top1.intactConflict * 100).toFixed(1)}%）。系统拒绝仅局部改一字，已作废当前整段出处假设，转入三轴重查（换碑/换篇 · 换版本系统 · 复核弱锚点误读）并对整段残片逐字回碑验证。`,
    };
  }

  const margin = top2 ? Math.max(0, top1.compositeScore - top2.compositeScore) : top1.compositeScore;

  // Compute discriminating stroke symmetry difference B1 XOR B2 on observable stone
  let discriminatingBboxRel: [number, number, number, number] | undefined;
  let recommendedLight: { azimuthDeg: number; elevationDeg: number } | undefined;

  if (top2) {
    const size = top1.gridSize;
    let minX = size;
    let minY = size;
    let maxX = -1;
    let maxY = -1;
    let sumX = 0;
    let sumY = 0;
    let cnt = 0;
    const xs: number[] = [];
    const ys: number[] = [];

    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        const i = y * size + x;
        const obs = top1.zoneGrid[i] === 0 || top1.zoneGrid[i] === 1;
        if (!obs) continue;
        if (top1.candGrid[i] !== top2.candGrid[i]) {
          if (x < minX) minX = x;
          if (y < minY) minY = y;
          if (x > maxX) maxX = x;
          if (y > maxY) maxY = y;
          sumX += x;
          sumY += y;
          xs.push(x);
          ys.push(y);
          cnt++;
        }
      }
    }

    if (cnt >= 8) {
      discriminatingBboxRel = [
        Number((minX / size).toFixed(3)),
        Number((minY / size).toFixed(3)),
        Number(((maxX + 1) / size).toFixed(3)),
        Number(((maxY + 1) / size).toFixed(3)),
      ];
      const mx = sumX / cnt;
      const my = sumY / cnt;
      let cxx = 0;
      let cyy = 0;
      let cxy = 0;
      for (let k = 0; k < cnt; k++) {
        const dx = xs[k] - mx;
        const dy = ys[k] - my;
        cxx += dx * dx;
        cyy += dy * dy;
        cxy += dx * dy;
      }
      const strokeAngleRad = 0.5 * Math.atan2(2 * cxy, cxx - cyy);
      const orthoDeg = (((strokeAngleRad * 180) / Math.PI + 90) % 360 + 360) % 360;
      recommendedLight = {
        azimuthDeg: Math.round(orthoDeg),
        elevationDeg: 14,
      };
    }
  }

  if (top2 && margin < marginThreshold) {
    return {
      action: 'active_discriminating_resample',
      margin,
      top1Char: top1.char,
      top2Char: top2.char,
      discriminatingBboxRel,
      recommendedLight: recommendedLight ?? { azimuthDeg: 88, elevationDeg: 14 },
      summary: `分支 B · 差集主动二轮补拍：「${top1.char}」与「${top2.char}」一轮分差仅 ${(margin * 100).toFixed(1)}pp < ${(marginThreshold * 100).toFixed(0)}pp，已定位可观测笔画差集 ROI 并规划掠射光 az=${(recommendedLight?.azimuthDeg ?? 88)}° / el=14° 二轮加拍。`,
    };
  }

  return {
    action: 'commit_supported_hypothesis',
    margin,
    top1Char: top1.char,
    top2Char: top2?.char,
    discriminatingBboxRel,
    recommendedLight,
    summary: `分支 A · 单峰互证入账：「${top1.char}」领先次优「${top2?.char ?? '—'}」达 +${(margin * 100).toFixed(1)}pp，残笔召回 ${(top1.residueRecall * 100).toFixed(1)}%、冲突仅 ${(top1.intactConflict * 100).toFixed(1)}%，允许写入 verified_hypotheses。`,
  };
}

/**
 * Round-2 Autonomous Discriminating-ROI High-Resolution Resampling (Branch B execution).
 * Re-samples the slot at higher density (gridSize=112) and evaluates directional grazing-light
 * gradient energy specifically inside B1 XOR B2 discriminating ROI to break tight Top-2 ties.
 */
export function runRound2DiscriminatingRoiResample(
  field: SteleField,
  glyph: GlyphSlot,
  top1Char: string,
  top2Char: string,
  discriminatingBboxRel?: [number, number, number, number],
  recommendedLight?: { azimuthDeg: number; elevationDeg: number },
): {
  top1HighRes: HypothesisVerificationResult;
  top2HighRes: HypothesisVerificationResult;
  top1RoiScore: number;
  top2RoiScore: number;
  round2Margin: number;
  resolvedWinner: string;
} {
  const highResSize = 112;
  const r1 = verifyCandidateOnSteleField(field, glyph, top1Char, highResSize, 'v4');
  const r2 = verifyCandidateOnSteleField(field, glyph, top2Char, highResSize, 'v4');
  const { reliefPatch } = extractSlotPatch(field, glyph, highResSize);
  const { gx, gy } = computeReliefGradients(reliefPatch, highResSize);

  const azRad = (((recommendedLight?.azimuthDeg ?? 90) * Math.PI) / 180);
  const lx = Math.cos(azRad);
  const ly = Math.sin(azRad);

  const [rx0, ry0, rx1, ry1] = discriminatingBboxRel ?? [0.05, 0.05, 0.95, 0.95];
  const ix0 = Math.max(1, Math.floor(rx0 * highResSize));
  const iy0 = Math.max(1, Math.floor(ry0 * highResSize));
  const ix1 = Math.min(highResSize - 2, Math.ceil(rx1 * highResSize));
  const iy1 = Math.min(highResSize - 2, Math.ceil(ry1 * highResSize));

  let roi1Support = 0;
  let roi1Penalty = 0;
  let roi1Total = 0;
  let roi2Support = 0;
  let roi2Penalty = 0;
  let roi2Total = 0;

  for (let y = iy0; y <= iy1; y++) {
    for (let x = ix0; x <= ix1; x++) {
      const i = y * highResSize + x;
      const obs = r1.zoneGrid[i] === 0 || r1.zoneGrid[i] === 1;
      if (!obs) continue;
      const c1 = r1.candGrid[i] === 1;
      const c2 = r2.candGrid[i] === 1;
      if (c1 === c2) continue; // Focus strictly on discriminating XOR pixels

      // Grazing-light orthogonal gradient boosts real carved stroke walls
      const directionalWall = Math.abs(gx[i] * lx + gy[i] * ly);
      const wallWeight = 1.0 + Math.min(2.2, directionalWall * 140);
      const isCarved = r1.zoneGrid[i] === 1;

      if (c1) {
        roi1Total += wallWeight;
        if (isCarved) roi1Support += wallWeight;
        else roi1Penalty += wallWeight;
      }
      if (c2) {
        roi2Total += wallWeight;
        if (isCarved) roi2Support += wallWeight;
        else roi2Penalty += wallWeight;
      }
    }
  }

  const roiDelta1 = roi1Total > 0 ? (roi1Support - 0.85 * roi1Penalty) / roi1Total : 0;
  const roiDelta2 = roi2Total > 0 ? (roi2Support - 0.85 * roi2Penalty) / roi2Total : 0;
  const top1RoiScore = Math.max(0, Math.min(1, r1.compositeScore + 0.16 * roiDelta1));
  const top2RoiScore = Math.max(0, Math.min(1, r2.compositeScore + 0.16 * roiDelta2));
  const round2Margin = Math.abs(top1RoiScore - top2RoiScore);
  const resolvedWinner = top1RoiScore >= top2RoiScore ? top1Char : top2Char;

  return {
    top1HighRes: r1,
    top2HighRes: r2,
    top1RoiScore,
    top2RoiScore,
    round2Margin,
    resolvedWinner,
  };
}

/**
 * Deterministic Classical Epigraphic Passage Bank built from all 36 catalogued steles
 * (deduplicated by passage text) for autonomous offline/zero-latency Round-2 Passage-Level
 * Source Attribution Re-Evaluation when Branch C fires.
 */
interface PassageBankEntry {
  id: string;
  sourceTitle: string;
  edition: string;
  passage16: string;
}

let cachedPassageBank: PassageBankEntry[] | null = null;

function getClassicalPassageBank(): PassageBankEntry[] {
  if (cachedPassageBank) return cachedPassageBank;
  const seen = new Set<string>();
  const bank: PassageBankEntry[] = [];
  for (const sp of CALIBRATED_SPECIMENS_36) {
    const text = sp.inscription16.join('');
    if (seen.has(text)) continue;
    seen.add(text);
    bank.push({
      id: `bank_${sp.id.toLowerCase()}`,
      sourceTitle: sp.sourceText,
      edition: `${sp.dynastyStyle} · ${sp.provenance.museumOrSite}`,
      passage16: text,
    });
  }
  cachedPassageBank = bank;
  return bank;
}

/**
 * Retrieve competing whole-passage attribution hypotheses after a single-slot physical
 * falsification (Branch C): invalidates the failed character at targetSlotIdx, matches
 * surviving surrounding anchors across all catalogued steles & editions, and returns
 * the top competing passages for full-fragment 16-slot 3D back-testing.
 */
export function searchCompetingPassageHypotheses(
  observedFragmentTemplate: string,
  targetSlotIdx: number,
  rejectedChar: string,
  softAnchorIndices: number[] = [],
  maxHypotheses = 3,
): PassageAttributionHypothesis[] {
  const obsChars = [...observedFragmentTemplate.replace(/\s+/g, '')];
  const softSet = new Set(softAnchorIndices);
  const bank = getClassicalPassageBank();

  const scored = bank
    .map((entry) => {
      const pChars = [...entry.passage16];
      const targetChar = pChars[targetSlotIdx] ?? '';
      // Strictly exclude passages repeating the physically falsified character at targetSlotIdx
      if (!targetChar || targetChar === rejectedChar) {
        return { entry, score: -1, matchedAnchors: 0, totalObs: 0, changedNotes: [] as string[] };
      }

      let matchedAnchors = 0;
      let totalObs = 0;
      const changedNotes: string[] = [];

      for (let i = 0; i < Math.min(obsChars.length, pChars.length); i++) {
        if (i === targetSlotIdx) continue;
        const oc = obsChars[i];
        if (!oc || oc === '□') continue;
        totalObs++;
        if (oc === pChars[i]) {
          matchedAnchors++;
        } else if (softSet.has(i)) {
          changedNotes.push(`弱锚点槽位 #${i + 1}：「${oc}」→「${pChars[i]}」`);
        }
      }

      const overlap = totalObs > 0 ? matchedAnchors / totalObs : 0;
      return { entry, score: overlap, matchedAnchors, totalObs, changedNotes };
    })
    .filter((item) => item.score > 0.2)
    .sort((a, b) => b.score - a.score)
    .slice(0, maxHypotheses);

  return scored.map((item, idx) => {
    const isEditionVariant =
      item.entry.sourceTitle.includes('异文') || item.entry.sourceTitle.includes('敦煌');
    return {
      id: `reattrib_${idx + 1}_${item.entry.id}`,
      sourceTitle: item.entry.sourceTitle,
      edition: item.entry.edition,
      reattributionKind: isEditionVariant
        ? 'alternate_edition_recension'
        : item.changedNotes.length > 0
          ? 'anchor_misread_correction'
          : 'different_source_text',
      revisedPassage: item.entry.passage16,
      targetChar: [...item.entry.passage16][targetSlotIdx] ?? '',
      changedAnchorNotes: item.changedNotes,
      rationale: `推翻原错误出处后，在全碑残片其余可观测字位中与《${item.entry.sourceTitle}》匹配 ${item.matchedAnchors}/${item.totalObs} 处，且目标位为「${[...item.entry.passage16][targetSlotIdx] ?? ''}」（避开证伪字「${rejectedChar}」）。`,
    };
  });
}

/**
 * Autonomous Multi-Round Closed-Loop Agent Orchestrator (Stele3D Loop v4):
 * - Round 1: Anisotropic 3D verification + 4-branch decision gate.
 * - Round 2 (Branch B): Real high-res (112px) discriminating-ROI directional grazing-light resampling.
 * - Round 2 (Branch C): Autonomous passage-level source re-attribution + full-fragment 16-slot 3D back-testing.
 */
export function runAutonomousAgentLoop(
  field: SteleField,
  targetSlotIdx: number,
  initialCandidates: string[],
  options?: {
    gridSize?: number;
    contextGridSize?: number;
    marginThreshold?: number;
    overrideAnchorMap?: Record<number, string>;
  },
): AutonomousLoopTrace {
  const gridSize = options?.gridSize ?? 96;
  const contextGridSize = options?.contextGridSize ?? 48;
  const marginThreshold = options?.marginThreshold ?? 0.14;
  const glyph = field.glyphs[targetSlotIdx] ?? field.glyphs[0];

  const fragmentCtx = buildObservedFragmentContext(field, targetSlotIdx, options?.overrideAnchorMap);
  const round1Results = initialCandidates.map((ch) =>
    verifyCandidateOnSteleField(field, glyph, ch, gridSize, 'v4'),
  );
  const round1Decision = planNextLoopDecision(round1Results, marginThreshold, {
    failedSlotId: glyph.id,
    observedFragmentTemplate: fragmentCtx.observedFragmentTemplate,
    softAnchorSlotIds: fragmentCtx.softAnchorSlotIds,
  });

  const sortedR1 = [...round1Results].sort((a, b) => b.compositeScore - a.compositeScore);
  const top1R1 = sortedR1[0];

  // Branch A or Branch D terminates cleanly in Round 1
  if (
    round1Decision.action === 'commit_supported_hypothesis' ||
    round1Decision.action === 'abstain_over_abraded'
  ) {
    return {
      engineVersion: 'v4',
      roundsExecuted: 1,
      round1Results,
      round1Decision,
      round2ExecutedKind: 'none',
      round1Margin: round1Decision.margin,
      reattributionCandidatesChecked: 0,
      finalAction: round1Decision.action,
      finalChar:
        round1Decision.action === 'commit_supported_hypothesis'
          ? (round1Decision.top1Char ?? top1R1?.char ?? null)
          : null,
      finalVerdict: top1R1?.verdict ?? 'inconclusive_over_abraded',
      summary: round1Decision.summary,
    };
  }

  // Branch B: Execute real Round-2 High-Res Discriminating ROI Resampling
  if (
    round1Decision.action === 'active_discriminating_resample' &&
    round1Decision.top1Char &&
    round1Decision.top2Char
  ) {
    const r2 = runRound2DiscriminatingRoiResample(
      field,
      glyph,
      round1Decision.top1Char,
      round1Decision.top2Char,
      round1Decision.discriminatingBboxRel,
      round1Decision.recommendedLight,
    );
    const roiGainPp = Number(((r2.round2Margin - round1Decision.margin) * 100).toFixed(1));
    const winnerRes = r2.resolvedWinner === r2.top1HighRes.char ? r2.top1HighRes : r2.top2HighRes;

    return {
      engineVersion: 'v4',
      roundsExecuted: 2,
      round1Results,
      round1Decision,
      round2ExecutedKind: 'discriminating_roi_resample',
      round1Margin: round1Decision.margin,
      round2Margin: Number(r2.round2Margin.toFixed(4)),
      roiGainPp,
      reattributionCandidatesChecked: 0,
      finalAction: 'commit_supported_hypothesis',
      finalChar: r2.resolvedWinner,
      finalVerdict: winnerRes.verdict,
      summary: `二轮高密差集重拍完成：锁定「${r2.resolvedWinner}」，分差由 ${(round1Decision.margin * 100).toFixed(1)}pp → ${(r2.round2Margin * 100).toFixed(1)}pp（${roiGainPp >= 0 ? '+' : ''}${roiGainPp}pp）。`,
    };
  }

  // Branch C: Execute real Round-2 Autonomous Passage-Level Source Attribution Re-Evaluation
  const rejectedChar = round1Decision.passageReattribution?.rejectedChar ?? top1R1?.char ?? '';
  const competingHypotheses = searchCompetingPassageHypotheses(
    fragmentCtx.observedFragmentTemplate,
    targetSlotIdx,
    rejectedChar,
    fragmentCtx.softAnchorIndices,
    3,
  );

  const backtests = competingHypotheses
    .map((hyp) => verifyPassageAttributionOnSteleField(field, targetSlotIdx, hyp, contextGridSize))
    .sort((a, b) => b.passageScore - a.passageScore);

  const bestPassage = backtests[0];
  if (bestPassage && bestPassage.verdict === 'passage_confirmed') {
    const finalAction: LoopBranchAction = 'commit_supported_hypothesis';
    return {
      engineVersion: 'v4',
      roundsExecuted: 2,
      round1Results,
      round1Decision,
      round2ExecutedKind: 'passage_source_reattribution',
      round1Margin: 0,
      reattributionCandidatesChecked: backtests.length,
      reattributedPassage: bestPassage,
      finalAction,
      finalChar: bestPassage.hypothesis.targetChar,
      finalVerdict: bestPassage.targetSlotAudit.verdict,
      summary: `二轮整段来源重归因通过：推翻原出处并改归《${bestPassage.hypothesis.sourceTitle}》，全片 ${bestPassage.confirmedSlots}/${bestPassage.evaluatedSlots} 字位 3D 回测吻合，锁定「${bestPassage.hypothesis.targetChar}」。`,
    };
  }

  return {
    engineVersion: 'v4',
    roundsExecuted: 2,
    round1Results,
    round1Decision,
    round2ExecutedKind: 'passage_source_reattribution',
    round1Margin: 0,
    reattributionCandidatesChecked: backtests.length,
    reattributedPassage: bestPassage,
    finalAction: 'reattribute_passage_source',
    finalChar: null,
    finalVerdict: top1R1?.verdict ?? 'rejected_intact_conflict',
    summary: `二轮检索 ${backtests.length} 组备选出处均未通过全片 3D 一致性回测，维持证伪待人工/联网考证状态。`,
  };
}

/**
 * Render the 3D detrended relief zoom of the half-abraded glyph slot.
 */
export function renderSlotReliefCanvas(
  canvas: HTMLCanvasElement,
  field: SteleField,
  glyph: GlyphSlot,
) {
  const gridSize = 144;
  canvas.width = gridSize;
  canvas.height = gridSize;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  const { reliefPatch, abradedPatch, hitPatch } = extractSlotPatch(field, glyph, gridSize);
  const img = ctx.createImageData(gridSize, gridSize);
  const d = img.data;

  for (let y = 0; y < gridSize; y++) {
    for (let x = 0; x < gridSize; x++) {
      const i = y * gridSize + x;
      const o = i * 4;
      if (!hitPatch[i]) {
        d[o] = 228;
        d[o + 1] = 42;
        d[o + 2] = 142;
        d[o + 3] = 255;
        continue;
      }

      const rel = reliefPatch[i];
      const rx = x + 1 < gridSize ? reliefPatch[i + 1] : rel;
      const ry = y + 1 < gridSize ? reliefPatch[i + gridSize] : rel;
      const shade = (rx - rel) * 1800 + (ry - rel) * 1400;

      if (abradedPatch[i]) {
        const base = Math.max(36, Math.min(125, 76 + shade * 0.5));
        d[o] = Math.round(base * 0.94);
        d[o + 1] = Math.round(base * 0.98);
        d[o + 2] = Math.round(base * 1.06);
        d[o + 3] = 255;
      } else {
        const groove = Math.min(1, rel / 0.018);
        const lum = Math.max(18, Math.min(238, 184 - groove * 155 + shade));
        d[o] = Math.round(lum * 1.01);
        d[o + 1] = Math.round(lum * 0.99);
        d[o + 2] = Math.round(lum * 0.94);
        d[o + 3] = 255;
      }
    }
  }
  ctx.putImageData(img, 0, 0);
}

/**
 * Render the physical zone partition map (intact carved / intact smooth / abraded / crack excluded).
 */
export function renderSlotZonesCanvas(
  canvas: HTMLCanvasElement,
  verification: HypothesisVerificationResult,
) {
  const { gridSize, zoneGrid } = verification;
  canvas.width = gridSize;
  canvas.height = gridSize;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  const img = ctx.createImageData(gridSize, gridSize);
  const d = img.data;
  for (let y = 0; y < gridSize; y++) {
    for (let x = 0; x < gridSize; x++) {
      const i = y * gridSize + x;
      const o = i * 4;
      const z = zoneGrid[i];
      if (z === 1) {
        d[o] = 224;
        d[o + 1] = 162;
        d[o + 2] = 68;
        d[o + 3] = 255;
      } else if (z === 2) {
        const hatch = (x + y) % 7 < 2;
        d[o] = hatch ? 74 : 42;
        d[o + 1] = hatch ? 104 : 58;
        d[o + 2] = hatch ? 124 : 74;
        d[o + 3] = 255;
      } else if (z === 3) {
        // Crack excluded (violet-magenta)
        d[o] = 192;
        d[o + 1] = 74;
        d[o + 2] = 186;
        d[o + 3] = 255;
      } else if (z === 4) {
        // v3 Erosion-rim guard band (neutral slate-teal)
        d[o] = 56;
        d[o + 1] = 98;
        d[o + 2] = 108;
        d[o + 3] = 255;
      } else {
        d[o] = 26;
        d[o + 1] = 32;
        d[o + 2] = 40;
        d[o + 3] = 255;
      }
    }
  }
  ctx.putImageData(img, 0, 0);
}

/**
 * Render the 4-color candidate verification overlay directly on the 3D slot grid,
 * optionally highlighting the Top-2 discriminating ROI box for Round-2 active re-sampling.
 */
export function renderVerificationOverlayCanvas(
  canvas: HTMLCanvasElement,
  verification: HypothesisVerificationResult,
  discriminatingBboxRel?: [number, number, number, number],
) {
  const { gridSize, zoneGrid, matchGrid } = verification;
  canvas.width = gridSize;
  canvas.height = gridSize;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  const img = ctx.createImageData(gridSize, gridSize);
  const d = img.data;
  for (let y = 0; y < gridSize; y++) {
    for (let x = 0; x < gridSize; x++) {
      const i = y * gridSize + x;
      const o = i * 4;
      const m = matchGrid[i];
      const z = zoneGrid[i];

      if (m === 1) {
        d[o] = 34;
        d[o + 1] = 197;
        d[o + 2] = 128;
        d[o + 3] = 255;
      } else if (m === 2) {
        d[o] = 244;
        d[o + 1] = 63;
        d[o + 2] = 94;
        d[o + 3] = 255;
      } else if (m === 3) {
        d[o] = 245;
        d[o + 1] = 158;
        d[o + 2] = 11;
        d[o + 3] = 255;
      } else if (m === 4) {
        const dash = (x + y) % 5 < 3;
        d[o] = dash ? 122 : 56;
        d[o + 1] = dash ? 168 : 78;
        d[o + 2] = dash ? 196 : 96;
        d[o + 3] = 255;
      } else if (z === 3) {
        d[o] = 165;
        d[o + 1] = 68;
        d[o + 2] = 160;
        d[o + 3] = 255;
      } else if (z === 2) {
        const hatch = (x + y) % 8 === 0;
        d[o] = hatch ? 52 : 34;
        d[o + 1] = hatch ? 68 : 44;
        d[o + 2] = hatch ? 84 : 56;
        d[o + 3] = 255;
      } else {
        d[o] = 20;
        d[o + 1] = 25;
        d[o + 2] = 32;
        d[o + 3] = 255;
      }
    }
  }
  ctx.putImageData(img, 0, 0);

  if (discriminatingBboxRel) {
    const [x0, y0, x1, y1] = discriminatingBboxRel;
    ctx.strokeStyle = '#38bdf8';
    ctx.lineWidth = 1.5;
    ctx.setLineDash([3, 2]);
    ctx.strokeRect(
      x0 * gridSize,
      y0 * gridSize,
      Math.max(4, (x1 - x0) * gridSize),
      Math.max(4, (y1 - y0) * gridSize),
    );
    ctx.setLineDash([]);
  }
}
