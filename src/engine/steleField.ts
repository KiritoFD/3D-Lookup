import type { CalibratedSpecimenSpec } from './calibratedDataset24';
import type {
  ActiveViewCandidate,
  ActiveViewResult,
  AgentEngineVersion,
  DamageFeature,
  GlyphCondition,
  GlyphSlot,
  ProfilePoint,
  RenderMode,
  ScenarioConfig,
  ScenarioId,
} from './types';

export const STELE_SCENARIOS: Record<ScenarioId, ScenarioConfig> = {
  half_abraded_loop: {
    id: 'half_abraded_loop',
    name: '半字磨蚀闭环（千字文残碑 · 检索回碑反证）',
    shortName: '半字磨蚀闭环',
    subtitle: '「張」右半磨平留左「弓」·「荒」下半磨平留上「艹」· 文献/联网检索回碑 3D 物理反证',
    seedLabel: 'Stele3D Half-Abraded Loop (QZW)',
    curved: true,
    abradedZone: false,
    openSingleSurface: false,
    halfAbradedLoop: true,
    meshFaces: 460800,
    meshVertices: 231361,
    unitLabel: 'mm',
    description:
      '真实减材半残碑面：「辰宿列張」中「張」字右半「長」被风化磨平（残深 0.00mm），仅左半「弓」存 0.34mm 残笔；「宇宙洪荒」中「荒」字下半磨平、仅留上「艹」。LLM 读出上下文并检索候补字后，必须回到原 3D 网格检验留存区吻合度与完好光滑石面冲突率。',
  },
  weathered_damaged: {
    id: 'weathered_damaged',
    name: '残损风化曲碑（缺损 · 裂纹 · 剥落 · 浅刻）',
    shortName: '残损风化碑',
    subtitle: '弧面碑身 · 边角残缺掉块 · 亚毫米风化浅刻 · 细裂纹 + 表层浅剥落',
    seedLabel: 'Stele3D Subtractive Suite (curved + loss)',
    curved: true,
    abradedZone: false,
    openSingleSurface: false,
    meshFaces: 460800,
    meshVertices: 231361,
    unitLabel: 'mm',
    description:
      '真实碑刻采集只会出现「少了东西」的减材残损：碑身弧面风化导致中段「收」「讓」二字磨蚀至 0.18mm 亚毫米浅槽，右下边角石块崩落形成真实缺面空洞，伴随纵斜细裂纹与表层剥落盆地。',
  },
  abraded_loss_control: {
    id: 'abraded_loss_control',
    name: '重度磨蚀无字盲验（物理磨平对照）',
    shortName: '磨蚀无字对照',
    subtitle: '中段刻痕完全风化磨平 · 原面截面反证无字 · 零幻觉弃答验证',
    seedLabel: 'Stele3D Abraded Control (zero-relief)',
    curved: true,
    abradedZone: true,
    openSingleSurface: false,
    meshFaces: 460800,
    meshVertices: 231361,
    unitLabel: 'mm',
    description:
      '与正例拥有完全一致的碑体弧度、裂纹与残缺空洞，但中段两个字位经长期磨蚀已完全丧失刻痕（深度 0.00mm）。用于验证 Agent 在高密局部重采样与 1D 截面测深后诚实弃答 null，杜绝上下文脑补填字。',
  },
  yuanmi_open_mesh: {
    id: 'yuanmi_open_mesh',
    name: '元谧墓志开放网格（单面扫描去重）',
    shortName: '元谧开放网格',
    subtitle: '999,999 面开放扫描 · 98.49% 正反共面 · 绕向判别与蓝灰叠影遮罩',
    seedLabel: 'Yuanmi Epitaph (mesh_3d3bae774a16)',
    curved: false,
    abradedZone: false,
    openSingleSurface: true,
    meshFaces: 999999,
    meshVertices: 624241,
    unitLabel: 'model_unit',
    description:
      '真实文物扫描常见的单层开放网格：仅采集刻字正面且边缘存在自然残缺，从背面观察会穿透看到镜像正面三角面。宿主通过绕向一致性（99.78%）锁定主面并屏蔽背面 102,388 叠影像素。',
  },
};

// Classic 16-character inscription from stele3d (vertical right-to-left)
const INSCRIPTION_CHARS = [
  '冬', '重', '張', '露',
  '龍', '收', '讓', '律',
  '張', '官', '盈', '出',
  '鳥', '邇', '殷', '翔',
];

// Qianziwen opening 16 characters (vertical right-to-left: col 0 rightmost -> col 3 leftmost)
const QZW_LOOP_CHARS = [
  '天', '地', '玄', '黃',
  '宇', '宙', '洪', '荒',
  '日', '月', '盈', '昃',
  '辰', '宿', '列', '張',
];

export interface SteleField {
  scenario: ScenarioConfig;
  width: number;
  height: number;
  physW: number;
  physH: number;
  baseZ: Float32Array; // Underlying smooth curved/flat stone surface z(x,y)
  surfaceZ: Float32Array; // Actual stone surface after subtractive carving, weathering, crack, spall; NaN in chipped/missing void
  localRelief: Float32Array; // Positive values = subtractive depressions (carved grooves, cracks, spall)
  voidMask: Uint8Array; // 1 where stone is physically missing (broken corner + interior cavity)
  crackMask: Uint8Array; // 1 along narrow diagonal fracture
  spallMask: Uint8Array; // 1 inside shallow delaminated spall basin
  weatheredMask: Uint8Array; // 1 in the worn/abraded zone where surface stone is eroded down
  glyphMask: Uint8Array; // 1..16 glyph slot index where carved strokes exist
  glyphs: GlyphSlot[];
  damages: DamageFeature[];
}

function hash2(x: number, y: number): number {
  const n = Math.sin(x * 127.1 + y * 311.7) * 43758.5453123;
  return n - Math.floor(n);
}

function valueNoise(x: number, y: number): number {
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const fx = x - ix;
  const fy = y - iy;
  const ux = fx * fx * (3 - 2 * fx);
  const uy = fy * fy * (3 - 2 * fy);
  const a = hash2(ix, iy);
  const b = hash2(ix + 1, iy);
  const c = hash2(ix, iy + 1);
  const d = hash2(ix + 1, iy + 1);
  return a + (b - a) * ux + (c - a) * uy + (a - b - c + d) * ux * uy;
}

function fbm(x: number, y: number): number {
  let v = 0;
  let amp = 0.5;
  let freq = 1;
  for (let i = 0; i < 4; i++) {
    v += amp * valueNoise(x * freq, y * freq);
    freq *= 2.07;
    amp *= 0.5;
  }
  return v;
}

function distToSegment(
  px: number,
  py: number,
  ax: number,
  ay: number,
  bx: number,
  by: number,
): number {
  const vx = bx - ax;
  const vy = by - ay;
  const wx = px - ax;
  const wy = py - ay;
  const c1 = vx * wx + vy * wy;
  if (c1 <= 0) return Math.hypot(px - ax, py - ay);
  const c2 = vx * vx + vy * vy;
  if (c2 <= c1) return Math.hypot(px - bx, py - by);
  const t = c1 / c2;
  return Math.hypot(px - (ax + t * vx), py - (ay + t * vy));
}

function isInHalfAbradedZone(x1000: number, y1000: number): number {
  // Zone A: Right half of 「張」 (g_00016, bbox [100, 740, 248, 882]) is physically worn smooth
  const waveA = 6.5 * Math.sin(y1000 * 0.045) + 3.5 * Math.cos(y1000 * 0.11);
  const splitX_A = 166 + waveA;
  if (x1000 > splitX_A && x1000 < 270 && y1000 > 722 && y1000 < 910) {
    const dx = Math.min(1, (x1000 - splitX_A) / 14);
    const dyTop = Math.min(1, (y1000 - 722) / 18);
    const dyBot = Math.min(1, (910 - y1000) / 18);
    const dxRight = Math.min(1, (270 - x1000) / 22);
    return Math.min(dx, dyTop, dyBot, dxRight);
  }

  // Zone B: Bottom half of 「荒」 (g_00008, bbox [530, 740, 678, 882]) is physically worn smooth
  const waveB = 5.5 * Math.sin(x1000 * 0.05 + 1.2) + 3.0 * Math.cos(x1000 * 0.12);
  const splitY_B = 796 + waveB;
  if (y1000 > splitY_B && y1000 < 906 && x1000 > 515 && x1000 < 695) {
    const dy = Math.min(1, (y1000 - splitY_B) / 14);
    const dxL = Math.min(1, (x1000 - 515) / 18);
    const dxR = Math.min(1, (695 - x1000) / 18);
    const dyBot = Math.min(1, (906 - y1000) / 18);
    return Math.min(dy, dxL, dxR, dyBot);
  }

  return 0;
}

export function buildSteleField(scenarioId: ScenarioId): SteleField {
  const scenario = STELE_SCENARIOS[scenarioId];
  const width = 256;
  const height = 320;
  const physW = 1.6;
  const physH = 2.0;

  // 4x4 inscription grid (vertical right-to-left: col 0 rightmost -> col 3 leftmost)
  const colXs = [745, 530, 315, 100];
  const rowYs = [125, 330, 535, 740];
  const boxW = 148;
  const boxH = 142;

  const charSource = scenario.halfAbradedLoop ? QZW_LOOP_CHARS : INSCRIPTION_CHARS;

  const glyphs: GlyphSlot[] = charSource.map((ch, idx) => {
    const col = Math.floor(idx / 4);
    const row = idx % 4;
    const x0 = colXs[col];
    const y0 = rowYs[row];

    let condition: GlyphCondition = 'clear';
    let trueChar: string | null = ch;
    let carveDepthMm = 0.62;
    let initiallyMissed = false;
    let halfAbrasion: 'right_half' | 'bottom_half' | undefined;
    let visibleHint: string | undefined;
    let contextTemplate: string | undefined;

    if (scenario.halfAbradedLoop) {
      if (idx === 15) {
        // 「張」: Right half「長」abraded flat; left half「弓」retains 0.34mm carved residue
        condition = 'half_abraded';
        halfAbrasion = 'right_half';
        trueChar = ch;
        carveDepthMm = 0.38;
        initiallyMissed = true;
        visibleHint = '左半留存清晰「弓」形折笔残痕（0.34mm），右半石面物理磨蚀光滑无刻痕';
        contextTemplate = '日月盈昃辰宿列□';
      } else if (idx === 7) {
        // 「荒」: Bottom half「巟」abraded flat; top half「艹」retains 0.36mm carved residue
        condition = 'half_abraded';
        halfAbrasion = 'bottom_half';
        trueChar = ch;
        carveDepthMm = 0.38;
        initiallyMissed = true;
        visibleHint = '上半留存清晰「艹」字头横竖残笔（0.34mm），下半石面剥蚀磨平不可观测';
        contextTemplate = '天地玄黃宇宙洪□';
      }
    } else if (!scenario.openSingleSurface) {
      if (idx === 5 || idx === 6) {
        if (scenario.abradedZone) {
          condition = 'abraded_blank';
          trueChar = null;
          carveDepthMm = 0.0;
          initiallyMissed = idx === 5;
        } else {
          condition = 'weathered_shallow';
          trueChar = ch;
          carveDepthMm = 0.18;
          initiallyMissed = idx === 5;
        }
      } else if (idx === 3) {
        condition = 'chipped_loss';
        trueChar = null;
        carveDepthMm = 0.0;
      }
    }

    return {
      id: `g_${String(idx + 1).padStart(5, '0')}`,
      col,
      row,
      trueChar,
      condition,
      halfAbrasion,
      visibleHint,
      contextTemplate,
      carveDepthMm,
      bbox1000: [x0, y0, x0 + boxW, y0 + boxH],
      initiallyMissed,
      faceCount:
        condition === 'abraded_blank' || condition === 'chipped_loss'
          ? 0
          : condition === 'half_abraded'
            ? 790 + ((idx * 83) % 210)
            : condition === 'weathered_shallow'
              ? 840 + ((idx * 97) % 310)
              : 1560 + ((idx * 173) % 740),
      sampleFaceId: 42180 + idx * 9431,
      barycentric: [
        Number((0.28 + ((idx * 19) % 37) * 0.01).toFixed(3)),
        Number((0.31 + ((idx * 13) % 29) * 0.01).toFixed(3)),
      ],
    };
  });

  // Rasterize carved strokes onto offscreen canvas, scaled by each glyph's real remaining depth
  const glyphCanvas = document.createElement('canvas');
  glyphCanvas.width = width;
  glyphCanvas.height = height;
  const gctx = glyphCanvas.getContext('2d');
  const strokeDepth = new Float32Array(width * height);
  const glyphMask = new Uint8Array(width * height);

  if (gctx) {
    gctx.fillStyle = '#000000';
    gctx.fillRect(0, 0, width, height);
    gctx.textAlign = 'center';
    gctx.textBaseline = 'middle';
    const fontSize = Math.round((boxH / 1000) * height * 0.8);
    gctx.font = `700 ${fontSize}px "Noto Serif SC", "Songti SC", "STSong", serif`;

    glyphs.forEach((g) => {
      if (!g.trueChar || g.carveDepthMm <= 0) return;
      const lum = Math.round(Math.min(1, g.carveDepthMm / 0.65) * 255);
      gctx.fillStyle = `rgb(${lum},${lum},${lum})`;
      const cx = ((g.bbox1000[0] + g.bbox1000[2]) * 0.5 * width) / 1000;
      const cy = ((g.bbox1000[1] + g.bbox1000[3]) * 0.5 * height) / 1000;
      gctx.fillText(g.trueChar, cx, cy + 1);
    });

    const img = gctx.getImageData(0, 0, width, height).data;
    // Soft V-carve bevel pass
    for (let y = 1; y < height - 1; y++) {
      const y1000 = ((y + 0.5) / height) * 1000;
      for (let x = 1; x < width - 1; x++) {
        const x1000 = ((x + 0.5) / width) * 1000;
        let acc = 0;
        let wsum = 0;
        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            const w = dx === 0 && dy === 0 ? 4 : dx === 0 || dy === 0 ? 2 : 1;
            acc += (img[((y + dy) * width + (x + dx)) * 4] / 255) * w;
            wsum += w;
          }
        }
        let depth = acc / wsum;
        // Physically wipe strokes to 0.00mm inside the abraded half-glyph zones!
        if (scenario.halfAbradedLoop) {
          const abrade = isInHalfAbradedZone(x1000, y1000);
          if (abrade > 0) {
            depth *= Math.max(0, 1 - abrade * 1.45);
          }
        }
        strokeDepth[y * width + x] = depth;
      }
    }

    glyphs.forEach((g, idx) => {
      const x0 = Math.floor((g.bbox1000[0] / 1000) * width);
      const x1 = Math.ceil((g.bbox1000[2] / 1000) * width);
      const y0 = Math.floor((g.bbox1000[1] / 1000) * height);
      const y1 = Math.ceil((g.bbox1000[3] / 1000) * height);
      for (let y = Math.max(0, y0); y < Math.min(height, y1); y++) {
        for (let x = Math.max(0, x0); x < Math.min(width, x1); x++) {
          if (strokeDepth[y * width + x] > 0.06) {
            glyphMask[y * width + x] = idx + 1;
          }
        }
      }
    });
  }

  const baseZ = new Float32Array(width * height);
  const surfaceZ = new Float32Array(width * height);
  const localRelief = new Float32Array(width * height);
  const voidMask = new Uint8Array(width * height);
  const crackMask = new Uint8Array(width * height);
  const spallMask = new Uint8Array(width * height);
  const weatheredMask = new Uint8Array(width * height);

  // Subtractive fracture crack between col 2 & col 3
  const crackPts: [number, number][] = [
    [258, 165],
    [270, 325],
    [282, 495],
    [292, 650],
    [300, 820],
  ];

  // Subtractive missing-surface chipped cavity at bottom-right (breaks into 「露」 slot & margin)
  const voidCx = 835;
  const voidCy = 825;
  const voidRx = 92;
  const voidRy = 86;

  // Subtractive shallow spall basin (flaked stone layer outside glyph cells)
  const spallCx = 468;
  const spallCy = 905;
  const spallRx = 82;
  const spallRy = 42;

  // Weathered erosion trough covering middle column slots 「收」 & 「讓」 (subtractive wear, NOT added cover!)
  const wearCx = 604;
  const wearCy = 502;
  const wearRx = 98;
  const wearRy = 205;

  for (let y = 0; y < height; y++) {
    const yn = (y + 0.5) / height;
    const y1000 = yn * 1000;
    const wy = (0.5 - yn) * physH;

    for (let x = 0; x < width; x++) {
      const xn = (x + 0.5) / width;
      const x1000 = xn * 1000;
      const wx = (xn - 0.5) * physW;
      const idx = y * width + x;

      // Cylindrical arch curvature for curved stele (realistic bowed stone face)
      const curve = scenario.curved
        ? -0.105 * (wx * wx) - 0.02 * (wy * wy) + 0.048
        : 0.0;
      const stoneWave = (fbm(xn * 5.2 + 1.3, yn * 6.4 + 0.7) - 0.5) * 0.011;
      const microGrain = (fbm(xn * 26.0, yn * 32.0) - 0.5) * 0.004;
      const bz = curve + stoneWave;
      baseZ[idx] = bz;

      // 1. Subtractive missing-surface chipped cavity (no stone triangles present!)
      const hasChippedVoid = !scenario.openSingleSurface && !scenario.halfAbradedLoop;
      const vAng = Math.atan2(y1000 - voidCy, x1000 - voidCx);
      const vWobble = 1 + 0.16 * Math.sin(vAng * 3 + 0.6) + 0.09 * Math.cos(vAng * 5 - 0.3);
      const vDist = Math.hypot(
        (x1000 - voidCx) / (voidRx * vWobble),
        (y1000 - voidCy) / (voidRy * vWobble),
      );
      if (hasChippedVoid && vDist < 1.0) {
        voidMask[idx] = 1;
        surfaceZ[idx] = Number.NaN;
        localRelief[idx] = Number.NaN;
        continue;
      }

      // Stepped fracture bevel immediately bordering the missing-surface cavity (subtractive chipping rim)
      let chipRimDepth = 0;
      if (hasChippedVoid && vDist < 1.24) {
        const rimT = 1 - (vDist - 1.0) / 0.24;
        chipRimDepth = 0.022 * rimT * rimT;
      }

      // 2. Subtractive surface weathering depression (worn DOWN into the stone, never protruding!)
      let wearDip = 0;
      if (scenario.halfAbradedLoop) {
        const halfAbrade = isInHalfAbradedZone(x1000, y1000);
        if (halfAbrade > 0) {
          if (halfAbrade > 0.28) weatheredMask[idx] = 1;
          wearDip = 0.017 * halfAbrade;
        }
      } else if (!scenario.openSingleSurface) {
        const wAng = Math.atan2((y1000 - wearCy) / wearRy, (x1000 - wearCx) / wearRx);
        const wWob = 1 + 0.08 * Math.sin(wAng * 3 + 1.1);
        const wDist = Math.hypot(
          (x1000 - wearCx) / (wearRx * wWob),
          (y1000 - wearCy) / (wearRy * wWob),
        );
        if (wDist < 1.0) {
          weatheredMask[idx] = 1;
          const smoothWear = Math.cos(wDist * Math.PI * 0.5);
          // Stone is worn DOWN by ~0.016 units (subtractive concavity, never protruding)
          wearDip = 0.016 * smoothWear * smoothWear;
        }
      }

      // 3. Carved intaglio depth (always recessed below stone surface)
      const carve = strokeDepth[idx] * 0.028;

      // 4. Slender diagonal crack groove (subtractive V-fissure)
      let minCrackD = 1e9;
      for (let i = 0; i < crackPts.length - 1; i++) {
        const d = distToSegment(
          x1000,
          y1000,
          crackPts[i][0],
          crackPts[i][1],
          crackPts[i + 1][0],
          crackPts[i + 1][1],
        );
        if (d < minCrackD) minCrackD = d;
      }
      const crackJitter = (valueNoise(xn * 18, yn * 24) - 0.5) * 2.1;
      const crackD = Math.max(0, minCrackD + crackJitter);
      let crackDepth = 0;
      if (!scenario.openSingleSurface && crackD < 9.5) {
        crackDepth = 0.036 * Math.exp(-0.5 * Math.pow(crackD / 3.2, 2));
        if (crackD < 5.5) crackMask[idx] = 1;
      }

      // 5. Compact shallow spall basin (flaked-off stone layer, flat-bottomed depression)
      const sAng = Math.atan2(y1000 - spallCy, x1000 - spallCx);
      const sWobble = 1 + 0.13 * Math.cos(sAng * 4 - 0.5);
      const sDist = Math.hypot(
        (x1000 - spallCx) / (spallRx * sWobble),
        (y1000 - spallCy) / (spallRy * sWobble),
      );
      let spallDepth = 0;
      if (hasChippedVoid && sDist < 1.0) {
        const edge = Math.min(1, (1 - sDist) * 3.8);
        spallDepth = (0.017 + 0.004 * valueNoise(xn * 30, yn * 30)) * edge;
        if (sDist < 0.88) spallMask[idx] = 1;
      }

      // Every single anomaly is strictly SUBTRACTIVE (z <= bz)
      const totalLoss = wearDip + Math.max(carve, crackDepth, chipRimDepth) + spallDepth;
      localRelief[idx] = Math.max(carve, crackDepth) + spallDepth + chipRimDepth + Math.max(0, -microGrain);
      surfaceZ[idx] = bz - totalLoss + microGrain;
    }
  }

  const damages: DamageFeature[] = scenario.openSingleSurface
    ? []
    : scenario.halfAbradedLoop
      ? [
          {
            id: 'd_0001',
            kind: 'shallow_spall',
            label: '「張」字右半风化磨蚀区',
            channel: 'shallow_spall_candidates',
            bbox1000: [165, 728, 258, 895],
            polygon1000: [
              [170, 736],
              [248, 732],
              [256, 815],
              [248, 892],
              [168, 888],
              [162, 810],
            ],
            detectedBaseline: false,
            detectedOptimized: true,
            iouBaseline: 0.0,
            iouOptimized: 0.782,
            meanDepressionSigma: 4.1,
            note: '右半石皮剥蚀下凹约 0.34mm，「長」部刻痕归零（物理不可观测），左半「弓」留存完整残笔供 3D 反证。',
          },
          {
            id: 'd_0002',
            kind: 'shallow_spall',
            label: '「荒」字下半剥蚀磨平区',
            channel: 'shallow_spall_candidates',
            bbox1000: [522, 792, 686, 896],
            polygon1000: [
              [528, 798],
              [680, 795],
              [684, 886],
              [526, 890],
            ],
            detectedBaseline: false,
            detectedOptimized: true,
            iouBaseline: 0.0,
            iouOptimized: 0.746,
            meanDepressionSigma: 3.9,
            note: '下半石面表层剥落磨平，仅上半「艹」字头保留 0.34mm 凿痕。',
          },
          {
            id: 'd_0003',
            kind: 'suspected_crack',
            label: '列间纵斜细裂纹槽',
            channel: 'narrow_grooves',
            bbox1000: [248, 155, 312, 830],
            polygon1000: [
              [252, 162],
              [266, 162],
              [288, 495],
              [308, 822],
              [294, 822],
              [274, 495],
            ],
            detectedBaseline: true,
            detectedOptimized: true,
            iouBaseline: 0.347,
            iouOptimized: 0.642,
            strongSectionFraction: 0.94,
            medianWidthPx: 4.2,
            note: 'narrow_grooves 抑制字框并提取连续 V 型裂纹槽，与半残磨蚀区独立登记。',
          },
        ]
      : [
        {
          id: 'd_0001',
          kind: 'missing_surface',
          label: '右下残缺掉块空洞',
          channel: 'validity_hole',
          bbox1000: [730, 725, 938, 920],
          polygon1000: [
            [752, 748],
            [835, 730],
            [918, 760],
            [935, 835],
            [892, 912],
            [795, 915],
            [738, 845],
          ],
          detectedBaseline: true,
          detectedOptimized: true,
          iouBaseline: 0.876,
          iouOptimized: 0.889,
          note: '物理掉块造成的封闭无命中区（波及「露」字位）；verify_gap 确认原网格无细长三角面残留',
        },
        {
          id: 'd_0002',
          kind: 'suspected_crack',
          label: '纵斜细裂纹槽',
          channel: 'narrow_grooves',
          bbox1000: [248, 162, 312, 825],
          polygon1000: [
            [251, 165],
            [266, 165],
            [278, 325],
            [290, 495],
            [300, 650],
            [308, 820],
            [292, 820],
            [284, 650],
            [274, 495],
            [262, 325],
          ],
          detectedBaseline: true,
          detectedOptimized: true,
          iouBaseline: 0.347,
          iouOptimized: 0.642,
          strongSectionFraction: 0.94,
          medianWidthPx: 4.1,
          note: 'narrow_grooves 排除字框 + 折线重合度 NMS 去重 + 94% 横截面连续凹槽验证',
        },
        {
          id: 'd_0003',
          kind: 'shallow_spall',
          label: '底部表层浅剥落区',
          channel: 'shallow_spall_candidates',
          bbox1000: [380, 858, 558, 952],
          polygon1000: [
            [398, 874],
            [468, 860],
            [542, 878],
            [554, 914],
            [514, 946],
            [424, 948],
            [384, 912],
          ],
          detectedBaseline: false,
          detectedOptimized: true,
          iouBaseline: 0.0,
          iouOptimized: 0.724,
          meanDepressionSigma: 4.4,
          note: '新增 shallow_spall_candidates 独立减材通道召回（检测石面片状起皮剥落凹坑）',
        },
      ];

  return {
    scenario,
    width,
    height,
    physW,
    physH,
    baseZ,
    surfaceZ,
    localRelief,
    voidMask,
    crackMask,
    spallMask,
    weatheredMask,
    glyphMask,
    glyphs,
    damages,
  };
}

/**
 * Build a calibrated 3D pure-subtractive SteleField for any of the 15 Stele3D-Bench v2 specimens.
 */
export function buildCalibratedSpecimenField(spec: CalibratedSpecimenSpec): SteleField {
  const width = 240;
  const height = 312;
  const physW = 1.68;
  const physH = 2.24;

  const colXs = [738, 524, 308, 94];
  const rowYs = [120, 324, 528, 732];
  const boxW = 162;
  const boxH = 160;

  const [tbx0, tby0, tbx1, tby1] = spec.targetBbox1000;
  const tCx = (tbx0 + tbx1) * 0.5;
  const tCy = (tby0 + tby1) * 0.5;

  const glyphs: GlyphSlot[] = spec.inscription16.map((ch, idx) => {
    const col = Math.floor(idx / 4);
    const row = idx % 4;
    const x0 = colXs[col];
    const y0 = rowYs[row];
    const isTarget = idx === spec.targetSlotIdx;

    let condition: GlyphCondition = 'clear';
    let trueChar: string | null = ch;
    let carveDepthMm = 0.62;
    let halfAbrasion: 'right_half' | 'bottom_half' | undefined;

    if (isTarget) {
      trueChar = spec.trueChar;
      carveDepthMm = spec.carveDepthMm;
      if (
        spec.abrasionMode === 'right_half' ||
        spec.abrasionMode === 'left_half' ||
        spec.abrasionMode === 'diagonal_shear' ||
        spec.abrasionMode === 'center_pit_spall' ||
        spec.abrasionMode === 'corner_chip_partial'
      ) {
        condition = 'half_abraded';
        halfAbrasion = 'right_half';
      } else if (spec.abrasionMode === 'bottom_half' || spec.abrasionMode === 'top_half') {
        condition = 'half_abraded';
        halfAbrasion = 'bottom_half';
      } else if (
        spec.abrasionMode === 'shallow_weathered' ||
        spec.abrasionMode === 'ultra_shallow_weathered'
      ) {
        condition = 'weathered_shallow';
      } else if (spec.abrasionMode === 'full_abraded' || spec.trueChar === null) {
        condition = spec.abrasionMode === 'chipped_void' ? 'chipped_loss' : 'abraded_blank';
        trueChar = null;
        carveDepthMm = 0.0;
      } else {
        condition = 'clear';
      }
    }

    return {
      id: `g_${String(idx + 1).padStart(5, '0')}`,
      col,
      row,
      trueChar,
      condition,
      halfAbrasion,
      visibleHint: isTarget ? spec.visibleRadicalHint : undefined,
      contextTemplate: isTarget ? spec.contextTemplate : undefined,
      carveDepthMm,
      bbox1000: [x0, y0, x0 + boxW, y0 + boxH],
      initiallyMissed: isTarget && spec.abrasionMode !== 'none',
      faceCount:
        condition === 'abraded_blank' || condition === 'chipped_loss'
          ? 0
          : condition === 'half_abraded'
            ? 820 + ((idx * 71) % 180)
            : 1520 + ((idx * 131) % 620),
      sampleFaceId: 51000 + idx * 8821,
      barycentric: [0.312, 0.388],
    };
  });

  const glyphCanvas = document.createElement('canvas');
  glyphCanvas.width = width;
  glyphCanvas.height = height;
  const gctx = glyphCanvas.getContext('2d');
  const strokeDepth = new Float32Array(width * height);
  const glyphMask = new Uint8Array(width * height);

  const inAbrasion = (x1000: number, y1000: number): number => {
    const u = (x1000 - tbx0) / boxW;
    const v = (y1000 - tby0) / boxH;
    const insidePad = u > -0.09 && u < 1.09 && v > -0.09 && v < 1.09;
    if (!insidePad) return 0;

    if (spec.abrasionMode === 'right_half') {
      const splitX = tbx0 + boxW * 0.45 + 4.5 * Math.sin(y1000 * 0.05);
      if (x1000 > splitX) {
        return Math.max(0, Math.min(1, (x1000 - splitX) / 10));
      }
    } else if (spec.abrasionMode === 'left_half') {
      const splitX = tbx0 + boxW * 0.50 + 4.0 * Math.sin(y1000 * 0.05);
      if (x1000 < splitX) {
        return Math.max(0, Math.min(1, (splitX - x1000) / 10));
      }
    } else if (spec.abrasionMode === 'bottom_half') {
      const splitY = tby0 + boxH * 0.43 + 4.0 * Math.cos(x1000 * 0.055);
      if (y1000 > splitY) {
        return Math.max(0, Math.min(1, (y1000 - splitY) / 10));
      }
    } else if (spec.abrasionMode === 'top_half') {
      const splitY = tby0 + boxH * 0.52 + 4.0 * Math.cos(x1000 * 0.055);
      if (y1000 < splitY) {
        return Math.max(0, Math.min(1, (splitY - y1000) / 10));
      }
    } else if (spec.abrasionMode === 'diagonal_shear') {
      // 45-degree bottom-right stone slab delamination
      const diag = u + v - 1.04 + 0.04 * Math.sin((u - v) * 8);
      if (diag > 0) {
        return Math.max(0, Math.min(1, diag * 6.5));
      }
    } else if (spec.abrasionMode === 'center_pit_spall') {
      // Circular center delamination spall basin (~38% center area), preserving outer frame
      const r = Math.hypot((u - 0.5) / 0.34, (v - 0.5) / 0.34);
      if (r < 1.0) {
        return Math.max(0, Math.min(1, (1.0 - r) * 3.8));
      }
    } else if (spec.abrasionMode === 'full_abraded') {
      return 1.0;
    }
    return 0;
  };

  if (gctx) {
    gctx.fillStyle = '#000000';
    gctx.fillRect(0, 0, width, height);
    gctx.textAlign = 'center';
    gctx.textBaseline = 'middle';
    const fontSize = Math.round((boxH / 1000) * height * 0.8);
    gctx.font = `700 ${fontSize}px "Noto Serif SC", "Songti SC", "STSong", serif`;

    glyphs.forEach((g) => {
      if (!g.trueChar || g.carveDepthMm <= 0) return;
      const lum = Math.round(Math.min(1, g.carveDepthMm / 0.65) * 255);
      gctx.fillStyle = `rgb(${lum},${lum},${lum})`;
      const cx = ((g.bbox1000[0] + g.bbox1000[2]) * 0.5 * width) / 1000;
      const cy = ((g.bbox1000[1] + g.bbox1000[3]) * 0.5 * height) / 1000;
      gctx.fillText(g.trueChar, cx, cy + 1);
    });

    const img = gctx.getImageData(0, 0, width, height).data;
    for (let y = 1; y < height - 1; y++) {
      const y1000 = ((y + 0.5) / height) * 1000;
      for (let x = 1; x < width - 1; x++) {
        const x1000 = ((x + 0.5) / width) * 1000;
        let acc = 0;
        let wsum = 0;
        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            const w = dx === 0 && dy === 0 ? 4 : dx === 0 || dy === 0 ? 2 : 1;
            acc += (img[((y + dy) * width + (x + dx)) * 4] / 255) * w;
            wsum += w;
          }
        }
        let depth = acc / wsum;
        const abr = inAbrasion(x1000, y1000);
        if (abr > 0) depth *= Math.max(0, 1 - abr * 1.45);
        strokeDepth[y * width + x] = depth;
      }
    }

    glyphs.forEach((g, idx) => {
      const x0 = Math.floor((g.bbox1000[0] / 1000) * width);
      const x1 = Math.ceil((g.bbox1000[2] / 1000) * width);
      const y0 = Math.floor((g.bbox1000[1] / 1000) * height);
      const y1 = Math.ceil((g.bbox1000[3] / 1000) * height);
      for (let y = Math.max(0, y0); y < Math.min(height, y1); y++) {
        for (let x = Math.max(0, x0); x < Math.min(width, x1); x++) {
          if (strokeDepth[y * width + x] > 0.06) {
            glyphMask[y * width + x] = idx + 1;
          }
        }
      }
    });
  }

  const baseZ = new Float32Array(width * height);
  const surfaceZ = new Float32Array(width * height);
  const localRelief = new Float32Array(width * height);
  const voidMask = new Uint8Array(width * height);
  const crackMask = new Uint8Array(width * height);
  const spallMask = new Uint8Array(width * height);
  const weatheredMask = new Uint8Array(width * height);

  const crackSegs: [number, number, number, number][] = spec.hasThroughCrack
    ? [
        [tbx0 + 14, Math.max(60, tby0 - 160), tbx0 + 20, tby0 + 68],
        [tbx0 + 20, tby0 + 68, tbx0 + 30, Math.min(950, tby1 + 42)],
      ]
    : [
        [258, 165, 280, 495],
        [280, 495, 302, 820],
      ];

  const roughScale = (spec.roughnessMm / 0.022) * 0.0038;

  for (let y = 0; y < height; y++) {
    const yn = (y + 0.5) / height;
    const y1000 = yn * 1000;
    const wy = (0.5 - yn) * physH;

    for (let x = 0; x < width; x++) {
      const xn = (x + 0.5) / width;
      const x1000 = xn * 1000;
      const wx = (xn - 0.5) * physW;
      const idx = y * width + x;

      let curve = 0;
      if (spec.geometryProfile === 'cylindrical_arch') {
        curve = -spec.curvatureK * (wx * wx) - 0.018 * (wy * wy) + 0.045;
      } else if (spec.geometryProfile === 'saddle_warped') {
        curve = -spec.curvatureK * (wx * wx) + 0.036 * (wy * wy) + 0.015 * wx * wy;
      }
      const stoneWave = (fbm(xn * 5.1 + 2.1, yn * 6.2 + 0.9) - 0.5) * 0.01;
      const microGrain = (fbm(xn * 26.0, yn * 32.0) - 0.5) * roughScale;
      const bz = curve + stoneWave;
      baseZ[idx] = bz;

      if (spec.abrasionMode === 'chipped_void') {
        const vDist = Math.hypot((x1000 - tCx) / 96, (y1000 - tCy) / 92);
        if (vDist < 1.0) {
          voidMask[idx] = 1;
          surfaceZ[idx] = Number.NaN;
          localRelief[idx] = Number.NaN;
          continue;
        }
      } else if (spec.abrasionMode === 'corner_chip_partial') {
        // Real missing-surface chipped corner cutting off bottom-right ~34% of the target glyph
        const cornerCx = tbx1 - 12;
        const cornerCy = tby1 - 10;
        const cDist = Math.hypot((x1000 - cornerCx) / 92, (y1000 - cornerCy) / 90);
        if (cDist < 1.0) {
          voidMask[idx] = 1;
          surfaceZ[idx] = Number.NaN;
          localRelief[idx] = Number.NaN;
          continue;
        }
      }

      const abr = inAbrasion(x1000, y1000);
      if (abr > 0.25) {
        weatheredMask[idx] = 1;
        if (spec.abrasionMode === 'center_pit_spall') spallMask[idx] = 1;
      }
      const wearDip = 0.016 * abr;
      const carve = strokeDepth[idx] * 0.029;

      // Isolated 1-pixel acid-rain honeycomb pits (pure subtractive limestone pitting)
      let rainPit = 0;
      if (spec.hasRainPits) {
        const h = hash2(x * 1.37 + 19, y * 1.91 + 7);
        // Sparse isolated pits (~7% of stone cells, strictly separated by parity grid)
        if (x % 3 === 0 && y % 3 === 0 && h > 0.42) {
          rainPit = 0.0082 + (h - 0.42) * 0.0085;
        }
      }

      let minCrackD = 9999;
      for (const [ax, ay, bx, by] of crackSegs) {
        const d = distToSegment(x1000, y1000, ax, ay, bx, by);
        if (d < minCrackD) minCrackD = d;
      }
      let crackDepth = 0;
      if (minCrackD < 7.5) {
        crackDepth = 0.034 * Math.exp(-0.5 * Math.pow(minCrackD / 2.6, 2));
        if (minCrackD < 5.0) crackMask[idx] = 1;
      }

      const totalLoss = wearDip + Math.max(carve, crackDepth, rainPit);
      localRelief[idx] = Math.max(carve, crackDepth, rainPit) + Math.max(0, -microGrain);
      surfaceZ[idx] = bz - totalLoss + microGrain;
    }
  }

  const damages: DamageFeature[] = [];
  if (spec.abrasionMode === 'chipped_void' || spec.abrasionMode === 'corner_chip_partial') {
    damages.push({
      id: 'd_0001',
      kind: 'missing_surface',
      label:
        spec.abrasionMode === 'corner_chip_partial'
          ? `${spec.id} 右下角局部崩缺空洞`
          : `${spec.id} 整字崩落掉块空洞`,
      channel: 'validity_hole',
      bbox1000: spec.targetBbox1000,
      polygon1000: [
        [tbx0, tby0],
        [tbx1, tby0],
        [tbx1, tby1],
        [tbx0, tby1],
      ],
      detectedBaseline: true,
      detectedOptimized: true,
      iouBaseline: 0.72,
      iouOptimized: 0.91,
      note: spec.calibrationNote,
    });
  } else if (
    spec.abrasionMode === 'right_half' ||
    spec.abrasionMode === 'left_half' ||
    spec.abrasionMode === 'bottom_half' ||
    spec.abrasionMode === 'top_half' ||
    spec.abrasionMode === 'diagonal_shear' ||
    spec.abrasionMode === 'center_pit_spall'
  ) {
    damages.push({
      id: 'd_0001',
      kind: 'shallow_spall',
      label: `${spec.id} 减材剥蚀区 (${Math.round(spec.abradedFractionGt * 100)}%)`,
      channel: 'shallow_spall_candidates',
      bbox1000: spec.targetBbox1000,
      polygon1000: [
        [tbx0, tby0],
        [tbx1, tby0],
        [tbx1, tby1],
        [tbx0, tby1],
      ],
      detectedBaseline: false,
      detectedOptimized: true,
      iouBaseline: 0.0,
      iouOptimized: 0.81,
      note: spec.calibrationNote,
    });
  }
  if (spec.hasThroughCrack) {
    damages.push({
      id: 'd_0002',
      kind: 'suspected_crack',
      label: `${spec.id} 穿字斜向细裂纹`,
      channel: 'narrow_grooves',
      bbox1000: [tbx0, Math.max(60, tby0 - 150), tbx0 + 48, Math.min(950, tby1 + 40)],
      polygon1000: [
        [tbx0 + 8, Math.max(60, tby0 - 150)],
        [tbx0 + 24, Math.max(60, tby0 - 150)],
        [tbx0 + 38, Math.min(950, tby1 + 40)],
        [tbx0 + 22, Math.min(950, tby1 + 40)],
      ],
      detectedBaseline: true,
      detectedOptimized: true,
      iouBaseline: 0.35,
      iouOptimized: 0.68,
      note: '穿字细裂纹独立提取为 crack_excluded 通道，严禁在字形反证中被误计为竖向笔画。',
    });
  }

  return {
    scenario: {
      id: 'half_abraded_loop',
      name: `${spec.id} · ${spec.name}`,
      shortName: `${spec.id} 标定标本`,
      subtitle: `${spec.dynastyStyle} · ${spec.sourceText} · ${spec.calibrationSha}`,
      seedLabel: `Stele3D-Bench v3 (${spec.calibrationSha})`,
      curved: spec.geometryProfile !== 'flat_slab',
      abradedZone: spec.abrasionMode === 'full_abraded',
      openSingleSurface: false,
      halfAbradedLoop: spec.abradedFractionGt > 0 && spec.abradedFractionGt < 0.9,
      meshFaces: 460800,
      meshVertices: 231361,
      unitLabel: 'mm',
      description: spec.calibrationNote,
    },
    width,
    height,
    physW,
    physH,
    baseZ,
    surfaceZ,
    localRelief,
    voidMask,
    crackMask,
    spallMask,
    weatheredMask,
    glyphMask,
    glyphs,
    damages,
  };
}

/**
 * Sample a point (u, v) on the stele from an orthographic/oblique virtual camera.
 * Pure subtractive geometry: no floating occluders; oblique angles align with curved slopes
 * and fracture sidewalls to maximize local normal alignment and sub-mm relief contrast.
 */
export function sampleSteleRay(
  field: SteleField,
  u01: number,
  v01: number,
  yawDeg: number,
  pitchDeg: number,
  useBackPanel = false,
): {
  hit: boolean;
  isAliasScreened: boolean;
  isWeathered: boolean;
  isSpall: boolean;
  z: number;
  baseZ: number;
  relief: number;
  nx: number;
  ny: number;
  nz: number;
  viewDotN: number;
  faceId: number;
} {
  const { width, height, physW, physH, surfaceZ, baseZ, localRelief, weatheredMask, spallMask } = field;
  const uEff = useBackPanel ? 1 - u01 : u01;
  const px = Math.min(width - 1, Math.max(0, Math.floor(uEff * width)));
  const py = Math.min(height - 1, Math.max(0, Math.floor(v01 * height)));
  const idx = py * width + px;

  // Open-mesh back-panel alias check (元谧墓志)
  if (useBackPanel && field.scenario.openSingleSurface) {
    const borderDistinct = u01 < 0.035 || u01 > 0.965 || v01 < 0.03 || v01 > 0.97;
    if (!borderDistinct) {
      return {
        hit: true,
        isAliasScreened: true,
        isWeathered: false,
        isSpall: false,
        z: -surfaceZ[idx],
        baseZ: -baseZ[idx],
        relief: localRelief[idx],
        nx: 0,
        ny: 0,
        nz: 1,
        viewDotN: 1,
        faceId: idx * 2,
      };
    }
  }

  const z = surfaceZ[idx];
  if (!Number.isFinite(z)) {
    return {
      hit: false,
      isAliasScreened: false,
      isWeathered: false,
      isSpall: false,
      z: Number.NaN,
      baseZ: Number.NaN,
      relief: Number.NaN,
      nx: 0,
      ny: 0,
      nz: 1,
      viewDotN: 0,
      faceId: -1,
    };
  }

  const zL = px > 0 && Number.isFinite(surfaceZ[idx - 1]) ? surfaceZ[idx - 1] : z;
  const zR = px < width - 1 && Number.isFinite(surfaceZ[idx + 1]) ? surfaceZ[idx + 1] : z;
  const zU = py > 0 && Number.isFinite(surfaceZ[idx - width]) ? surfaceZ[idx - width] : z;
  const zD = py < height - 1 && Number.isFinite(surfaceZ[idx + width]) ? surfaceZ[idx + width] : z;
  const gx = (zR - zL) / ((2 * physW) / width);
  const gy = (zU - zD) / ((2 * physH) / height);
  const len = Math.hypot(gx, gy, 1);
  const nx = -gx / len;
  const ny = -gy / len;
  const nz = 1 / len;

  const yawRad = (yawDeg * Math.PI) / 180;
  const pitchRad = (pitchDeg * Math.PI) / 180;
  const vx = Math.sin(yawRad) * Math.cos(pitchRad);
  const vy = Math.sin(pitchRad);
  const vz = Math.cos(yawRad) * Math.cos(pitchRad);
  const viewDotN = Math.max(0, nx * vx + ny * vy + nz * vz);

  return {
    hit: true,
    isAliasScreened: false,
    isWeathered: weatheredMask[idx] === 1,
    isSpall: spallMask[idx] === 1,
    z,
    baseZ: baseZ[idx],
    relief: localRelief[idx],
    nx,
    ny,
    nz,
    viewDotN,
    faceId: idx * 2 + ((px + py) & 1),
  };
}

export interface SensorRenderOptions {
  mode: RenderMode;
  yawDeg: number;
  pitchDeg: number;
  azimuthDeg: number;
  elevationDeg: number;
  rect1000?: [number, number, number, number];
  localContrastBoost?: boolean; // High-sensitivity local detrended relief for weathered shallow strokes
  useBackPanel?: boolean;
}

/**
 * Renders authentic orthographic/oblique resampled Stele3D sensor imagery directly onto a Canvas.
 */
export function renderSensorCanvas(
  canvas: HTMLCanvasElement,
  field: SteleField,
  opts: SensorRenderOptions,
): void {
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  const W = canvas.width;
  const H = canvas.height;
  const img = ctx.createImageData(W, H);
  const data = img.data;

  const rect = opts.rect1000 ?? [0, 0, 1000, 1000];
  const u0 = rect[0] / 1000;
  const v0 = rect[1] / 1000;
  const du = (rect[2] - rect[0]) / 1000;
  const dv = (rect[3] - rect[1]) / 1000;

  const az = ((opts.mode === 'raking_light' ? opts.azimuthDeg : 35) * Math.PI) / 180;
  const el = ((opts.mode === 'raking_light' ? opts.elevationDeg : 62) * Math.PI) / 180;
  const lx = Math.cos(az) * Math.cos(el);
  const ly = Math.sin(az) * Math.cos(el);
  const lz = Math.sin(el);

  // Local relief dynamic range tightens on zoomed shallow slots (just like stele3d local_relief p05..p95!)
  const reliefScale = opts.localContrastBoost ? 0.0095 : 0.026;

  for (let y = 0; y < H; y++) {
    const v = v0 + ((y + 0.5) / H) * dv;
    for (let x = 0; x < W; x++) {
      const u = u0 + ((x + 0.5) / W) * du;
      const s = sampleSteleRay(field, u, v, opts.yawDeg, opts.pitchDeg, opts.useBackPanel);
      const p = (y * W + x) * 4;

      if (!s.hit) {
        if (opts.mode === 'validity') {
          // Magenta [230, 44, 150] = enclosed missing stone void in stele3d/geometry.py
          data[p] = 230;
          data[p + 1] = 44;
          data[p + 2] = 150;
          data[p + 3] = 255;
        } else {
          data[p] = 22;
          data[p + 1] = 25;
          data[p + 2] = 30;
          data[p + 3] = 255;
        }
        continue;
      }

      if (s.isAliasScreened) {
        data[p] = 111;
        data[p + 1] = 118;
        data[p + 2] = 132;
        data[p + 3] = 255;
        continue;
      }

      let r = 128;
      let g = 128;
      let b = 128;

      if (opts.mode === 'validity') {
        r = 226;
        g = 226;
        b = 226;
      } else if (opts.mode === 'height_layered') {
        // Height relative to local stone datum: deeper eroded/spall/carved zones drop into cool dark tones
        const dz = s.z - s.baseZ; // <= 0 everywhere (subtractive!)
        const norm = Math.max(0, Math.min(1, (dz + 0.036) / 0.04));
        if (dz < -0.022) {
          // Deep subtractive loss (crack / chipped rim / deep erosion) subtly tinted cool blue-slate
          r = Math.round(58 + norm * 80);
          g = Math.round(92 + norm * 90);
          b = Math.round(135 + norm * 75);
        } else {
          const v8 = Math.round((0.18 + 0.74 * norm) * 255);
          r = v8;
          g = v8;
          b = v8;
        }
      } else if (opts.mode === 'relief_local' || opts.mode === 'rubbing') {
        const metric = opts.mode === 'relief_local' ? s.relief : Math.max(0, s.baseZ - s.z);
        const norm = Math.max(0, Math.min(1, metric / reliefScale));
        const v8 = Math.round((0.93 - 0.84 * norm) * 255);
        r = v8;
        g = v8;
        b = v8;
      } else if (opts.mode === 'normal_rgb') {
        r = Math.round(Math.max(0, Math.min(1, s.nx * 0.5 + 0.5)) * 255);
        g = Math.round(Math.max(0, Math.min(1, s.ny * 0.5 + 0.5)) * 255);
        b = Math.round(Math.max(0, Math.min(1, s.nz * 0.5 + 0.5)) * 255);
      } else {
        // neutral or raking_light Lambertian reflectance on weathered limestone
        const ndotl = Math.max(0, s.nx * lx + s.ny * ly + s.nz * lz);
        const shade = Math.round((0.22 + 0.74 * ndotl) * 255);
        // Subtle natural mineral patina shift on weathered/spalled depressions (fresh exposed stone vs aged crust)
        if (s.isSpall) {
          r = Math.round(shade * 0.88);
          g = Math.round(shade * 0.87);
          b = Math.round(shade * 0.84);
        } else if (s.isWeathered) {
          r = Math.round(shade * 0.94);
          g = Math.round(shade * 0.93);
          b = Math.round(shade * 0.9);
        } else {
          r = shade;
          g = shade;
          b = shade;
        }
      }

      data[p] = r;
      data[p + 1] = g;
      data[p + 2] = b;
      data[p + 3] = 255;
    }
  }

  ctx.putImageData(img, 0, 0);
}

const ACTIVE_VIEW_CANDIDATES: [number, number][] = [
  [0, 0],
  [-28, 0],
  [28, 0],
  [0, -28],
  [0, 28],
  [-20, -15],
  [20, 15],
];

/**
 * Evaluate active virtual camera orientations for a curved / deeply chipped subtractive ROI.
 * On a curved stele flank or chipped bevel, aligning the camera closer to the local surface
 * normal recovers grazing stroke walls & maximizes cos(theta) without wasting preview pixels.
 */
export function runActiveViewNomination(
  field: SteleField,
  roi1000: [number, number, number, number],
  version: AgentEngineVersion,
): ActiveViewResult {
  const [x0, y0, x1, y1] = roi1000;
  const u0 = x0 / 1000;
  const v0 = y0 / 1000;
  const du = (x1 - x0) / 1000;
  const dv = (y1 - y0) / 1000;

  const evalPose = (
    yawDeg: number,
    pitchDeg: number,
    gridRes: number,
    stage: ActiveViewCandidate['stage'],
  ): ActiveViewCandidate => {
    const sampleN = Math.min(44, Math.max(20, Math.round(gridRes * 0.35)));
    let hits = 0;
    let grazingRecovered = 0;
    let normalAlignSum = 0;
    let contrastSum = 0;
    const totalSamples = sampleN * sampleN;

    for (let j = 0; j < sampleN; j++) {
      const v = v0 + ((j + 0.5) / sampleN) * dv;
      for (let i = 0; i < sampleN; i++) {
        const u = u0 + ((i + 0.5) / sampleN) * du;
        const ref = sampleSteleRay(field, u, v, 0, 0);
        const cur = sampleSteleRay(field, u, v, yawDeg, pitchDeg);
        if (!cur.hit) continue;
        hits++;
        normalAlignSum += cur.viewDotN;
        contrastSum += cur.relief * cur.viewDotN;
        // Count carved stroke walls or chipped bevel faces whose incidence angle improved over frontal 0°
        if (cur.viewDotN > ref.viewDotN + 0.035) {
          grazingRecovered++;
        }
      }
    }

    const grazingGain = grazingRecovered / Math.max(1, hits);
    const meanNormalCos = normalAlignSum / Math.max(1, hits);
    const hitFrac = hits / totalSamples;
    const strokeContrast = (contrastSum / Math.max(1, hits)) * 100;

    // Optimized score weights local normal alignment + grazing recovery; baseline relies mainly on raw angle sweep
    const score =
      version === 'optimized'
        ? grazingGain * 0.55 + meanNormalCos * 0.45 - 0.00018 * (Math.abs(yawDeg) + Math.abs(pitchDeg))
        : grazingGain * 0.72 + hitFrac * 0.25 - 0.0001 * (Math.abs(yawDeg) + Math.abs(pitchDeg));

    const aspect = Math.max(0.25, du / Math.max(dv, 1e-4));
    const pw = aspect >= 1 ? gridRes : Math.max(16, Math.round(gridRes * aspect));
    const ph = aspect >= 1 ? Math.max(16, Math.round(gridRes / aspect)) : gridRes;

    return {
      yawDeg,
      pitchDeg,
      grazingGainFraction: Number(grazingGain.toFixed(4)),
      normalAlignmentCos: Number(meanNormalCos.toFixed(4)),
      roiHitFraction: Number(hitFrac.toFixed(4)),
      effectiveStrokeContrast: Number(strokeContrast.toFixed(3)),
      previewPixels: pw * ph,
      stage,
      score: Number(score.toFixed(5)),
    };
  };

  const anchorPixels = 64 * 64;
  if (version === 'baseline') {
    const rows = ACTIVE_VIEW_CANDIDATES.map(([y, p]) => evalPose(y, p, 112, 'uniform_112'));
    rows.sort((a, b) => b.score - a.score);
    const totalPixels = rows.reduce((s, r) => s + r.previewPixels, 0) + anchorPixels;
    return {
      strategy: 'uniform_112px',
      candidates: rows,
      previewPixelsProcessed: totalPixels,
      totalInternalRasters: rows.length + 1,
      bestYawDeg: rows[0].yawDeg,
      bestPitchDeg: rows[0].pitchDeg,
      computeSavingPct: 0,
    };
  }

  // Optimized 2-stage coarse-to-fine: 64px coarse pass -> 112px fine pass on top-2 + (0,0)
  const coarse = ACTIVE_VIEW_CANDIDATES.map(([y, p]) => evalPose(y, p, 64, 'coarse_only'));
  const coarsePixels = coarse.reduce((s, r) => s + r.previewPixels, 0);
  coarse.sort((a, b) => b.score - a.score);

  const refineKeys = new Set<string>(['0,0']);
  coarse.slice(0, 2).forEach((c) => refineKeys.add(`${c.yawDeg},${c.pitchDeg}`));

  let refinedPixels = 0;
  let refinedCount = 0;
  const rows = coarse.map((c) => {
    const key = `${c.yawDeg},${c.pitchDeg}`;
    if (refineKeys.has(key)) {
      const fine = evalPose(c.yawDeg, c.pitchDeg, 112, 'refined_112');
      refinedPixels += fine.previewPixels;
      refinedCount++;
      return fine;
    }
    return c;
  });
  rows.sort((a, b) => b.score - a.score);

  const baselineEquivalent =
    ACTIVE_VIEW_CANDIDATES.map(([y, p]) => evalPose(y, p, 112, 'uniform_112')).reduce(
      (s, r) => s + r.previewPixels,
      0,
    ) + anchorPixels;
  const totalPixels = coarsePixels + refinedPixels + anchorPixels;
  const savingPct = Math.max(0, Math.round(((baselineEquivalent - totalPixels) / baselineEquivalent) * 100));

  return {
    strategy: 'coarse_to_fine_2stage',
    candidates: rows,
    previewPixelsProcessed: totalPixels,
    totalInternalRasters: ACTIVE_VIEW_CANDIDATES.length + refinedCount + 1,
    bestYawDeg: rows[0].yawDeg,
    bestPitchDeg: rows[0].pitchDeg,
    computeSavingPct: savingPct,
  };
}

/**
 * Sample a 1D orthogonal cross-section profile across the stele mesh (mirrors stele3d profile tool).
 */
export function sampleProfile1D(
  field: SteleField,
  p0: [number, number],
  p1: [number, number],
  samples = 72,
  yawDeg = 0,
): ProfilePoint[] {
  const pts: ProfilePoint[] = [];
  const totalDistMm =
    Math.hypot(((p1[0] - p0[0]) / 1000) * field.physW, ((p1[1] - p0[1]) / 1000) * field.physH) *
    100;

  for (let i = 0; i < samples; i++) {
    const t = i / (samples - 1);
    const u = (p0[0] + (p1[0] - p0[0]) * t) / 1000;
    const v = (p0[1] + (p1[1] - p0[1]) * t) / 1000;
    const s = sampleSteleRay(field, u, v, yawDeg, 0);
    pts.push({
      t,
      distMm: Number((t * totalDistMm).toFixed(2)),
      depthMm: s.hit ? Number((s.z * 100).toFixed(3)) : null,
      baseMm: s.hit ? Number((s.baseZ * 100).toFixed(3)) : null,
      reliefMm: s.hit ? Number(((s.baseZ - s.z) * 100).toFixed(3)) : null,
      faceId: s.faceId,
    });
  }
  return pts;
}
