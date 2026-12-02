import type {
  ActiveViewCandidate,
  ActiveViewResult,
  AgentEngineVersion,
  DamageFeature,
  GlyphSlot,
  ProfilePoint,
  RenderMode,
  ScenarioConfig,
  ScenarioId,
} from './types';

export const STELE_SCENARIOS: Record<ScenarioId, ScenarioConfig> = {
  curved_occluded: {
    id: 'curved_occluded',
    name: '曲碑遮挡 + 复合损伤',
    shortName: '曲碑遮挡',
    subtitle: 'Seed 181451 / 141919 · 弧面碑身 · 前景碎石遮挡 · 细裂纹 + 缺面 + 浅剥落',
    seedLabel: 'seed 181451 (--challenge-curved --cover-fragment)',
    curved: true,
    hasCoverFragment: true,
    eraseBehindCover: false,
    openSingleSurface: false,
    meshFaces: 460800,
    meshVertices: 231361,
    unitLabel: 'mm',
    description:
      '模拟真实曲面石碑在前景碎石遮挡两字（「收」「讓」）时的取证场景。优化后的去趋势局部基面门控使曲面同样支持双向斜视绕拍恢复，并新增浅剥落独立通道与粗到细主动视角规划。',
  },
  erased_control: {
    id: 'erased_control',
    name: '遮挡反事实擦除盲验',
    shortName: '反事实擦除',
    subtitle: 'Seed 181451 (--erase-behind-cover) · 物理擦除字位 · 零幻觉弃答验证',
    seedLabel: 'seed 181451 (--erase-behind-cover)',
    curved: true,
    hasCoverFragment: true,
    eraseBehindCover: true,
    openSingleSurface: false,
    meshFaces: 460800,
    meshVertices: 231361,
    unitLabel: 'mm',
    description:
      '与正例拥有完全一致的正面深度与遮挡石片，但石片后方的刻痕被物理移除。正面视角下二者深度逐像素等价；只有斜视绕拍才能提供几何反证，并强制模型输出 null 弃答而非上下文猜字。',
  },
  yuanmi_open_mesh: {
    id: 'yuanmi_open_mesh',
    name: '元谧墓志开放网格去重',
    shortName: '开放网格去重',
    subtitle: '999,999 面开放扫描 · 98.49% 正反共面 · 绕向判别与蓝灰叠影遮罩',
    seedLabel: 'Yuanmi Epitaph (mesh_3d3bae774a16)',
    curved: false,
    hasCoverFragment: false,
    eraseBehindCover: false,
    openSingleSurface: true,
    meshFaces: 999999,
    meshVertices: 624241,
    unitLabel: 'model_unit',
    description:
      '真实开放三角网格从背面也会穿透看到镜像正面铭文。宿主通过面绕向一致性（99.78% 正面朝外）锁定主面，并对背面叠影像素施加蓝灰遮罩，杜绝镜像重复登记。',
  },
};

// Classic 16-character inscription from stele3d test_director.py (vertical right-to-left)
const INSCRIPTION_CHARS = [
  '冬', '重', '張', '露',
  '龍', '收', '讓', '律',
  '張', '官', '盈', '出',
  '鳥', '邇', '殷', '翔',
];

export interface SteleField {
  scenario: ScenarioConfig;
  width: number;
  height: number;
  // Stele physical dimensions in normalized world units (width 1.6, height 2.0, thickness 0.24)
  physW: number;
  physH: number;
  baseZ: Float32Array; // Curved or flat underlying stone surface z(x,y)
  surfaceZ: Float32Array; // Actual stone z after carving, crack, spall; NaN in missing_surface void
  localRelief: Float32Array; // Positive values = recessed depressions (carving, crack, spall)
  coverMask: Uint8Array; // 1 where hovering foreground cover fragment projects frontally
  coverZ: Float32Array; // Foreground cover fragment front z (NaN outside cover)
  voidMask: Uint8Array; // 1 in missing-surface hole
  crackMask: Uint8Array; // 1 along narrow diagonal crack
  spallMask: Uint8Array; // 1 inside shallow spall basin
  glyphMask: Uint8Array; // 1..16 glyph slot index where strokes exist
  glyphs: GlyphSlot[];
  damages: DamageFeature[];
}

// Deterministic pseudo-random noise for micro-grain limestone surface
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

export function buildSteleField(scenarioId: ScenarioId): SteleField {
  const scenario = STELE_SCENARIOS[scenarioId];
  const width = 256;
  const height = 320;
  const physW = 1.6;
  const physH = 2.0;

  // Build glyph slots (vertical right-to-left: col 0 is rightmost x=735, col 3 is leftmost x=75)
  const colXs = [745, 530, 315, 100];
  const rowYs = [125, 330, 535, 740];
  const boxW = 148;
  const boxH = 142;

  const glyphs: GlyphSlot[] = INSCRIPTION_CHARS.map((ch, idx) => {
    const col = Math.floor(idx / 4);
    const row = idx % 4;
    const x0 = colXs[col];
    const y0 = rowYs[row];
    const occluded = scenario.hasCoverFragment && (idx === 5 || idx === 6); // 「收」 & 「讓」
    const trueChar = occluded && scenario.eraseBehindCover ? null : ch;
    return {
      id: `g_${String(idx + 1).padStart(5, '0')}`,
      col,
      row,
      trueChar,
      bbox1000: [x0, y0, x0 + boxW, y0 + boxH],
      occludedByCover: occluded,
      initiallyMissed: scenario.hasCoverFragment && idx === 5, // 「收」 initially missed -> proposed by grid_gaps
      faceCount: occluded && scenario.eraseBehindCover ? 0 : 1480 + ((idx * 173) % 860),
      sampleFaceId: 42180 + idx * 9431,
      barycentric: [
        Number((0.28 + ((idx * 19) % 37) * 0.01).toFixed(3)),
        Number((0.31 + ((idx * 13) % 29) * 0.01).toFixed(3)),
      ],
    };
  });

  // Rasterize high-contrast Chinese inscription onto an offscreen canvas
  const glyphCanvas = document.createElement('canvas');
  glyphCanvas.width = width;
  glyphCanvas.height = height;
  const gctx = glyphCanvas.getContext('2d');
  const strokeAlpha = new Float32Array(width * height);
  const glyphMask = new Uint8Array(width * height);

  if (gctx) {
    gctx.fillStyle = '#000000';
    gctx.fillRect(0, 0, width, height);
    gctx.fillStyle = '#ffffff';
    gctx.textAlign = 'center';
    gctx.textBaseline = 'middle';
    const fontSize = Math.round((boxH / 1000) * height * 0.8);
    gctx.font = `700 ${fontSize}px "Noto Serif SC", "Songti SC", "STSong", serif`;

    glyphs.forEach((g) => {
      if (!g.trueChar) return;
      const cx = ((g.bbox1000[0] + g.bbox1000[2]) * 0.5 * width) / 1000;
      const cy = ((g.bbox1000[1] + g.bbox1000[3]) * 0.5 * height) / 1000;
      gctx.fillText(g.trueChar, cx, cy + 1);
    });

    const img = gctx.getImageData(0, 0, width, height).data;
    // Soft V-carve bevel pass (3x3 weighted blur for realistic carved stroke walls)
    for (let y = 1; y < height - 1; y++) {
      for (let x = 1; x < width - 1; x++) {
        let acc = 0;
        let wsum = 0;
        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            const w = dx === 0 && dy === 0 ? 4 : dx === 0 || dy === 0 ? 2 : 1;
            acc += (img[((y + dy) * width + (x + dx)) * 4] / 255) * w;
            wsum += w;
          }
        }
        strokeAlpha[y * width + x] = acc / wsum;
      }
    }

    // Assign glyph slot index per pixel
    glyphs.forEach((g, idx) => {
      const x0 = Math.floor((g.bbox1000[0] / 1000) * width);
      const x1 = Math.ceil((g.bbox1000[2] / 1000) * width);
      const y0 = Math.floor((g.bbox1000[1] / 1000) * height);
      const y1 = Math.ceil((g.bbox1000[3] / 1000) * height);
      for (let y = Math.max(0, y0); y < Math.min(height, y1); y++) {
        for (let x = Math.max(0, x0); x < Math.min(width, x1); x++) {
          if (strokeAlpha[y * width + x] > 0.14) {
            glyphMask[y * width + x] = idx + 1;
          }
        }
      }
    });
  }

  const baseZ = new Float32Array(width * height);
  const surfaceZ = new Float32Array(width * height);
  const localRelief = new Float32Array(width * height);
  const coverMask = new Uint8Array(width * height);
  const coverZ = new Float32Array(width * height).fill(Number.NaN);
  const voidMask = new Uint8Array(width * height);
  const crackMask = new Uint8Array(width * height);
  const spallMask = new Uint8Array(width * height);

  // Damage geometries in normalized [0..1000] space
  const crackPts: [number, number][] = [
    [258, 175],
    [270, 325],
    [282, 495],
    [292, 650],
    [300, 815],
  ];

  // Missing surface void center around (890, 840) bottom-right margin / border damage
  const voidCx = 865;
  const voidCy = 885;
  const voidRx = 62;
  const voidRy = 48;

  // Shallow spall basin around (480, 895) bottom-middle outside glyph boxes
  const spallCx = 468;
  const spallCy = 905;
  const spallRx = 78;
  const spallRy = 38;

  // Foreground cover fragment covering 「收」(530..678, 330..472) & 「讓」(530..678, 535..677)
  const coverX0 = 496;
  const coverX1 = 696;
  const coverY0 = 304;
  const coverY1 = 696;

  for (let y = 0; y < height; y++) {
    const yn = (y + 0.5) / height; // 0 top .. 1 bottom
    const y1000 = yn * 1000;
    const wy = (0.5 - yn) * physH;

    for (let x = 0; x < width; x++) {
      const xn = (x + 0.5) / width; // 0 left .. 1 right
      const x1000 = xn * 1000;
      const wx = (xn - 0.5) * physW;
      const idx = y * width + x;

      // Subtle cylindrical bowing for curved stele (--challenge-curved)
      const curve = scenario.curved
        ? -0.095 * (wx * wx) - 0.022 * (wy * wy) + 0.042
        : 0.0;
      // Subtle limestone macro-undulation + fine weathering micro-grain
      const stoneWave = (fbm(xn * 5.2 + 1.3, yn * 6.4 + 0.7) - 0.5) * 0.012;
      const microGrain = (fbm(xn * 26.0, yn * 32.0) - 0.5) * 0.0045;
      const bz = curve + stoneWave;
      baseZ[idx] = bz;

      // 1. Missing-surface void hole (irregular polygonized ellipse)
      const vAng = Math.atan2(y1000 - voidCy, x1000 - voidCx);
      const vWobble = 1 + 0.14 * Math.sin(vAng * 3 + 0.8) + 0.08 * Math.cos(vAng * 5);
      const vDist =
        Math.hypot((x1000 - voidCx) / (voidRx * vWobble), (y1000 - voidCy) / (voidRy * vWobble));
      if (!scenario.openSingleSurface && vDist < 1.0) {
        voidMask[idx] = 1;
        surfaceZ[idx] = Number.NaN;
        localRelief[idx] = Number.NaN;
        continue;
      }

      // 2. Carved inscription depth (intaglio groove ~0.026 units deep)
      const carve = strokeAlpha[idx] * 0.028;

      // 3. Slender diagonal crack groove between col 2 & col 3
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
      const crackJitter = (valueNoise(xn * 18, yn * 24) - 0.5) * 2.2;
      const crackD = Math.max(0, minCrackD + crackJitter);
      let crackDepth = 0;
      if (!scenario.openSingleSurface && crackD < 9.5) {
        crackDepth = 0.036 * Math.exp(-0.5 * Math.pow(crackD / 3.4, 2));
        if (crackD < 5.5) crackMask[idx] = 1;
      }

      // 4. Compact shallow spall basin (outside glyph cells)
      const sAng = Math.atan2(y1000 - spallCy, x1000 - spallCx);
      const sWobble = 1 + 0.12 * Math.cos(sAng * 4 - 0.5);
      const sDist = Math.hypot(
        (x1000 - spallCx) / (spallRx * sWobble),
        (y1000 - spallCy) / (spallRy * sWobble),
      );
      let spallDepth = 0;
      if (!scenario.openSingleSurface && sDist < 1.0) {
        const edge = Math.min(1, (1 - sDist) * 3.5);
        spallDepth = (0.015 + 0.004 * valueNoise(xn * 30, yn * 30)) * edge;
        if (sDist < 0.88) spallMask[idx] = 1;
      }

      const depression = Math.max(carve, crackDepth) + spallDepth;
      localRelief[idx] = depression + Math.max(0, -microGrain);
      surfaceZ[idx] = bz - depression + microGrain;

      // 5. Detached foreground cover fragment hovering at z = bz + 0.24
      if (scenario.hasCoverFragment) {
        const cxMid = (coverX0 + coverX1) * 0.5;
        const cyMid = (coverY0 + coverY1) * 0.5;
        const rx = (coverX1 - coverX0) * 0.5;
        const ry = (coverY1 - coverY0) * 0.5;
        const ang = Math.atan2((y1000 - cyMid) / ry, (x1000 - cxMid) / rx);
        const edgeWobble = 0.94 + 0.09 * Math.sin(ang * 3 + 0.4) + 0.05 * Math.cos(ang * 5);
        const nx = (x1000 - cxMid) / (rx * edgeWobble);
        const ny = (y1000 - cyMid) / (ry * edgeWobble);
        // Superellipse stone shard footprint
        if (Math.pow(Math.abs(nx), 2.8) + Math.pow(Math.abs(ny), 2.8) <= 1.0) {
          coverMask[idx] = 1;
          const shardArch = 0.022 * Math.max(0, 1 - (nx * nx + ny * ny) * 0.55);
          coverZ[idx] = 0.24 + shardArch + microGrain * 1.4;
        }
      }
    }
  }

  const damages: DamageFeature[] = scenario.openSingleSurface
    ? []
    : [
        {
          id: 'd_0001',
          kind: 'missing_surface',
          label: '封闭缺面空洞',
          channel: 'validity_hole',
          bbox1000: [798, 832, 932, 938],
          polygon1000: [
            [812, 848],
            [865, 834],
            [922, 855],
            [930, 898],
            [882, 935],
            [815, 922],
            [802, 882],
          ],
          detectedBaseline: true,
          detectedOptimized: true,
          iouBaseline: 0.876,
          iouOptimized: 0.884,
          note: 'validity 封闭无命中连通块 + verify_gap 原网格无三角面反证通过',
        },
        {
          id: 'd_0002',
          kind: 'suspected_crack',
          label: '纵斜细裂纹槽',
          channel: 'narrow_grooves',
          bbox1000: [248, 172, 310, 820],
          polygon1000: [
            [251, 175],
            [266, 175],
            [278, 325],
            [290, 495],
            [300, 650],
            [308, 815],
            [292, 815],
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
          note: 'narrow_grooves + 折线重合度 NMS 去重 + 横截面连续性验证（94% 强截面）',
        },
        {
          id: 'd_0003',
          kind: 'shallow_spall',
          label: '底部浅层剥落区',
          channel: 'shallow_spall_candidates',
          bbox1000: [386, 864, 550, 946],
          polygon1000: [
            [402, 878],
            [468, 865],
            [536, 880],
            [548, 912],
            [510, 942],
            [426, 944],
            [388, 910],
          ],
          detectedBaseline: false,
          detectedOptimized: true,
          iouBaseline: 0.0,
          iouOptimized: 0.718,
          meanDepressionSigma: 4.3,
          note: '新增 shallow_spall_candidates 独立几何通道召回（基线仅靠裂槽与空洞漏检）',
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
    coverMask,
    coverZ,
    voidMask,
    crackMask,
    spallMask,
    glyphMask,
    glyphs,
    damages,
  };
}

/**
 * Ray-cast a point (u, v) on the stele from an oblique orthographic camera (yawDeg, pitchDeg).
 * When yawDeg != 0, rays pass obliquely beneath the detached foreground cover fragment!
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
  isCover: boolean;
  isAliasScreened: boolean;
  z: number;
  baseZ: number;
  relief: number;
  nx: number;
  ny: number;
  nz: number;
  faceId: number;
} {
  const { width, height, physW, physH, surfaceZ, baseZ, localRelief, coverMask, coverZ } = field;
  const uEff = useBackPanel ? 1 - u01 : u01;
  const px = Math.min(width - 1, Math.max(0, Math.floor(uEff * width)));
  const py = Math.min(height - 1, Math.max(0, Math.floor(v01 * height)));
  const idx = py * width + px;

  // Open-mesh back-panel alias check (元谧墓志)
  if (useBackPanel && field.scenario.openSingleSurface) {
    // 98.5% of back pixels hit the exact same source triangle as front
    const borderDistinct = u01 < 0.035 || u01 > 0.965 || v01 < 0.03 || v01 > 0.97;
    if (!borderDistinct) {
      return {
        hit: true,
        isCover: false,
        isAliasScreened: true,
        z: -surfaceZ[idx],
        baseZ: -baseZ[idx],
        relief: localRelief[idx],
        nx: 0,
        ny: 0,
        nz: 1,
        faceId: idx * 2,
      };
    }
  }

  // Check intersection with detached hovering cover fragment along oblique ray direction
  // Cover hovers at dz ≈ +0.24 above the base plane; oblique ray shifts entry point on cover plane by dx = tan(yaw)*dz
  if (field.scenario.hasCoverFragment && !useBackPanel) {
    const yawRad = (yawDeg * Math.PI) / 180;
    const pitchRad = (pitchDeg * Math.PI) / 180;
    const coverHeight = 0.24;
    const duCover = (Math.tan(yawRad) * coverHeight) / physW;
    const dvCover = (Math.tan(pitchRad) * coverHeight) / physH;
    const uc = uEff + duCover;
    const vc = v01 - dvCover;
    if (uc >= 0 && uc < 1 && vc >= 0 && vc < 1) {
      const cx = Math.min(width - 1, Math.max(0, Math.floor(uc * width)));
      const cy = Math.min(height - 1, Math.max(0, Math.floor(vc * height)));
      const cIdx = cy * width + cx;
      if (coverMask[cIdx]) {
        const zc = coverZ[cIdx];
        const zL = cx > 0 && coverMask[cIdx - 1] ? coverZ[cIdx - 1] : zc;
        const zR = cx < width - 1 && coverMask[cIdx + 1] ? coverZ[cIdx + 1] : zc;
        const zU = cy > 0 && coverMask[cIdx - width] ? coverZ[cIdx - width] : zc;
        const zD = cy < height - 1 && coverMask[cIdx + width] ? coverZ[cIdx + width] : zc;
        const gx = (zR - zL) / ((2 * physW) / width);
        const gy = (zU - zD) / ((2 * physH) / height);
        const len = Math.hypot(gx, gy, 1);
        return {
          hit: true,
          isCover: true,
          isAliasScreened: false,
          z: zc,
          baseZ: baseZ[idx],
          relief: 0,
          nx: -gx / len,
          ny: -gy / len,
          nz: 1 / len,
          faceId: 400000 + cIdx * 2,
        };
      }
    }
  }

  const z = surfaceZ[idx];
  if (!Number.isFinite(z)) {
    return {
      hit: false,
      isCover: false,
      isAliasScreened: false,
      z: Number.NaN,
      baseZ: Number.NaN,
      relief: Number.NaN,
      nx: 0,
      ny: 0,
      nz: 1,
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

  return {
    hit: true,
    isCover: false,
    isAliasScreened: false,
    z,
    baseZ: baseZ[idx],
    relief: localRelief[idx],
    nx: -gx / len,
    ny: -gy / len,
    nz: 1 / len,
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
  maskCoverToGrey?: boolean; // Mirrors director.slot_views masked_measured_slot!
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

  for (let y = 0; y < H; y++) {
    const v = v0 + ((y + 0.5) / H) * dv;
    for (let x = 0; x < W; x++) {
      const u = u0 + ((x + 0.5) / W) * du;
      const s = sampleSteleRay(field, u, v, opts.yawDeg, opts.pitchDeg, opts.useBackPanel);
      const p = (y * W + x) * 4;

      if (!s.hit) {
        if (opts.mode === 'validity') {
          // Magenta [230, 44, 150] = enclosed missing surface in stele3d/geometry.py!
          data[p] = 230;
          data[p + 1] = 44;
          data[p + 2] = 150;
          data[p + 3] = 255;
        } else {
          data[p] = 25;
          data[p + 1] = 28;
          data[p + 2] = 32;
          data[p + 3] = 255;
        }
        continue;
      }

      // Opposite-surface slate mask [111, 118, 132] matching stele3d/agent.py line 178!
      if (s.isAliasScreened) {
        data[p] = 111;
        data[p + 1] = 118;
        data[p + 2] = 132;
        data[p + 3] = 255;
        continue;
      }

      // Masked measured slot: exclude foreground cover pixels with neutral grey [134, 134, 134]
      if (opts.maskCoverToGrey && s.isCover) {
        data[p] = 134;
        data[p + 1] = 134;
        data[p + 2] = 134;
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
        if (s.isCover) {
          // Exact orange [232, 155, 51] from stele3d/geometry.py depth_layer()!
          r = 232;
          g = 155;
          b = 51;
        } else {
          const norm = Math.max(0, Math.min(1, (s.z - s.baseZ + 0.032) / 0.04));
          const v8 = Math.round((0.16 + 0.76 * norm) * 255);
          r = v8;
          g = v8;
          b = v8;
        }
      } else if (opts.mode === 'relief_local' || opts.mode === 'rubbing') {
        const metric = opts.mode === 'relief_local' ? s.relief : Math.max(0, s.baseZ - s.z);
        const norm = Math.max(0, Math.min(1, metric / 0.028));
        const v8 = s.isCover
          ? Math.round(168 + (s.nx * 0.4 + s.ny * 0.4) * 35)
          : Math.round((0.93 - 0.82 * norm) * 255);
        r = v8;
        g = v8;
        b = v8;
      } else if (opts.mode === 'normal_rgb') {
        r = Math.round(Math.max(0, Math.min(1, s.nx * 0.5 + 0.5)) * 255);
        g = Math.round(Math.max(0, Math.min(1, s.ny * 0.5 + 0.5)) * 255);
        b = Math.round(Math.max(0, Math.min(1, s.nz * 0.5 + 0.5)) * 255);
      } else {
        // neutral or raking_light Lambertian reflectance
        const ndotl = Math.max(0, s.nx * lx + s.ny * ly + s.nz * lz);
        const shade = Math.round((0.22 + 0.74 * ndotl) * 255);
        if (s.isCover) {
          // Slight mineral warmth shift to distinguish foreground shard visually
          r = Math.min(255, Math.round(shade * 1.04));
          g = Math.round(shade * 0.98);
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
  [-40, 0],
  [40, 0],
  [0, -40],
  [0, 40],
  [-30, -20],
  [30, 20],
];

/**
 * Live geometric simulation of stele3d/active_view.py nominate(), comparing
 * uniform 112px baseline vs. optimized 2-stage coarse-to-fine + foreshortening scoring.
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
    const sampleN = Math.min(48, Math.max(20, Math.round(gridRes * 0.35)));
    let hits = 0;
    let recovered = 0;
    let unexplored = 0;
    const totalSamples = sampleN * sampleN;

    for (let j = 0; j < sampleN; j++) {
      const v = v0 + ((j + 0.5) / sampleN) * dv;
      for (let i = 0; i < sampleN; i++) {
        const u = u0 + ((i + 0.5) / sampleN) * du;
        const ref = sampleSteleRay(field, u, v, 0, 0);
        const cur = sampleSteleRay(field, u, v, yawDeg, pitchDeg);
        if (!cur.hit) continue;
        hits++;
        if (!ref.hit) {
          unexplored++;
        } else if (ref.z - cur.z > 0.06) {
          // Delivered frontal view saw foreground cover; oblique view recovered deeper stone!
          recovered++;
        }
      }
    }

    const recFrac = recovered / totalSamples;
    const unexpFrac = unexplored / totalSamples;
    const hitFrac = hits / totalSamples;
    const foreshorteningCos =
      Math.cos((yawDeg * Math.PI) / 180) * Math.cos((pitchDeg * Math.PI) / 180);

    const score =
      version === 'optimized'
        ? recFrac * (0.85 + 0.15 * foreshorteningCos) +
          0.12 * unexpFrac -
          0.0001 * (Math.abs(yawDeg) + Math.abs(pitchDeg))
        : recFrac + 0.12 * unexpFrac - 0.0001 * (Math.abs(yawDeg) + Math.abs(pitchDeg));

    // Authentic pixel count mirroring stele3d's aspect-ratio scaled preview grid
    const aspect = Math.max(0.25, du / Math.max(dv, 1e-4));
    const pw = aspect >= 1 ? gridRes : Math.max(16, Math.round(gridRes * aspect));
    const ph = aspect >= 1 ? Math.max(16, Math.round(gridRes / aspect)) : gridRes;

    return {
      yawDeg,
      pitchDeg,
      occludedFraction: Number(recFrac.toFixed(4)),
      unexploredFraction: Number(unexpFrac.toFixed(4)),
      roiHitFraction: Number(hitFrac.toFixed(4)),
      foreshorteningCos: Number(foreshorteningCos.toFixed(4)),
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

  // Optimized 2-stage coarse-to-fine: 64px coarse pass on all 7, 112px refinement on top-2 + (0,0)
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
    100; // scale normalized units to ~160mm stele width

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
      isCover: s.isCover,
    });
  }
  return pts;
}
