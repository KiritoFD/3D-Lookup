import type { CalibratedSpecimenSpec } from './calibratedDataset36';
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
  severe_compound_damage: {
    id: 'severe_compound_damage',
    name: '重度复合残损残碑（崩角 · 裂网 · 起皮 · 淋蚀）',
    shortName: '重度复合残碑',
    subtitle: '左上斜向崩角 · 右下大块缺石 · 主支贯通裂纹网 · 多区阶梯剥落与雨水淋蚀',
    seedLabel: 'Stele3D Severe Compound Suite (Lanting-16)',
    curved: true,
    abradedZone: false,
    openSingleSurface: false,
    severeCompound: true,
    meshFaces: 524288,
    meshVertices: 263169,
    unitLabel: 'mm',
    description:
      '模拟长期露天风化的重度减材残损碑面：左上与右下两处边角崩断缺石，一条斜贯碑身的主裂隙衍生两条支裂纹，伴随三处阶梯状片状剥落盆地、大范围雨水淋蚀带与蜂窝麻点；全碑 16 字位中仅部分完整存留，其余分属崩缺、半残磨蚀与极浅风化状态。',
  },
  half_abraded_loop: {
    id: 'half_abraded_loop',
    name: '半字磨蚀闭环（千字文残碑 · 检索回碑反证）',
    shortName: '半字磨蚀闭环',
    subtitle: '「張」右半磨平留左「弓」·「荒」下半磨平留上「艹」· 文献检索回碑三维反证',
    seedLabel: 'Stele3D Half-Abraded Loop (QZW)',
    curved: true,
    abradedZone: false,
    openSingleSurface: false,
    halfAbradedLoop: true,
    meshFaces: 460800,
    meshVertices: 231361,
    unitLabel: 'mm',
    description:
      '真实减材半残碑面：「辰宿列張」中「張」字右半「長」经风化磨平（残深 0.00mm），左半「弓」存留 0.34mm 凿痕；「宇宙洪荒」中「荒」字下半剥蚀磨平、仅留上半「艹」。候选字检索后须投影回原始三维网格，同时检验留存刻痕吻合度与完好石面冲突率。',
  },
  weathered_damaged: {
    id: 'weathered_damaged',
    name: '残损风化曲碑（缺损 · 裂纹 · 剥落 · 浅刻）',
    shortName: '残损风化曲碑',
    subtitle: '弧面碑身 · 右下角崩落缺面 · 0.18mm 亚毫米浅刻 · 纵斜裂纹与表层剥落',
    seedLabel: 'Stele3D Subtractive Suite (curved + loss)',
    curved: true,
    abradedZone: false,
    openSingleSurface: false,
    meshFaces: 460800,
    meshVertices: 231361,
    unitLabel: 'mm',
    description:
      '碑身弧面与边缘长期风化：中段「收」「讓」二字磨蚀至 0.18mm 亚毫米浅槽，右下边角石块崩落形成缺面空洞，伴随列间纵斜主裂纹、支裂纹与底部片状剥落盆地。',
  },
  abraded_loss_control: {
    id: 'abraded_loss_control',
    name: '重度磨蚀无字对照（物理磨平盲验）',
    shortName: '磨蚀无字对照',
    subtitle: '中段刻痕完全磨平（0.00mm）· 原面截面反证无字 · 弃答边界验证',
    seedLabel: 'Stele3D Abraded Control (zero-relief)',
    curved: true,
    abradedZone: true,
    openSingleSurface: false,
    meshFaces: 460800,
    meshVertices: 231361,
    unitLabel: 'mm',
    description:
      '与风化曲碑保持相同弧度、裂纹与缺石空洞，但中段两个字位已彻底磨平（残深 0.00mm）。用于检验系统在高密局部重采样与一维截面测深后是否按约定返回空值，避免依据上下文强行补字。',
  },
  yuanmi_open_mesh: {
    id: 'yuanmi_open_mesh',
    name: '元谧墓志开放网格（单面扫描去重）',
    shortName: '元谧开放网格',
    subtitle: '999,999 面单层扫描 · 98.49% 正反共面 · 绕向判别与背面叠影屏蔽',
    seedLabel: 'Yuanmi Epitaph (mesh_3d3bae774a16)',
    curved: false,
    abradedZone: false,
    openSingleSurface: true,
    meshFaces: 999999,
    meshVertices: 624241,
    unitLabel: 'model_unit',
    description:
      '文物实扫中常见的单层开放网格：仅采集刻字正面且边缘存在自然缺口，从背面观察会透视正面镜像三角面。宿主依据绕向一致性（99.78%）锁定主面并屏蔽背面 102,388 叠影像素。',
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

// Lanting epigraphy 16 characters for severe compound damage scenario (vertical right-to-left)
const SEVERE_COMPOUND_CHARS = [
  '永', '和', '九', '年',
  '歲', '在', '癸', '丑',
  '暮', '春', '之', '初',
  '會', '于', '山', '陰',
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
  voidMask: Uint8Array; // 1 where stone is physically missing (broken corners + interior cavity + edge breaks)
  crackMask: Uint8Array; // 1 along narrow diagonal fracture network
  spallMask: Uint8Array; // 1 inside shallow delaminated spall basins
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

function distToPolyline(px: number, py: number, pts: [number, number][]): number {
  let minD = 1e9;
  for (let i = 0; i < pts.length - 1; i++) {
    const d = distToSegment(px, py, pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]);
    if (d < minD) minD = d;
  }
  return minD;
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

function isInSevereHalfAbradedZone(x1000: number, y1000: number): number {
  // Zone S1: Right half of 「初」 (g_00012, bbox [315, 740, 463, 882]) eroded smooth by laminar spall
  const wave1 = 5.5 * Math.sin(y1000 * 0.05 + 0.4) + 2.8 * Math.cos(y1000 * 0.13);
  const splitX = 382 + wave1;
  if (x1000 > splitX && x1000 < 485 && y1000 > 720 && y1000 < 905) {
    const dx = Math.min(1, (x1000 - splitX) / 14);
    const dyT = Math.min(1, (y1000 - 720) / 18);
    const dyB = Math.min(1, (905 - y1000) / 18);
    const dxR = Math.min(1, (485 - x1000) / 20);
    return Math.min(dx, dyT, dyB, dxR);
  }

  // Zone S2: Bottom half of 「陰」 (g_00016, bbox [100, 740, 248, 882]) abraded by rainwater runoff
  const wave2 = 6.0 * Math.sin(x1000 * 0.048 - 0.7) + 3.0 * Math.cos(x1000 * 0.11);
  const splitY = 804 + wave2;
  if (y1000 > splitY && y1000 < 915 && x1000 > 82 && x1000 < 268) {
    const dy = Math.min(1, (y1000 - splitY) / 15);
    const dxL = Math.min(1, (x1000 - 82) / 18);
    const dxR = Math.min(1, (268 - x1000) / 18);
    const dyB = Math.min(1, (915 - y1000) / 18);
    return Math.min(dy, dxL, dxR, dyB);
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

  const charSource = scenario.severeCompound
    ? SEVERE_COMPOUND_CHARS
    : scenario.halfAbradedLoop
      ? QZW_LOOP_CHARS
      : INSCRIPTION_CHARS;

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

    if (scenario.severeCompound) {
      if (idx === 3 || idx === 12) {
        // 「年」(bottom-right) and 「會」(top-left) physically broken away by corner fractures
        condition = 'chipped_loss';
        trueChar = null;
        carveDepthMm = 0.0;
        initiallyMissed = true;
      } else if (idx === 11) {
        // 「初」: Right half 「刀」 spalled away; left 「衤」 retains 0.34mm carved residue
        condition = 'half_abraded';
        halfAbrasion = 'right_half';
        trueChar = ch;
        carveDepthMm = 0.36;
        initiallyMissed = true;
        visibleHint = '左半衣字旁留存 0.34mm 刻痕，右半受片状起皮剥落磨平';
        contextTemplate = '歲在癸丑暮春之□';
      } else if (idx === 15) {
        // 「陰」: Lower half worn away by water wash; upper section retains partial strokes
        condition = 'half_abraded';
        halfAbrasion = 'bottom_half';
        trueChar = ch;
        carveDepthMm = 0.34;
        initiallyMissed = true;
        visibleHint = '上半留存浅刻残笔，下半受斜向淋蚀带磨平不可观测';
        contextTemplate = '暮春之初□于山□';
      } else if (idx === 5 || idx === 6 || idx === 7 || idx === 10 || idx === 13) {
        // Broad weathering wash & laminar spall border leave 0.16–0.24mm shallow grooves
        condition = 'weathered_shallow';
        trueChar = ch;
        carveDepthMm = idx === 6 || idx === 10 ? 0.16 : 0.22;
        initiallyMissed = idx === 6 || idx === 10;
      } else if (idx === 2) {
        carveDepthMm = 0.44;
      }
    } else if (scenario.halfAbradedLoop) {
      if (idx === 15) {
        // 「張」: Right half「長」abraded flat; left half「弓」retains 0.34mm carved residue
        condition = 'half_abraded';
        halfAbrasion = 'right_half';
        trueChar = ch;
        carveDepthMm = 0.38;
        initiallyMissed = true;
        visibleHint = '左半留存「弓」形折笔残痕（0.34mm），右半石面风化磨平无刻痕';
        contextTemplate = '日月盈昃辰宿列□';
      } else if (idx === 7) {
        // 「荒」: Bottom half「巟」abraded flat; top half「艹」retains 0.36mm carved residue
        condition = 'half_abraded';
        halfAbrasion = 'bottom_half';
        trueChar = ch;
        carveDepthMm = 0.38;
        initiallyMissed = true;
        visibleHint = '上半留存「艹」字头横竖残笔（0.34mm），下半石面剥蚀磨平不可观测';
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

  // Rasterize carved strokes onto offscreen canvas (browser), or deterministic fallback (Node unit tests)
  const strokeDepth = new Float32Array(width * height);
  const glyphMask = new Uint8Array(width * height);

  if (typeof document !== 'undefined') {
    const glyphCanvas = document.createElement('canvas');
    glyphCanvas.width = width;
    glyphCanvas.height = height;
    const gctx = glyphCanvas.getContext('2d');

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
          if (scenario.halfAbradedLoop) {
            const abrade = isInHalfAbradedZone(x1000, y1000);
            if (abrade > 0) depth *= Math.max(0, 1 - abrade * 1.45);
          } else if (scenario.severeCompound) {
            const abrade = isInSevereHalfAbradedZone(x1000, y1000);
            if (abrade > 0) depth *= Math.max(0, 1 - abrade * 1.45);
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
  } else {
    // Deterministic headless fallback for Node unit tests
    glyphs.forEach((g, idx) => {
      if (!g.trueChar || g.carveDepthMm <= 0) return;
      const x0 = Math.floor(((g.bbox1000[0] + 24) / 1000) * width);
      const x1 = Math.ceil(((g.bbox1000[2] - 24) / 1000) * width);
      const y0 = Math.floor(((g.bbox1000[1] + 24) / 1000) * height);
      const y1 = Math.ceil(((g.bbox1000[3] - 24) / 1000) * height);
      const midX = Math.floor((x0 + x1) * 0.5);
      const midY = Math.floor((y0 + y1) * 0.5);
      const dVal = Math.min(1, g.carveDepthMm / 0.65);
      for (let y = Math.max(0, y0); y < Math.min(height, y1); y++) {
        for (let x = Math.max(0, x0); x < Math.min(width, x1); x++) {
          if (Math.abs(x - midX) <= 2 || Math.abs(y - midY) <= 2) {
            strokeDepth[y * width + x] = dVal;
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

  // Fracture crack networks (strictly subtractive V-fissures)
  const standardCrackPts: [number, number][] = [
    [258, 165],
    [270, 325],
    [282, 495],
    [292, 650],
    [300, 820],
  ];
  const standardBranchPts: [number, number][] = [
    [282, 495],
    [240, 560],
    [195, 622],
    [142, 668],
  ];

  // Severe compound scenario: long diagonal primary fault + 2 jagged splinter branches
  const severeMainCrack: [number, number][] = [
    [825, 42],
    [762, 168],
    [704, 295],
    [622, 430],
    [538, 548],
    [452, 672],
    [348, 792],
    [264, 922],
    [212, 995],
  ];
  const severeBranchA: [number, number][] = [
    [622, 430],
    [520, 448],
    [422, 476],
    [318, 498],
    [215, 515],
  ];
  const severeBranchB: [number, number][] = [
    [452, 672],
    [535, 725],
    [622, 772],
    [706, 822],
  ];

  // Standard missing-surface chipped cavity at bottom-right (breaks into 「露」 slot & margin)
  const voidCx = 835;
  const voidCy = 825;
  const voidRx = 92;
  const voidRy = 86;

  // Standard shallow spall basin
  const spallCx = 468;
  const spallCy = 905;
  const spallRx = 82;
  const spallRy = 42;

  // Standard weathered erosion trough covering middle column slots 「收」 & 「讓」
  const wearCx = 604;
  const wearCy = 502;
  const wearRx = 98;
  const wearRy = 205;

  // Severe compound multi-zone spall basins: [cx, cy, rx, ry, rotRad, depth]
  const severeSpalls: [number, number, number, number, number, number][] = [
    [572, 342, 108, 78, 0.25, 0.023],
    [472, 816, 90, 70, -0.15, 0.024],
    [682, 622, 86, 62, 0.42, 0.019],
    [235, 456, 76, 56, -0.35, 0.018],
  ];

  const isSevere = Boolean(scenario.severeCompound);
  const hasChippedVoid = !scenario.openSingleSurface && !scenario.halfAbradedLoop;

  for (let y = 0; y < height; y++) {
    const yn = (y + 0.5) / height;
    const y1000 = yn * 1000;
    const wy = (0.5 - yn) * physH;

    for (let x = 0; x < width; x++) {
      const xn = (x + 0.5) / width;
      const x1000 = xn * 1000;
      const wx = (xn - 0.5) * physW;
      const idx = y * width + x;

      // Cylindrical arch curvature + subtle geological bedding strata
      const curve = scenario.curved
        ? -0.105 * (wx * wx) - 0.02 * (wy * wy) + 0.048
        : 0.0;
      const strataWave = Math.sin((yn * 18.0 + xn * 2.2) + fbm(xn * 4.0, yn * 4.0) * 2.4) * 0.0022;
      const stoneWave = (fbm(xn * 5.2 + 1.3, yn * 6.4 + 0.7) - 0.5) * (isSevere ? 0.016 : 0.011);
      const microGrain = (fbm(xn * 28.0, yn * 34.0) - 0.5) * (isSevere ? 0.0056 : 0.0042);
      const bz = curve + stoneWave + strataWave;
      baseZ[idx] = bz;

      // 1. Subtractive missing-surface chipped cavities & broken corners (no stone triangles present)
      let isMissingStone = false;
      let chipRimDepth = 0;

      if (isSevere) {
        // (a) Upper-left diagonal fractured corner break (destroys corner + top-left glyph 「會」)
        const ulNoise = (fbm(xn * 11.0 + 3.2, yn * 11.0 + 1.4) - 0.5) * 68;
        const ulMetric = x1000 * 0.92 + y1000 * 0.88 + ulNoise;
        if (ulMetric < 342) {
          isMissingStone = true;
        } else if (ulMetric < 392) {
          const t = 1 - (ulMetric - 342) / 50;
          chipRimDepth = Math.max(chipRimDepth, 0.032 * t * t);
        }

        // (b) Bottom-right large ragged stone loss (breaks corner + 「年」 + lower margin)
        const brAng = Math.atan2(y1000 - 855, x1000 - 865);
        const brWob = 1 + 0.19 * Math.sin(brAng * 4 + 0.8) + 0.11 * Math.cos(brAng * 7 - 0.4);
        const brDist = Math.hypot((x1000 - 865) / (155 * brWob), (y1000 - 855) / (165 * brWob));
        if (brDist < 1.0) {
          isMissingStone = true;
        } else if (brDist < 1.28) {
          const t = 1 - (brDist - 1.0) / 0.28;
          chipRimDepth = Math.max(chipRimDepth, 0.03 * t * t);
        }

        // (c) Left-edge & bottom-left ragged weathered chipping notches
        const leftEdgeNoise = (fbm(xn * 14 + 5.1, yn * 16 + 2.3) - 0.5) * 42;
        if (x1000 < 26 + Math.max(0, leftEdgeNoise) && y1000 > 460 && y1000 < 710) {
          isMissingStone = true;
        } else if (x1000 < 48 + Math.max(0, leftEdgeNoise) && y1000 > 445 && y1000 < 725) {
          const t = Math.max(0, 1 - (x1000 - (26 + Math.max(0, leftEdgeNoise))) / 22);
          chipRimDepth = Math.max(chipRimDepth, 0.022 * t * t);
        }

        const rightTopChip = Math.hypot((x1000 - 982) / 58, (y1000 - 270) / 86);
        const rtWob = 1 + 0.16 * Math.sin(y1000 * 0.08);
        if (rightTopChip < 0.92 * rtWob) {
          isMissingStone = true;
        } else if (rightTopChip < 1.2 * rtWob) {
          const t = 1 - (rightTopChip - 0.92 * rtWob) / (0.28 * rtWob);
          chipRimDepth = Math.max(chipRimDepth, 0.02 * t * t);
        }
      } else if (hasChippedVoid) {
        const vAng = Math.atan2(y1000 - voidCy, x1000 - voidCx);
        const vWobble = 1 + 0.16 * Math.sin(vAng * 3 + 0.6) + 0.09 * Math.cos(vAng * 5 - 0.3);
        const vDist = Math.hypot(
          (x1000 - voidCx) / (voidRx * vWobble),
          (y1000 - voidCy) / (voidRy * vWobble),
        );
        if (vDist < 1.0) {
          isMissingStone = true;
        } else if (vDist < 1.24) {
          const rimT = 1 - (vDist - 1.0) / 0.24;
          chipRimDepth = 0.024 * rimT * rimT;
        }

        // Subtle realistic perimeter edge chips along upper-left & bottom-left slab edge
        const ulEdge = x1000 + y1000 + (fbm(xn * 14, yn * 14) - 0.5) * 32;
        if (ulEdge < 88) {
          isMissingStone = true;
        } else if (ulEdge < 118) {
          const t = 1 - (ulEdge - 88) / 30;
          chipRimDepth = Math.max(chipRimDepth, 0.018 * t * t);
        }
      }

      if (isMissingStone) {
        voidMask[idx] = 1;
        surfaceZ[idx] = Number.NaN;
        localRelief[idx] = Number.NaN;
        continue;
      }

      // 2. Subtractive surface weathering depression (always worn DOWN into stone)
      let wearDip = 0;
      if (isSevere) {
        // Broad oblique rainwater weathering wash across center-lower stele
        const washCoord = (x1000 - 480) * 0.48 + (y1000 - 610) * 0.88;
        const washNoise = (fbm(xn * 6.5 + 1.8, yn * 7.5 + 0.4) - 0.5) * 140;
        const washDist = Math.abs(washCoord + washNoise) / 230;
        if (washDist < 1.0 && y1000 > 310 && x1000 > 120 && x1000 < 780) {
          const wSmooth = Math.cos(washDist * Math.PI * 0.5);
          wearDip = Math.max(wearDip, 0.019 * wSmooth * wSmooth);
        }
        // Specific half-abraded masks on 「初」 & 「陰」
        const halfAbr = isInSevereHalfAbradedZone(x1000, y1000);
        if (halfAbr > 0) {
          if (halfAbr > 0.26) weatheredMask[idx] = 1;
          wearDip = Math.max(wearDip, 0.021 * halfAbr);
        }
        // Vertical rainwater runoff channels down upper face
        const streak = Math.sin(x1000 * 0.042 + fbm(xn * 7, yn * 3) * 3.0);
        if (streak > 0.62 && y1000 < 540) {
          const st = ((streak - 0.62) / 0.38) * Math.max(0, 1 - y1000 / 560);
          wearDip += 0.0055 * st;
        }
      } else if (scenario.halfAbradedLoop) {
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
          wearDip = 0.016 * smoothWear * smoothWear;
        }
      }

      // 3. Carved intaglio depth (recessed below local stone surface)
      const carve = strokeDepth[idx] * 0.028;

      // 4. Fracture crack networks (subtractive V-fissures with jagged mineral jitter)
      let crackDepth = 0;
      if (!scenario.openSingleSurface) {
        const jitter = (fbm(xn * 22 + 0.7, yn * 26 + 1.9) - 0.5) * 4.8;
        if (isSevere) {
          const dMain = Math.max(0, distToPolyline(x1000, y1000, severeMainCrack) + jitter);
          const dBrA = Math.max(0, distToPolyline(x1000, y1000, severeBranchA) + jitter * 0.8);
          const dBrB = Math.max(0, distToPolyline(x1000, y1000, severeBranchB) + jitter * 0.8);
          if (dMain < 14.0) {
            // Wide, deep stepped main fracture
            const core = 0.048 * Math.exp(-0.5 * Math.pow(dMain / 4.2, 2));
            const shoulder = 0.014 * Math.exp(-0.5 * Math.pow(dMain / 9.5, 2));
            crackDepth = Math.max(crackDepth, core + shoulder);
            if (dMain < 7.2) crackMask[idx] = 1;
          }
          const dBranch = Math.min(dBrA, dBrB);
          if (dBranch < 8.5) {
            crackDepth = Math.max(crackDepth, 0.03 * Math.exp(-0.5 * Math.pow(dBranch / 2.6, 2)));
            if (dBranch < 4.8) crackMask[idx] = 1;
          }
        } else {
          const dMain = Math.max(0, distToPolyline(x1000, y1000, standardCrackPts) + jitter * 0.55);
          if (dMain < 9.5) {
            crackDepth = Math.max(crackDepth, 0.036 * Math.exp(-0.5 * Math.pow(dMain / 3.2, 2)));
            if (dMain < 5.5) crackMask[idx] = 1;
          }
          if (!scenario.halfAbradedLoop) {
            const dBr = Math.max(0, distToPolyline(x1000, y1000, standardBranchPts) + jitter * 0.55);
            if (dBr < 6.5) {
              crackDepth = Math.max(crackDepth, 0.022 * Math.exp(-0.5 * Math.pow(dBr / 2.1, 2)));
              if (dBr < 3.8) crackMask[idx] = 1;
            }
          }
        }
      }

      // 5. Stepped laminar spall basins (flaked-off stone layers)
      let spallDepth = 0;
      if (isSevere) {
        for (const [scx, scy, srx, sry, rot, sDep] of severeSpalls) {
          const dx = x1000 - scx;
          const dy = y1000 - scy;
          const cr = Math.cos(rot);
          const sr = Math.sin(rot);
          const rx = dx * cr - dy * sr;
          const ry = dx * sr + dy * cr;
          const ang = Math.atan2(ry, rx);
          const wob =
            1 +
            0.16 * Math.sin(ang * 3 + scx * 0.01) +
            0.1 * Math.cos(ang * 5 - scy * 0.01);
          const sd = Math.hypot(rx / (srx * wob), ry / (sry * wob));
          if (sd < 1.0) {
            // Two-tier flaky limestone ledge
            const outerStep = Math.min(1, (1 - sd) * 4.5);
            const innerStep = sd < 0.62 ? Math.min(1, (0.62 - sd) * 5.0) * 0.45 : 0;
            const dHere = (sDep * (0.72 * outerStep + innerStep)) * (0.85 + 0.3 * valueNoise(xn * 26, yn * 26));
            if (dHere > spallDepth) spallDepth = dHere;
            if (sd < 0.88) spallMask[idx] = 1;
          }
        }
      } else if (hasChippedVoid) {
        const sAng = Math.atan2(y1000 - spallCy, x1000 - spallCx);
        const sWobble = 1 + 0.13 * Math.cos(sAng * 4 - 0.5);
        const sDist = Math.hypot(
          (x1000 - spallCx) / (spallRx * sWobble),
          (y1000 - spallCy) / (spallRy * sWobble),
        );
        if (sDist < 1.0) {
          const edge = Math.min(1, (1 - sDist) * 3.8);
          spallDepth = (0.018 + 0.004 * valueNoise(xn * 30, yn * 30)) * edge;
          if (sDist < 0.88) spallMask[idx] = 1;
        }
      }

      // 6. Subtractive acid-rain & salt-crystallization pitting (concentrated in severe & weathered zones)
      let pitDepth = 0;
      if (isSevere) {
        const pNoise = valueNoise(xn * 42 + 4.3, yn * 52 + 8.1);
        if (pNoise > 0.78) {
          const pt = (pNoise - 0.78) / 0.22;
          pitDepth = 0.011 * pt * pt;
        }
      } else if (hasChippedVoid && y1000 > 620 && x1000 < 450) {
        const pNoise = valueNoise(xn * 46 + 1.9, yn * 54 + 3.7);
        if (pNoise > 0.84) {
          const pt = (pNoise - 0.84) / 0.16;
          pitDepth = 0.007 * pt * pt;
        }
      }

      // Every single anomaly is strictly SUBTRACTIVE (z <= bz + microGrain)
      const totalLoss = wearDip + Math.max(carve, crackDepth, chipRimDepth, pitDepth) + spallDepth;
      localRelief[idx] =
        Math.max(carve, crackDepth, pitDepth) + spallDepth + chipRimDepth + Math.max(0, -microGrain);
      surfaceZ[idx] = bz - totalLoss + microGrain;
    }
  }

  const damages: DamageFeature[] = scenario.openSingleSurface
    ? []
    : isSevere
      ? [
          {
            id: 'd_0001',
            kind: 'missing_surface',
            label: '左上边角斜向崩断缺石',
            channel: 'validity_hole',
            bbox1000: [0, 0, 310, 345],
            polygon1000: [
              [8, 8],
              [302, 8],
              [224, 152],
              [125, 255],
              [8, 338],
            ],
            detectedBaseline: true,
            detectedOptimized: true,
            iouBaseline: 0.834,
            iouOptimized: 0.912,
            note: '左上碑角斜向崩落波及「會」字位，verify_gap 在原网格中确认缺石边界无遗漏三角面。',
          },
          {
            id: 'd_0002',
            kind: 'missing_surface',
            label: '右下大块崩缺掉块空洞',
            channel: 'validity_hole',
            bbox1000: [705, 685, 995, 995],
            polygon1000: [
              [740, 720],
              [875, 690],
              [990, 735],
              [992, 990],
              [760, 990],
              [710, 860],
            ],
            detectedBaseline: true,
            detectedOptimized: true,
            iouBaseline: 0.858,
            iouOptimized: 0.904,
            note: '右下角大面积缺石摧毁「年」字位及边沿，周边形成阶梯状崩裂斜壁。',
          },
          {
            id: 'd_0003',
            kind: 'suspected_crack',
            label: '贯穿斜裂主缝与分叉支裂网',
            channel: 'narrow_grooves',
            bbox1000: [208, 42, 835, 995],
            polygon1000: [
              [816, 44],
              [836, 52],
              [632, 434],
              [464, 678],
              [274, 926],
              [224, 992],
              [206, 984],
              [336, 788],
              [526, 542],
              [696, 288],
            ],
            detectedBaseline: true,
            detectedOptimized: true,
            iouBaseline: 0.362,
            iouOptimized: 0.695,
            strongSectionFraction: 0.96,
            medianWidthPx: 6.4,
            note: 'narrow_grooves 采用双向折线 NMS 分离主斜裂与两条支裂，防止交叉裂隙相互抑制或误入字划。',
          },
          {
            id: 'd_0004',
            kind: 'shallow_spall',
            label: '中上阶梯状片状剥落盆地',
            channel: 'shallow_spall_candidates',
            bbox1000: [460, 260, 686, 426],
            polygon1000: [
              [472, 315],
              [572, 264],
              [678, 310],
              [668, 392],
              [558, 422],
              [466, 378],
            ],
            detectedBaseline: false,
            detectedOptimized: true,
            iouBaseline: 0.0,
            iouOptimized: 0.768,
            meanDepressionSigma: 4.8,
            note: '石灰岩层理受冻融剥离形成双阶浅盆，波及「在」「癸」周边石面。',
          },
          {
            id: 'd_0005',
            kind: 'shallow_spall',
            label: '下中大片起皮剥蚀区（侵及「初」右半）',
            channel: 'shallow_spall_candidates',
            bbox1000: [308, 702, 548, 892],
            polygon1000: [
              [318, 755],
              [426, 706],
              [538, 745],
              [542, 848],
              [430, 888],
              [314, 842],
            ],
            detectedBaseline: false,
            detectedOptimized: true,
            iouBaseline: 0.0,
            iouOptimized: 0.794,
            meanDepressionSigma: 5.1,
            note: '大片表层剥落抹平「初」字右半「刀」部，左半衣字旁仍保留 0.34mm 刻痕可供三维反证。',
          },
        ]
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
              note: '右半石皮剥蚀下凹约 0.34mm，「長」部刻痕归零，左半「弓」留存残笔供三维反证。',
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
              note: '物理掉块造成的封闭无命中区（波及「露」字位）；verify_gap 确认原网格无细长三角面残留。',
            },
            {
              id: 'd_0002',
              kind: 'suspected_crack',
              label: '纵斜细裂纹与侧向支裂',
              channel: 'narrow_grooves',
              bbox1000: [142, 162, 312, 825],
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
              note: 'narrow_grooves 排除字框并采用折线重合度 NMS 去重，94% 横截面支持连续 V 型凹槽。',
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
              note: 'shallow_spall_candidates 独立减材通道检出石面片状起皮剥落凹坑。',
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
      seedLabel: `Stele3D-Bench v4 (${spec.calibrationSha})`,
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
  isCrack: boolean;
  z: number;
  baseZ: number;
  relief: number;
  nx: number;
  ny: number;
  nz: number;
  viewDotN: number;
  faceId: number;
} {
  const { width, height, physW, physH, surfaceZ, baseZ, localRelief, weatheredMask, spallMask, crackMask } =
    field;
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
        isCrack: false,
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
      isCrack: false,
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
    isCrack: crackMask[idx] === 1,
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

  // Local relief dynamic range tightens on zoomed shallow slots (just like stele3d local_relief p05..p95)
  const reliefScale = opts.localContrastBoost ? 0.0095 : 0.026;
  const isSevere = Boolean(field.scenario.severeCompound);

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
          data[p] = 20;
          data[p + 1] = 19;
          data[p + 2] = 18;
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
        const dz = s.z - s.baseZ; // <= 0 everywhere (subtractive)
        const norm = Math.max(0, Math.min(1, (dz + 0.042) / 0.046));
        if (dz < -0.024) {
          r = Math.round(62 + norm * 78);
          g = Math.round(92 + norm * 86);
          b = Math.round(132 + norm * 72);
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
        // Weathered Qing-stone / limestone PBR-like reflectance with mineral patina & crevice AO
        const ndotl = Math.max(0, s.nx * lx + s.ny * ly + s.nz * lz);
        const wrapLight = Math.max(0, (s.nx * lx + s.ny * ly + s.nz * lz + 0.35) / 1.35);
        const lightTerm = opts.mode === 'raking_light' ? 0.14 + 0.86 * ndotl : 0.24 + 0.72 * wrapLight;

        // Multi-scale stone mineral variation: sedimentary strata, patina mottling, micro speckle
        const mottle = fbm(u * 6.5 + 1.4, v * 8.2 + 2.1);
        const strata = 0.5 + 0.5 * Math.sin(v * 26.0 + u * 3.8 + mottle * 3.5);
        const grain = valueNoise(u * 58.0, v * 72.0);
        const ironPatch = Math.max(0, fbm(u * 4.2 + 7.1, v * 5.4 + 3.2) - 0.54) * 2.1;

        // Subtle dark rainwater runoff stains descending from the weathered top edge
        const streakMask = Math.max(
          0,
          Math.sin(u * 24.0 + mottle * 3.2) * Math.max(0, 1 - v * (isSevere ? 1.35 : 2.1)),
        );
        const rainDarken = streakMask * (isSevere ? 0.18 : 0.08);

        // Crevice ambient occlusion darkens inside carved strokes and deep cracks
        const reliefAO = Math.min(0.46, Math.max(0, s.relief * 14.0));
        const crackAO = s.isCrack ? 0.36 : 0;
        const ao = Math.max(0.32, 1.0 - reliefAO - crackAO - rainDarken);

        // Base aged limestone albedo (warm blue-grey Qing-stone with subtle ochre patina)
        let baseR = 148 + (mottle - 0.5) * 32 + (strata - 0.5) * 14 + (grain - 0.5) * 18 + ironPatch * 22;
        let baseG = 144 + (mottle - 0.5) * 28 + (strata - 0.5) * 12 + (grain - 0.5) * 16 + ironPatch * 11;
        let baseB = 136 + (mottle - 0.5) * 24 + (strata - 0.5) * 10 + (grain - 0.5) * 15 - ironPatch * 6;

        if (s.isCrack) {
          // Deep fissure interior: dark mineral silt + damp shadow
          baseR *= 0.62;
          baseG *= 0.6;
          baseB *= 0.58;
        } else if (s.isSpall) {
          // Freshly delaminated laminar stone interior: paler, slightly warmer chalky limestone
          baseR = baseR * 0.96 + 18;
          baseG = baseG * 0.94 + 14;
          baseB = baseB * 0.9 + 8;
        } else if (s.isWeathered) {
          // Broad water-worn patina: slightly cooler muted grey-brown
          baseR *= 0.91;
          baseG *= 0.9;
          baseB *= 0.88;
        }

        // Subtle dark perimeter weathering vignette along slab borders
        const edgeDist = Math.min(u, 1 - u, v, 1 - v);
        const edgeDark = edgeDist < 0.06 ? 0.86 + (edgeDist / 0.06) * 0.14 : 1.0;

        const factor = lightTerm * ao * edgeDark;
        r = Math.max(12, Math.min(242, Math.round(baseR * factor)));
        g = Math.max(12, Math.min(240, Math.round(baseG * factor)));
        b = Math.max(12, Math.min(236, Math.round(baseB * factor)));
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
