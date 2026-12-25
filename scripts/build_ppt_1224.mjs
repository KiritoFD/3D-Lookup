import path from 'node:path';
import fs from 'node:fs';
import { fileURLToPath } from 'node:url';
import PptxGenJS from 'pptxgenjs';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT = path.resolve(__dirname, '..');
const ASSETS = path.join(ROOT, 'docs', 'ppt', '1224', 'assets');
const OUT_PPTX = path.join(ROOT, 'docs', 'ppt', '1224', 'stele_damage_data_construction.pptx');

const C = {
  bg: 'F6F3EC',
  teal: '1D6B5C',
  mint: 'E8F3F0',
  mintText: '9EDFCF',
  dark: '1E2631',
  darkText: 'E6EBF0',
  border: 'DDD6C8',
  ink: '1B2430',
  body: '3B4656',
  muted: '646E7A',
  amber: 'B36B16',
  amberBg: 'FBF2E4',
  red: 'B23A2E',
  redBg: 'F9EBE8',
  rowAlt: 'F9F7F2',
  white: 'FFFFFF',
};

const FONT_ZH = 'Microsoft YaHei';
const FONT_MONO = 'Consolas';

function buildAssetIndex(dir, map = new Map()) {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      buildAssetIndex(full, map);
    } else if (entry.isFile()) {
      map.set(entry.name, full);
    }
  }
  return map;
}

const ASSET_INDEX = buildAssetIndex(ASSETS);

function asset(name) {
  const direct = path.join(ASSETS, name);
  if (fs.existsSync(direct)) return direct;
  const indexed = ASSET_INDEX.get(path.basename(name));
  if (indexed) return indexed;
  throw new Error(`Missing PPT asset: ${name} under ${ASSETS}`);
}

function addHeader(slide, badge, pageText, title, subtitle) {
  slide.background = { color: C.bg };
  // Top thin accent bar
  slide.addShape('rect', { x: 0, y: 0, w: 13.333, h: 0.08, fill: { color: C.teal }, line: { type: 'none' } });
  // Section badge
  slide.addShape('roundRect', {
    x: 0.42, y: 0.18, w: 2.35, h: 0.28, rectRadius: 0.12,
    fill: { color: C.mint }, line: { type: 'none' },
  });
  slide.addText(badge, {
    x: 0.42, y: 0.18, w: 2.35, h: 0.28, align: 'center', valign: 'middle',
    fontFace: FONT_ZH, fontSize: 8.5, bold: true, color: C.teal,
  });
  // Timestamp + page number
  slide.addText([
    { text: '截至 2026-12-24 23:05 CST    ', options: { fontFace: FONT_ZH, fontSize: 8.5, color: C.muted } },
    { text: pageText, options: { fontFace: FONT_MONO, fontSize: 9.5, bold: true, color: C.ink } },
  ], { x: 9.4, y: 0.17, w: 3.5, h: 0.3, align: 'right', valign: 'middle' });
  // Title & subtitle
  slide.addText(title, {
    x: 0.42, y: 0.49, w: 12.5, h: 0.42,
    fontFace: FONT_ZH, fontSize: 18.5, bold: true, color: C.ink,
  });
  slide.addText(subtitle, {
    x: 0.42, y: 0.89, w: 12.5, h: 0.26,
    fontFace: FONT_ZH, fontSize: 9.2, color: C.muted,
  });
}

function addCard(slide, x, y, w, h, accent = C.teal) {
  slide.addShape('roundRect', {
    x, y, w, h, rectRadius: 0.06,
    fill: { color: C.white },
    line: { color: C.border, pt: 0.75 },
  });
  slide.addShape('rect', {
    x: x + 0.03, y, w: w - 0.06, h: 0.055,
    fill: { color: accent }, line: { type: 'none' },
  });
}

function addCardTitle(slide, x, y, w, title, rightNote = '', noteColor = C.teal) {
  slide.addText(title, {
    x: x + 0.14, y: y + 0.10, w: w - 1.6, h: 0.26,
    fontFace: FONT_ZH, fontSize: 10.2, bold: true, color: C.ink,
  });
  if (rightNote) {
    slide.addText(rightNote, {
      x: x + w - 1.75, y: y + 0.10, w: 1.60, h: 0.26, align: 'right',
      fontFace: FONT_ZH, fontSize: 8.2, bold: true, color: noteColor,
    });
  }
}

function addKpiCard(slide, x, y, w, h, value, label, sub, accent = C.teal) {
  addCard(slide, x, y, w, h, accent);
  slide.addText(value, {
    x: x + 0.15, y: y + 0.12, w: w - 0.3, h: 0.38,
    fontFace: FONT_MONO, fontSize: 18, bold: true, color: accent,
  });
  slide.addText(label, {
    x: x + 0.15, y: y + 0.50, w: w - 0.3, h: 0.24,
    fontFace: FONT_ZH, fontSize: 9.5, bold: true, color: C.ink,
  });
  slide.addText(sub, {
    x: x + 0.15, y: y + 0.74, w: w - 0.3, h: 0.24,
    fontFace: FONT_ZH, fontSize: 7.8, color: C.muted,
  });
}

function addDarkBar(slide, y, lead, body) {
  slide.addShape('roundRect', {
    x: 0.42, y, w: 12.49, h: 0.48, rectRadius: 0.06,
    fill: { color: C.dark }, line: { type: 'none' },
  });
  slide.addText([
    { text: `${lead} `, options: { fontFace: FONT_ZH, fontSize: 9.0, bold: true, color: C.mintText } },
    { text: body, options: { fontFace: FONT_ZH, fontSize: 8.6, color: C.darkText } },
  ], { x: 0.58, y: y + 0.05, w: 12.18, h: 0.38, valign: 'middle' });
}

function addStyledTable(slide, rows, opts) {
  const styled = rows.map((row, rIdx) =>
    row.map((cell) => {
      const isObj = typeof cell === 'object' && cell !== null;
      const text = isObj ? cell.text : String(cell);
      const isHeader = rIdx === 0;
      const bg = isObj && cell.fill ? cell.fill : isHeader ? C.teal : rIdx % 2 === 0 ? C.rowAlt : C.white;
      const color = isObj && cell.color ? cell.color : isHeader ? C.white : C.body;
      return {
        text,
        options: {
          fill: { color: bg },
          color,
          bold: isHeader || (isObj && cell.bold),
          fontFace: isObj && cell.mono ? FONT_MONO : FONT_ZH,
          fontSize: opts.fontSize ?? 7.8,
          align: isObj && cell.align ? cell.align : 'left',
          valign: 'middle',
          margin: [2, 4, 2, 4],
        },
      };
    }),
  );
  slide.addTable(styled, {
    x: opts.x, y: opts.y, w: opts.w,
    colW: opts.colW,
    rowH: opts.rowH ?? 0.26,
    border: { type: 'solid', pt: 0.4, color: 'E2DCD0' },
  });
}

const pptx = new PptxGenJS();
pptx.layout = 'LAYOUT_WIDE';
pptx.author = '3D-Lookup Research Team';
pptx.title = '3D-Lookup 碑刻数据构建与全项目进展汇总（2026-12-24 · 16 页精修版）';

// =========================================================================
// SLIDE 1: EXECUTIVE OVERVIEW (NEW)
// =========================================================================
{
  const s = pptx.addSlide();
  addHeader(
    s,
    'EXECUTIVE OVERVIEW',
    '1 / 16',
    '3D-Lookup 全链路研究进展与实验总汇（2026-12-24 精修扩充版）',
    '统合物理仿真与可微渲染 · YD-Net × DS 深度反演 · Qwen2.1/STD-UNet 轻量化生成 · GGL 几何定位 · VLM 评测与 Edge Agent v9.4.2',
  );

  const kw = 2.98;
  addKpiCard(s, 0.42, 1.25, kw, 1.05, '128,000', 'Stele V3 物理合成库', '27,440 唯一字 (86.3×) · max_leak=0.0', C.teal);
  addKpiCard(s, 3.59, 1.25, kw, 1.05, '0.0493', 'YD V7.1 ood 深度 MAE', '较纯真实降 9× · 墨斑幻觉降 51×', C.teal);
  addKpiCard(s, 6.76, 1.25, kw, 1.05, '0.9356', 'TinyRegionUNet AUC', '0.71M · <15 ms/页 · 0/112 空掩码', C.amber);
  addKpiCard(s, 9.93, 1.25, kw, 1.05, '0 / 0', 'Edge v9.4.2 白斑泄漏', '高白斑泄漏 18/7→0/0 · 60 页 0 重叠', C.teal);

  const pillars = [
    {
      title: '01. 物理仿真与可微渲染',
      pages: '第 2–5 页',
      accent: C.teal,
      lines: [
        '• Fracture-Floor 2.5D 高度场与湿纸闭运算（残岛 11.4 vs 真 12.1）',
        '• Stele V3-128K + 1,174 页零泄漏 real_full_fphdr（590K 框）',
        '• R1s GPU nuisance 提速 115×（2.19 ms）与 P0 水墨校准',
      ],
    },
    {
      title: '02. YD-Net × DS V7.1',
      pages: '第 6–7 页',
      accent: C.teal,
      lines: [
        '• 15.83M 512² 原生整片深度反演 + 1.27M DS 破损校准',
        '• B vs A 因果实锤：配对合成锚点防止纯真实退化',
        '• P4 C-joint 真图回渲染误差降 44%；P5 step 11,050 零 OOM',
      ],
    },
    {
      title: '03. 轻量化生成收敛',
      pages: '第 8–10 页',
      accent: C.amber,
      lines: [
        '• Qwen2.1 跳过 27 层视觉塔零训无损（真实 8/8、反事实 4/4）',
        '• 纯 BF16 全面快于 INT8；compile + gc=0 训练提速 1.81×',
        '• 对照 InternVL-U（519s 归档）与 STD-UNet v2（17× STD 敏感）',
      ],
    },
    {
      title: '04. GGL、VLM 与 Agent',
      pages: '第 11–16 页',
      accent: C.teal,
      lines: [
        '• real490 全量交付锁定漏检根因；HSR50 Qwen BF16 追平原版 AR',
        '• TinyRegionUNet + 同页锚点（FP_r→0）+ 3D 陶土转台（96.7% 拒伪）',
        '• VLM 公平评测（0.991/1.000）· Edge v9.4.2 · BAGEL 工具实证',
      ],
    },
  ];
  pillars.forEach((p, idx) => {
    const px = 0.42 + idx * 3.17;
    addCard(s, px, 2.46, 2.98, 2.15, p.accent);
    addCardTitle(s, px, 2.46, 2.98, p.title, p.pages, p.accent);
    s.addText(p.lines.join('\n'), {
      x: px + 0.14, y: 2.86, w: 2.70, h: 1.65,
      fontFace: FONT_ZH, fontSize: 8.3, color: C.body, lineSpacingMultiple: 1.25, valign: 'top',
    });
  });

  addCard(s, 0.42, 4.78, 12.49, 2.38, C.dark);
  addCardTitle(s, 0.42, 4.78, 12.49, '双机算力实时运行矩阵（2026-12-24 23:05 CST · 全程零打扰）', '4094 + 3090', C.teal);
  addStyledTable(
    s,
    [
      ['节点 / GPU', 'tmux 会话 / 端口', '运行任务', '实时进度与硬件读数'],
      [{ text: '4094 GPU 0', mono: true }, { text: 'hsr50', mono: true }, 'HSR50 原生 UniHIR vs Qwen-Image BF16 配对评测（50 页）', { text: '运行中：3/50 分析、1/50 OCR 评分完', bold: true, color: C.teal }],
      [{ text: '4094 GPU 2', mono: true }, { text: 'v71long:serial', mono: true }, 'YD-Net × DS V7.1 P5 final_refine（512² 原生整片）', { text: '运行中：step 11,050（18.02 GiB, oom=0）', bold: true, color: C.teal }],
      [{ text: '4094 GPU 3', mono: true }, { text: 'qwen21_256_192', mono: true }, 'Qwen-Image-2.1-Turbo 纯 BF16 r=32（256²→192² 各 4ep）', { text: '运行中：step 2,575/12,800（5.69 imgs/s）', bold: true, color: C.teal }],
      [{ text: '3090 GPU 0', mono: true }, { text: 'qwen27 (:18048)', mono: true }, 'Qwen3.8-27B-UD-Q4_K_S 多模态常驻（4094:18148 隧道）', { text: '在线：4-way 93.08 t/s（余 5.2 GB）', bold: true, color: C.teal, fill: C.mint }],
    ],
    { x: 0.56, y: 5.18, w: 12.21, colW: [1.65, 2.05, 5.15, 3.36], rowH: 0.35, fontSize: 8.2 },
  );
}

// =========================================================================
// SLIDE 2: DATA EVOLUTION (refined)
// =========================================================================
{
  const s = pptx.addSlide();
  addHeader(
    s,
    'DATA EVOLUTION',
    '2 / 16',
    '碑刻破损数据构建历程：从失败迭代到 Fracture-Floor',
    '按真实拓片逐轮目视审查、修正物理假设 · 每张样例仅保留前三列：左 clean ｜ 中 damaged ｜ 右 glyph / mask_2d',
  );

  const iters = [
    { ver: 'V2-Iter 1', status: '打回', color: C.red, title: '水墨旋涡', img: 's1_1.png', desc: '域扭曲 + 强低频流体场，晕染成大理石纹', fb: '反馈：水墨感过强，拓片应粗糙离散' },
    { ver: 'V2-Iter 2', status: '打回', color: C.red, title: '高频雪花', img: 's1_2.png', desc: '去掉扭曲后改用高频像素噪点阈值', fb: '反馈：风化是低频大块，不是高频噪点' },
    { ver: 'V2-Iter 3', status: '打回', color: C.red, title: '柔云细痕', img: 's1_3.png', desc: '高斯模糊过重，凿痕宽仅 3–9 px', fb: '反馈：太小太细，应为 ~30 px 块状' },
    { ver: 'V2-Iter 4', status: '不足', color: C.amber, title: '平滑奶牛斑', img: 's1_4.png', desc: '放大到 18–46 px，但边缘圆滑、无残岛', fb: '问题：缺毛糙边界与白斑内暗色残岛' },
    { ver: 'V2-32k', status: '重构', color: C.amber, title: '贴纸 + 草书', img: 's1_5.png', desc: '贴真实白面 + 三档限幅，仍似贴纸；val 用草书', fb: '隐患：mask_2d 漏标，草书缺「飢」「師」' },
    { ver: 'V3 定版', status: '采用', color: C.teal, title: 'Fracture-Floor', img: 's1_6.png', desc: '分离宏观损失 / 断面微地形 + 湿纸闭运算 + 偏心轻损', fb: '定版：simkai sw=1 · 32K→128K 样本' },
  ];

  iters.forEach((it, idx) => {
    const cx = 0.42 + idx * 2.10;
    addCard(s, cx, 1.24, 1.98, 4.32, it.color);
    s.addText(it.ver, { x: cx + 0.10, y: 1.32, w: 1.15, h: 0.22, fontFace: FONT_ZH, fontSize: 8.2, bold: true, color: it.color });
    s.addText(it.status, { x: cx + 1.25, y: 1.32, w: 0.63, h: 0.22, align: 'right', fontFace: FONT_ZH, fontSize: 7.8, bold: true, color: it.color });
    s.addText(it.title, { x: cx + 0.10, y: 1.56, w: 1.78, h: 0.28, fontFace: FONT_ZH, fontSize: 10.5, bold: true, color: C.ink });
    s.addImage({ path: asset(it.img), x: cx + 0.10, y: 1.88, w: 1.78, h: 1.82, sizing: { type: 'contain', w: 1.78, h: 1.82 } });
    s.addText(it.desc, { x: cx + 0.10, y: 3.76, w: 1.78, h: 0.85, fontFace: FONT_ZH, fontSize: 7.7, color: C.body, valign: 'top' });
    s.addText(it.fb, { x: cx + 0.10, y: 4.68, w: 1.78, h: 0.78, fontFace: FONT_ZH, fontSize: 7.3, bold: idx === 5, color: idx === 5 ? C.teal : C.muted, valign: 'top' });
  });

  s.addShape('roundRect', { x: 0.42, y: 5.76, w: 12.49, h: 1.38, rectRadius: 0.06, fill: { color: C.dark }, line: { type: 'none' } });
  const turns = [
    ['转向 1 · 物理建模', '从「随机场挖洞 / 贴白斑」转向 V3 Fracture-Floor：宏观减材 + 暴露断面微地形 + 湿纸闭运算接触。'],
    ['转向 2 · 强度与构图', '按反事实 vis_loss 校准三档（9.5% / 22.4% / 45.0%），字位偏心 ±27 px，破损偏向边 / 角 / 斑 / 斜带。'],
    ['转向 3 · 字体审计', '清退缺繁体字的草书/装饰字体，锁定端正楷书 simkai sw=1（由 318 字扩充至 27,440 唯一汉字全覆盖）。'],
  ];
  turns.forEach(([h, b], i) => {
    const tx = 0.60 + i * 4.10;
    s.addText(h, { x: tx, y: 5.88, w: 3.90, h: 0.26, fontFace: FONT_ZH, fontSize: 9.5, bold: true, color: C.mintText });
    s.addText(b, { x: tx, y: 6.18, w: 3.90, h: 0.85, fontFace: FONT_ZH, fontSize: 8.2, color: C.darkText, valign: 'top' });
  });
}

// =========================================================================
// SLIDE 3: 3D SYNTHESIS
// =========================================================================
{
  const s = pptx.addSlide();
  addHeader(
    s,
    '3D SYNTHESIS',
    '3 / 16',
    '最终的 3D 怎么用、怎么合成：2.5D 高度场 → 湿纸拓印',
    '不建网格、不做光线追踪：一张归一化高度场 H(x, y) 同时生成「石面」「破损」与「拓印外观」 · 以同一「雨」字为例',
  );

  const stages = [
    ['c1_H0.png', '① 雕刻高度场 H0', 'H0 = B − cut', '字形距离变换倒角沟 + 石面起伏'],
    ['c2_S.png', '② 减材场 S', 'S = bulk + rough·m·pits', '宏观域 × 缓变深度 + 微地形'],
    ['c3_H1.png', '③ 破损高度场 H1', 'H1 = min(H0, B − S)', '只减材，不扭曲字形'],
    ['c4_gap.png', '④ 纸面接触间隙', 'gap = max(P − H1, 0)', 'P = closing(H1) 绷紧湿纸'],
    ['c5_q.png', '⑤ 不着墨概率 q', 'q = σ((gap − t) / 0.042)', '凹坑失墨变白，石棱仍着墨'],
    ['c6_dam.png', '⑥ 拓印结果 (2D)', 'k = (1−q)(1−f) → PSF', '白斑内自带黑色残岛'],
  ];
  stages.forEach(([img, ttl, eq, desc], i) => {
    const cx = 0.42 + i * 2.10;
    addCard(s, cx, 1.24, 1.98, 2.70, C.teal);
    s.addText(ttl, { x: cx + 0.08, y: 1.32, w: 1.82, h: 0.24, align: 'center', fontFace: FONT_ZH, fontSize: 8.5, bold: true, color: C.ink });
    s.addImage({ path: asset(img), x: cx + 0.17, y: 1.58, w: 1.64, h: 1.64, sizing: { type: 'contain', w: 1.64, h: 1.64 } });
    s.addText(eq, { x: cx + 0.06, y: 3.26, w: 1.86, h: 0.24, align: 'center', fontFace: FONT_MONO, fontSize: 7.4, bold: true, color: C.teal });
    s.addText(desc, { x: cx + 0.06, y: 3.52, w: 1.86, h: 0.34, align: 'center', fontFace: FONT_ZH, fontSize: 7.1, color: C.muted });
  });

  addCard(s, 0.42, 4.10, 6.08, 3.04, C.teal);
  addCardTitle(s, 0.42, 4.10, 6.08, '一维截面（沿第 73 行）：H1 压到纸面支撑 P 之下 = 白');
  s.addImage({ path: asset('chain_profile_1d.png'), x: 0.58, y: 4.50, w: 5.76, h: 2.50, sizing: { type: 'contain', w: 5.76, h: 2.50 } });

  addCard(s, 6.66, 4.10, 6.25, 3.04, C.teal);
  addCardTitle(s, 6.66, 4.10, 6.25, '合成步骤（对应上方六格，simulator_v3.py）');
  const steps = [
    '① 雕刻 H0 = B − cut：楷书距离变换，沟深 cut = 0.27 + 0.83(1−e^(−d/1.8s))；B 为 18/3/0.7 px 三尺度石面起伏。',
    '② 减材 S = bulk + rough·m·pits：m 为偏心破损域（覆盖 8–56%）；bulk 深度 0.16–0.84；pits 来自真实 PSD 谱 + 残岛；裂纹为 1–2 px 折线场。',
    '③ 取小 H1 = min(H0, B − S)：只减材不增材；残深比 rd = Σmax(cut−S,0)/Σcut 映射为 D0–D4。',
    '④ 接触 P = closing(H1)（半径 3/8/16 px 混合）；gap = max(P−H1,0)；q = σ((gap−t)/0.042)，压力阈 t=0.045–0.31。',
    '⑤ 着墨 f = ink·obs·σ(v) 为独立 2D 失墨；k = (1−q)(1−f) → 指数色调映射 → 共享 PSF，clean 与 damaged 逐像素成对。',
    '⑥ 校准：反事实图得 vis_loss；二分调 cov 落入轻 / 中 / 重三档。',
  ];
  s.addText(steps.join('\n'), {
    x: 6.80, y: 4.46, w: 5.96, h: 2.58,
    fontFace: FONT_ZH, fontSize: 7.9, color: C.body, lineSpacingMultiple: 1.24, valign: 'top',
  });
}

// =========================================================================
// SLIDE 4: REALISM & 3D ROLE
// =========================================================================
{
  const s = pptx.addSlide();
  addHeader(
    s,
    'REALISM & 3D ROLE',
    '4 / 16',
    '与真实碑刻有多像？ 3D 起了什么作用',
    '32,000→128,000 样本 · simkai sw=1 · 轻 / 中 / 重 vis_loss = 9.5% / 22.4% / 45.0%（最大 0.616）· 未粘贴任何真实白斑像素',
  );

  // Left top: visual comparison
  addCard(s, 0.42, 1.24, 5.10, 3.22, C.teal);
  addCardTitle(s, 0.42, 1.24, 5.10, '目视对比（同为 128 px 裁剪）');
  ['真实 FS159/138', 'V2 旧版：贴纸感', 'V3 simkai sw=1'].forEach((lbl, i) => {
    s.addText(lbl, {
      x: 0.56 + i * 1.62, y: 1.60, w: 1.54, h: 0.22, align: 'center',
      fontFace: FONT_ZH, fontSize: 7.8, bold: true, color: i === 1 ? C.red : i === 2 ? C.teal : C.ink,
    });
  });
  const gridImgs = [
    ['k_real_0.png', 'k_v2_a.png', 'k_v3_a.png'],
    ['k_real_1.png', 'k_v2_b.png', 'k_v3_b.png'],
  ];
  gridImgs.forEach((row, r) => {
    row.forEach((im, c) => {
      s.addImage({ path: asset(im), x: 0.65 + c * 1.62, y: 1.85 + r * 1.28, w: 1.36, h: 1.20, sizing: { type: 'contain', w: 1.36, h: 1.20 } });
    });
  });

  // Left bottom: quantitative alignment table
  addCard(s, 0.42, 4.62, 5.10, 2.52, C.teal);
  addCardTitle(s, 0.42, 4.62, 5.10, '定量对齐真实（n=60，越接近真实越好）');
  addStyledTable(
    s,
    [
      ['组别', 'dist ↓', '白斑占比', 'p90', '残岛', '粗糙'],
      ['真实 FS159/138', '—', '0.238', '467', '12.1', '4.44'],
      ['V2 旧版', '0.302', '0.323', '1,380', '9.5', '3.63'],
      ['V3 round4', '1.29', '0.651', '10,018', '50.8', '4.35'],
      [
        { text: 'V3 定版', bold: true, color: C.teal, fill: C.mint },
        { text: '0.141', bold: true, color: C.teal, fill: C.mint, mono: true },
        { text: '0.277', bold: true, color: C.teal, fill: C.mint, mono: true },
        { text: '687', bold: true, color: C.teal, fill: C.mint, mono: true },
        { text: '11.4', bold: true, color: C.teal, fill: C.mint, mono: true },
        { text: '3.86', bold: true, color: C.teal, fill: C.mint, mono: true },
      ],
    ],
    { x: 0.56, y: 5.00, w: 4.82, colW: [1.34, 0.66, 0.80, 0.72, 0.65, 0.65], rowH: 0.32, fontSize: 7.6 },
  );
  s.addText('注：综合分布距离 dist 从 0.302 降至 0.141；换用 simkai sw=1 不改变破损与拓印管线。', {
    x: 0.56, y: 6.72, w: 4.82, h: 0.32, fontFace: FONT_ZH, fontSize: 7.2, color: C.muted,
  });

  // Right top: 4 roles of 3D
  addCard(s, 5.68, 1.24, 7.23, 2.55, C.teal);
  addCardTitle(s, 5.68, 1.24, 7.23, '3D（2.5D 高度场）在最终数据里的四个作用');
  const roles = [
    '01 · 外观：白斑里的黑色残岛是「算」出来的，不是贴的（白斑 p90 从 10,018 压至 687，残岛 11.4 vs 真实 12.1）。',
    '02 · 几何：严格减材，字形不被扭曲（H1 = min(H0, B − S)，笔画与白斑由同一张高度场决定）。',
    '03 · 监督与条件：区分「石头剥落」与「只是拓印失墨」（输出 mask_3d、残深比 rd、D0–D4、法线/掠射光）。',
    '04 · 强度标尺：可校准、可解释（rd 与 vis_loss 分别度量「深度丢失」与「可见笔画丢失」）。',
  ];
  s.addText(roles.join('\n'), {
    x: 5.82, y: 1.62, w: 6.95, h: 2.08, fontFace: FONT_ZH, fontSize: 8.4, color: C.body, lineSpacingMultiple: 1.35, valign: 'top',
  });

  // Right bottom: depth sweep
  addCard(s, 5.68, 3.95, 7.23, 3.19, C.amber);
  addCardTitle(s, 5.68, 3.95, 7.23, '同一字形 · 同一破损域 · 同一失墨场，只改 3D 深度 / 起伏', '深度递增', C.amber);
  const hdrs = ['d=0.00 r=0.00', 'd=0.25 r=0.20', 'd=0.60 r=0.55', 'd=1.10 r=0.95'];
  const ftrs = ['rd=1.00 v=0.18', 'rd=0.82 v=0.26', 'rd=0.64 v=0.40', 'rd=0.57 v=0.49'];
  for (let i = 0; i < 4; i++) {
    const ix = 5.82 + i * 1.28;
    s.addText(hdrs[i], { x: ix, y: 4.30, w: 1.20, h: 0.20, align: 'center', fontFace: FONT_MONO, fontSize: 7.0, color: C.ink });
    s.addImage({ path: asset(`w_dam${i}.png`), x: ix + 0.04, y: 4.52, w: 1.12, h: 1.10, sizing: { type: 'contain', w: 1.12, h: 1.10 } });
    s.addImage({ path: asset(`w_h1${i}.png`), x: ix + 0.04, y: 5.66, w: 1.12, h: 1.10, sizing: { type: 'contain', w: 1.12, h: 1.10 } });
    s.addText(ftrs[i], { x: ix, y: 6.80, w: 1.20, h: 0.22, align: 'center', fontFace: FONT_MONO, fontSize: 7.0, color: C.muted });
  }
  s.addText('深度越大：\nvis_loss 0.18 → 0.49\n残深比 rd 1.00 → 0.57\n被 3D 改动 0% → 72%\n\n第一列为纯 2D 失墨（石面完好），与 3D 剥落外观相近但成因不同。', {
    x: 11.02, y: 4.50, w: 1.78, h: 2.45, fontFace: FONT_ZH, fontSize: 7.8, color: C.body, lineSpacingMultiple: 1.25, valign: 'top',
  });
}

// =========================================================================
// SLIDE 5: SIMULATOR & RENDERER
// =========================================================================
{
  const s = pptx.addSlide();
  addHeader(
    s,
    'SIMULATOR & RENDERER',
    '5 / 16',
    '128K Stele V3 合成数据集、真实图库与可微渲染器 R1s',
    '承接前 3 页 Fracture-Floor 物理模型：字库扩充 86.3×、建立零泄漏真实图库，并完成 GPU 可微拓印渲染与水墨校准',
  );

  addKpiCard(s, 0.42, 1.24, 2.98, 1.00, '128,000', 'Stele V3 合成样本', '61 GB · 35.3 min · 96K@128²+32K@256²', C.teal);
  addKpiCard(s, 3.59, 1.24, 2.98, 1.00, '27,440', 'SimKai SW=1 唯一字', '较旧 318 字扩充 86.3× · 1,500 未见字', C.teal);
  addKpiCard(s, 6.76, 1.24, 2.98, 1.00, '1,174 页', 'real_full_fphdr 图库', '590,316 框 (46.1×) · real490 零泄漏', C.amber);
  addKpiCard(s, 9.93, 1.24, 2.98, 1.00, '115×', 'R1s GPU 拓印提速', 'nuisance 252→2.19 ms · bwd 2.1–3.2×', C.teal);

  addCard(s, 0.42, 2.40, 6.12, 4.02, C.teal);
  addCardTitle(s, 0.42, 2.40, 6.12, 'Stele V3-128K 合成数据升级', '4 项核心修复', C.teal);
  addStyledTable(
    s,
    [
      ['维度', 'V3-128K 规格', '相对旧 32K 关键改进'],
      ['划分规模', { text: '102.4k/12.8k/12.8k', mono: true }, 'val 6,422 / test 6,304 严格未见字'],
      ['字库采样', '25,940 训练字 (core 15%)', 'basic 75% · extA 10% 循环洗牌均衡'],
      ['破损位置', '12 种模式 (80% 锚定字)', '新增 corner/strip/ring/neighbor_gap'],
      ['档位分布', 'none 6.4K · L 38.4K', 'M 49.4K (0.233) · S 33.8K (0.455)'],
      ['2D 缺陷修复', 'Scenario A 注入偏置', '修复 18% 纯 2D 白斑忽略位置 bug'],
      ['裂隙起笔', '穿过目标字 + 微分支', '解决裂隙脱靶与孤立噪声问题'],
    ],
    { x: 0.56, y: 2.78, w: 5.84, colW: [1.18, 2.04, 2.62], rowH: 0.34, fontSize: 7.7 },
  );
  s.addText('分辨率配比：128×128 占 75%（96,000），256×256 占 25%（32,000）。\n硬物理不变量：只减材不扭曲（Hd ≤ H0）；未损区位级一致 max_leak == 0.0。', {
    x: 0.56, y: 5.56, w: 5.84, h: 0.72, fontFace: FONT_ZH, fontSize: 7.8, color: C.body, lineSpacingMultiple: 1.25,
  });

  addCard(s, 6.72, 2.40, 6.19, 1.92, C.amber);
  addCardTitle(s, 6.72, 2.40, 6.19, 'real_full_fphdr 真实拓片图库', '零泄漏 · ≤3×', C.amber);
  addStyledTable(
    s,
    [
      ['切分 / 档位', '页数 / 占比', '字框 / 倍率', '说明'],
      ['train', '1,062 页', '504,922 框', '46.1× 旧库 · 1832×1032'],
      ['val (卷 2)', '38 页', '50,369 框', '验证 / TinyRegionUNet'],
      ['test (卷 21)', '74 页', '35,025 框', '剔除 8 探索页余 66 页'],
      ['采样配比', '42 / 51 / 7%', '0.52/2.94/2.93×', 'intact / partial / severe'],
    ],
    { x: 6.86, y: 2.76, w: 5.91, colW: [1.22, 1.15, 1.38, 2.16], rowH: 0.28, fontSize: 7.6 },
  );

  addCard(s, 6.72, 4.46, 6.19, 1.96, C.teal);
  addCardTitle(s, 6.72, 4.46, 6.19, 'R1s 可微渲染器 & P0 水墨校准', '512² 原生 128 探针', C.teal);
  addStyledTable(
    s,
    [
      ['参数', '默认', 'P0 采纳', '支撑尺度 / 校准误差'],
      ['ink', { text: '4.800', mono: true }, { text: '3.906', mono: true }, 'YD scales = [3, 9, 17] (halo 48px)'],
      ['black', { text: '0.035', mono: true }, { text: '0.026', mono: true }, 'DS scales = [7, 21] (halo 64px)'],
      [{ text: 'paper', bold: true, color: C.teal, fill: C.mint }, { text: '0.880', mono: true, fill: C.mint }, { text: '0.939', mono: true, bold: true, color: C.teal, fill: C.mint }, { text: 'train 0.5033 → 0.3879', fill: C.mint }],
      ['gamma', { text: '1.500', mono: true }, { text: '1.373', mono: true }, 'holdout 0.4942 → 0.3778'],
    ],
    { x: 6.86, y: 4.82, w: 5.91, colW: [0.95, 0.85, 0.95, 3.16], rowH: 0.27, fontSize: 7.6 },
  );
  s.addText('锁定: tau=0.170, temp=0.055, psf=0.950 · fast=True gap max_err=4.17e-7', {
    x: 6.86, y: 6.18, w: 5.91, h: 0.20, fontFace: FONT_MONO, fontSize: 7.2, color: C.muted,
  });

  addDarkBar(s, 6.58, '核心结论：', 'V3-128K + real_full_fphdr + R1s 组成当前 YD-Net、Qwen-Image-2.1 与 STD-UNet 的统一底座；real490 文件名交集严格为 0，真实回渲染端到端可导。');
}

// =========================================================================
// SLIDE 6: YD-DS ARCHITECTURE
// =========================================================================
{
  const s = pptx.addSlide();
  addHeader(
    s,
    'YD-DS ARCHITECTURE',
    '6 / 16',
    'YD-Net × DS V7.1 训练架构图（共享渲染器 · 双独立分支）',
    'YD = 灰度 Y + 相对残损深度 D（反演网络） · DS = Destruction Simulator（破损模拟器） · 细节指标见第 7 页',
  );
  addCard(s, 0.42, 1.24, 12.49, 5.56, C.teal);
  s.addImage({ path: asset('yd_ds_v71_architecture.png'), x: 0.58, y: 1.36, w: 12.17, h: 5.30, sizing: { type: 'contain', w: 12.17, h: 5.30 } });
  s.addText('代码来源：stele_train/yd_net.py · stele_train/rubbing_torch.py (R1s) · stele_train/run_v71_64h.py  ｜  高清图：docs/ppt/1224/assets/05-yd-ds/yd_ds_v71_architecture.png', {
    x: 0.42, y: 6.90, w: 12.49, h: 0.26, align: 'center', fontFace: FONT_MONO, fontSize: 7.8, color: C.muted,
  });
}

// =========================================================================
// SLIDE 7: YD & DS TRAINING RESULTS
// =========================================================================
{
  const s = pptx.addSlide();
  addHeader(
    s,
    'YD & DS TRAINING',
    '7 / 16',
    'YD-Net (15.83M) × DS V7.1：512² 原生整片训练结果',
    'YD（灰度→深度）4094 GPU 2 串行 64h 预算 · DS（Destruction Simulator）P2 校准 · 全程零崩溃、零重启、零 OOM',
  );

  addCard(s, 0.42, 1.24, 7.22, 3.16, C.teal);
  addCardTitle(s, 0.42, 1.24, 7.22, '各阶段验证指标汇总（512 ROI / 608 父域）', 'B vs A 因果已坐实', C.teal);
  addStyledTable(
    s,
    [
      ['臂 / 阶段', '步数', 'v3 MAE/°', 'ood MAE/°', 'phantom', 'pure_ink', 'real_obs', 'edge'],
      ['V6.1 基线', '—', { text: '0.0803/2.01', mono: true }, '—', '—', '—', { text: '0.0773', mono: true }, '—'],
      [
        { text: 'P1-A 纯真实', bold: true, color: C.red, fill: C.redBg },
        { text: '46,070', mono: true, fill: C.redBg },
        { text: '0.5290/6.59', mono: true, fill: C.redBg },
        { text: '0.4663/6.72', mono: true, fill: C.redBg },
        { text: '0.4687', mono: true, fill: C.redBg },
        { text: '0.3873', mono: true, bold: true, color: C.red, fill: C.redBg },
        { text: '0.0114', mono: true, fill: C.redBg },
        { text: '0.813', mono: true, fill: C.redBg },
      ],
      ['P1-B 合成+真实', { text: '23,156', mono: true }, { text: '0.0577/1.68', mono: true }, { text: '0.0516/1.59', mono: true }, { text: '0.0927', mono: true }, { text: '0.0076', mono: true }, { text: '0.0183', mono: true }, { text: '0.531', mono: true }],
      ['P3 B-cont (8h)', { text: '43,626', mono: true }, { text: '0.0552/1.59', mono: true }, { text: '0.0497/1.50', mono: true }, { text: '0.0935', mono: true }, { text: '0.0085', mono: true }, { text: '0.0154', mono: true }, { text: '0.583', mono: true }],
      ['P4 C-joint (4h)', { text: '21,884', mono: true }, { text: '0.0548/1.58', mono: true }, { text: '0.0493/1.49', mono: true }, { text: '0.0887', mono: true }, { text: '0.0062', mono: true }, { text: '0.0144', mono: true }, { text: '0.656', mono: true }],
      ['P4 C-pair (2.4h)', { text: '21,884', mono: true }, { text: '0.0547/1.58', mono: true }, { text: '0.0493/1.49', mono: true }, { text: '0.0898', mono: true }, { text: '0.0066', mono: true }, { text: '0.0257', mono: true }, { text: '0.583', mono: true }],
      [
        { text: '★ P5 refine*', bold: true, color: C.teal, fill: C.mint },
        { text: '8,428', mono: true, bold: true, color: C.teal, fill: C.mint },
        { text: '0.0546/1.58', mono: true, bold: true, color: C.teal, fill: C.mint },
        { text: '0.0493/1.48', mono: true, bold: true, color: C.teal, fill: C.mint },
        { text: '0.0888', mono: true, fill: C.mint },
        { text: '0.0067', mono: true, fill: C.mint },
        { text: '0.0146', mono: true, fill: C.mint },
        { text: '0.656', mono: true, fill: C.mint },
      ],
    ],
    { x: 0.54, y: 1.60, w: 6.98, colW: [1.30, 0.66, 1.06, 1.06, 0.74, 0.74, 0.76, 0.66], rowH: 0.28, fontSize: 7.1 },
  );
  s.addText('*P1-A vs P1-B：pure_ink_spot 幻觉差 51×（0.3873 vs 0.0076），ood 深度误差差 9×（0.4663 vs 0.0516）。', {
    x: 0.54, y: 4.10, w: 6.98, h: 0.24, fontFace: FONT_ZH, fontSize: 7.4, color: C.muted,
  });

  addCard(s, 7.80, 1.24, 5.11, 3.16, C.teal);
  addCardTitle(s, 7.80, 1.24, 5.11, 'v3 / ood 深度 MAE 跨阶段演进');
  s.addImage({ path: asset('yd_v71_mae.png'), x: 7.94, y: 1.58, w: 4.83, h: 2.48, sizing: { type: 'contain', w: 4.83, h: 2.48 } });
  s.addText('注：纯真实 P1-A（0.529 / 0.466）超出纵轴上限已截断标注。', {
    x: 7.94, y: 4.10, w: 4.83, h: 0.22, fontFace: FONT_ZH, fontSize: 7.2, color: C.muted,
  });

  addCard(s, 0.42, 4.54, 6.16, 1.92, C.amber);
  addCardTitle(s, 0.42, 4.54, 6.16, 'P2 DS 破损域校准诊断（256² 单字）', '安全回退 DS0', C.amber);
  addStyledTable(
    s,
    [
      ['轮次/块', 'AUC', 'score_ptp', 'ess_frac', '结果与机制'],
      ['R0 Cg-A', { text: '1.000', mono: true }, { text: '0.125', mono: true }, { text: '0.995', mono: true }, '推进（判别器近饱和）'],
      ['R1 Cg-A', { text: '1.000', mono: true }, { text: '0.083', mono: true }, { text: '0.842', mono: true }, 'logit 压至 −8.8'],
      ['R2 Cg-A', { text: '1.000', mono: true }, { text: '0.104', mono: true }, { text: '0.977', mono: true }, 'logit 压至 −11.0'],
      [{ text: 'R3 Cg-B', bold: true, color: C.amber, fill: C.amberBg }, { text: '1.000', mono: true, fill: C.amberBg }, { text: '0.000', mono: true, bold: true, fill: C.amberBg }, { text: '1.000', mono: true, fill: C.amberBg }, { text: '触发平坦保护 → 回退 DS0', fill: C.amberBg }],
    ],
    { x: 0.56, y: 4.88, w: 5.88, colW: [0.96, 0.72, 0.88, 0.84, 2.48], rowH: 0.24, fontSize: 7.2 },
  );
  s.addText('根因：1.27M ImageCritic 学到原图 JPEG/纸纹域差且热启动；下轮改高通域 + R1 噪声 + label smoothing。', {
    x: 0.56, y: 6.16, w: 5.88, h: 0.24, fontFace: FONT_ZH, fontSize: 7.1, color: C.muted,
  });

  addCard(s, 6.74, 4.54, 6.17, 1.92, C.teal);
  addCardTitle(s, 6.74, 4.54, 6.17, 'P5 final_refine 实时状态', 'GPU 2 · LIVE', C.teal);
  s.addText(
    '当前步数：step 11,050 / ~152,161（已跑 2.01h，剩余 ~24.7h）\n' +
    '吞吐显存：0.631 s/step · 28.53 views/s · peak 18.02 GiB · oom=0\n' +
    '损失读数：p_l1 = 0.0571 · r_obs = 0.01102 · r_spikes = 0.0\n' +
    '关键对照：P4 C-joint 真实回渲染误差较 C-pair 降低 44%（0.0144 vs 0.0257）；eta_edge_touch ≈ 0.61。',
    { x: 6.88, y: 4.92, w: 5.88, h: 1.44, fontFace: FONT_ZH, fontSize: 8.2, color: C.body, lineSpacingMultiple: 1.32, valign: 'top' },
  );

  addDarkBar(s, 6.58, '要点：', '配对合成监督是防止真实回渲染退化的必要锚点；后续 P6 将冻结权重评测 fixed_sim / holdout / phantom / vol21 与一次性 real490。');
}

// =========================================================================
// SLIDE 8: QWEN-IMAGE-2.1-TURBO COMPRESSION & BF16 TRAINING
// =========================================================================
{
  const s = pptx.addSlide();
  addHeader(
    s,
    'QWEN-IMAGE TRAIN',
    '8 / 16',
    'Qwen-Image-2.1-Turbo 轻量化、Prompt 压缩与纯 BF16 训练',
    '跳过 27 层视觉塔零训无损（解锁 Qwen3.5-0.8B 1.77 GB TE）· 满 batch 纯 BF16 快于 INT8 · compile + gc=0 提速 1.81×',
  );

  addCard(s, 0.42, 1.24, 6.55, 1.96, C.teal);
  addCardTitle(s, 0.42, 1.24, 6.55, 'Track R1 分辨率压缩（8 步 INT8 零训探针）', '256² 提速 2.30×', C.teal);
  addStyledTable(
    s,
    [
      ['实验', '分辨率', 's/slot', '117 槽', '加速比', '合成 PSNR · 真实 8 字'],
      ['R0 基线', { text: '512/512', mono: true }, { text: '2.490 s', mono: true }, { text: '291.3 s', mono: true }, { text: '1.00×', mono: true }, '26.07 dB · 8/8 极稳'],
      ['R1', { text: '384/384', mono: true }, { text: '1.624 s', mono: true }, { text: '190.0 s', mono: true }, { text: '1.53×', mono: true }, '25.40 dB · 8/8 锐利'],
      ['R2', { text: '320/320', mono: true }, { text: '1.285 s', mono: true }, { text: '150.4 s', mono: true }, { text: '1.94×', mono: true }, '24.03 dB · 8/8 锐利'],
      [{ text: '★ R3', bold: true, color: C.teal, fill: C.mint }, { text: '256/256', mono: true, fill: C.mint }, { text: '1.082 s', mono: true, fill: C.mint }, { text: '126.6 s', mono: true, fill: C.mint }, { text: '2.30×', mono: true, bold: true, color: C.teal, fill: C.mint }, { text: '21.04* dB · 8/8 清晰', fill: C.mint }],
    ],
    { x: 0.56, y: 1.58, w: 6.27, colW: [0.92, 0.90, 0.80, 0.82, 0.72, 2.11], rowH: 0.25, fontSize: 7.3 },
  );
  s.addText('Track V1：V4_skip_vit_zero（vis_calls=0）真实 8/8、反事实 4/4，PSNR 仅 −0.26 dB；解锁 Qwen3.5-0.8B（1.77 GB + 10.5M Adapter）。', {
    x: 0.56, y: 2.90, w: 6.27, h: 0.26, fontFace: FONT_ZH, fontSize: 7.1, color: C.body,
  });

  addCard(s, 0.42, 3.30, 6.55, 1.72, C.amber);
  addCardTitle(s, 0.42, 3.30, 6.55, '训练 Infra 与 P1c 短 Prompt 极限（纯 BF16）', '1.81× 吞吐 · −16~42%', C.amber);
  addStyledTable(
    s,
    [
      ['配置 (r=32)', 'bs/gc', 'imgs/s', '1 ep', '显存', 'txt=25 (117 槽提速)'],
      ['eager_gc_all', { text: '8/32', mono: true }, { text: '3.45', mono: true }, { text: '8.24 h', mono: true }, { text: '17.97 G', mono: true }, { text: '256²=58.4s (−16%)', mono: true }],
      ['compile_gcAll', { text: '8/32', mono: true }, { text: '4.45', mono: true }, { text: '6.39 h', mono: true }, { text: '17.18 G', mono: true }, { text: '192²=33.9s (−26%)', mono: true }],
      [{ text: '★ compile_noGC', bold: true, color: C.teal, fill: C.mint }, { text: '2/0', mono: true, fill: C.mint }, { text: '6.23', mono: true, bold: true, color: C.teal, fill: C.mint }, { text: '4.56 h', mono: true, bold: true, color: C.teal, fill: C.mint }, { text: '21.18 G', mono: true, fill: C.mint }, { text: '128²=16.5s (−42%)', mono: true, fill: C.mint }],
    ],
    { x: 0.56, y: 3.64, w: 6.27, colW: [1.38, 0.66, 0.66, 0.74, 0.80, 2.03], rowH: 0.26, fontSize: 7.2 },
  );
  s.addText('P1c：零训删风格词退回白底黑字，但反事实字形 4/4 全对 → 重训改用 ~25 tok 紧凑风格模板白捡加速。', {
    x: 0.56, y: 4.74, w: 6.27, h: 0.24, fontFace: FONT_ZH, fontSize: 7.0, color: C.muted,
  });

  addCard(s, 0.42, 5.14, 6.55, 2.00, C.teal);
  addCardTitle(s, 0.42, 5.14, 6.55, '256² r=32 纯 BF16 验证集收敛曲线（step 0 → 2,400）');
  s.addImage({ path: asset('qwen21_256_curve.png'), x: 0.56, y: 5.48, w: 4.08, h: 1.56, sizing: { type: 'contain', w: 4.08, h: 1.56 } });
  s.addText(
    'step    0  0.1127 / 0.1784\n' +
    'step  400  0.0713 / 0.1247\n' +
    'step  800  0.0687 / 0.1209\n' +
    'step 1200  0.0677 / 0.1192\n' +
    'step 1600  0.0665 / 0.1178\n' +
    'step 2000  0.0661 / 0.1172\n' +
    'step 2400  0.0657 / 0.1165',
    { x: 4.74, y: 5.52, w: 2.12, h: 1.50, fontFace: FONT_MONO, fontSize: 7.5, color: C.teal, lineSpacingMultiple: 1.18 },
  );

  // Right side: two visual cards + dark live panel
  addCard(s, 7.14, 1.24, 2.80, 4.10, C.teal);
  s.addImage({ path: asset('qwen21_r1b_real_top8.jpg'), x: 7.26, y: 1.38, w: 2.56, h: 3.30, sizing: { type: 'contain', w: 2.56, h: 3.30 } });
  s.addText('Track R1b：分辨率扫掠\n真实 8 字 512→256 全对', {
    x: 7.24, y: 4.74, w: 2.60, h: 0.52, align: 'center', fontFace: FONT_ZH, fontSize: 8.0, bold: true, color: C.ink,
  });

  addCard(s, 10.11, 1.24, 2.80, 4.10, C.teal);
  s.addImage({ path: asset('qwen21_v1_real_top8.jpg'), x: 10.23, y: 1.38, w: 2.56, h: 3.30, sizing: { type: 'contain', w: 2.56, h: 3.30 } });
  s.addText('Track V1：视觉塔消融\nV4 跳过视觉塔 8/8 · CF 4/4', {
    x: 10.21, y: 4.74, w: 2.60, h: 0.52, align: 'center', fontFace: FONT_ZH, fontSize: 8.0, bold: true, color: C.ink,
  });

  s.addShape('roundRect', { x: 7.14, y: 5.50, w: 5.77, h: 1.64, rectRadius: 0.06, fill: { color: C.dark }, line: { type: 'none' } });
  s.addText('GPU 3 串行训练 · LIVE (qwen21_256_192)', { x: 7.32, y: 5.60, w: 5.42, h: 0.26, fontFace: FONT_ZH, fontSize: 9.2, bold: true, color: C.mintText });
  s.addText(
    '流水线：256² (4 ep = 12,800) → 自动衔接 192² 原生 (4 ep)\n' +
    '进度：step 2,575 / 12,800（eta ~16.0h）\n' +
    '速度：5.69 imgs/s · 21.58 GB · bs=2×16 · oom=0\n' +
    '存储：修复未 .clone() 泄漏；首轮磁盘清理释放 +134 GB',
    { x: 7.32, y: 5.90, w: 5.42, h: 1.15, fontFace: FONT_ZH, fontSize: 8.0, color: C.darkText, lineSpacingMultiple: 1.25 },
  );
}

// =========================================================================
// SLIDE 9: GENERATION BASELINES (InternVL-U + STD-UNet v1/v2)
// =========================================================================
{
  const s = pptx.addSlide();
  addHeader(
    s,
    'GENERATION BASELINES',
    '9 / 16',
    '并行生成支线：InternVL-U (4.3B) 与 STD-UNet v1 / v2',
    '同基于 128K Stele V3：前者归档为强质量基线 B0，后者由盲去噪升级至 CrossAttn2d（17× STD 敏感度）并确立双模型路由',
  );

  // Left: InternVL-U
  addCard(s, 0.42, 1.24, 6.14, 5.20, C.teal);
  addCardTitle(s, 0.42, 1.24, 6.14, 'InternVL-U (4.3B) · Rank-64 BF16 LoRA', 'B0 基线 · 已归档', C.teal);
  addStyledTable(
    s,
    [
      ['Step', '曝光', 'val_fm_mse', 'val_x0_l1', 'PSNR', 'L1'],
      ['0 (base)', '0', { text: '0.03344', mono: true }, { text: '0.07555', mono: true }, '10.21 dB', { text: '0.2272', mono: true }],
      ['4,000', '128K', { text: '0.01596', mono: true }, { text: '0.04315', mono: true }, '25.12 dB', { text: '0.0328', mono: true }],
      ['8,000', '256K', { text: '0.01518', mono: true }, { text: '0.04138', mono: true }, '27.42 dB', { text: '0.0256', mono: true }],
      [
        { text: '★ 13,000', bold: true, color: C.teal, fill: C.mint },
        { text: '416K', bold: true, fill: C.mint },
        { text: '0.01471', mono: true, bold: true, color: C.teal, fill: C.mint },
        { text: '0.04059', mono: true, bold: true, color: C.teal, fill: C.mint },
        { text: '27.39 dB', bold: true, color: C.teal, fill: C.mint },
        { text: '0.0256', mono: true, bold: true, color: C.teal, fill: C.mint },
      ],
    ],
    { x: 0.56, y: 1.60, w: 5.86, colW: [1.02, 0.72, 1.12, 1.06, 1.04, 0.90], rowH: 0.28, fontSize: 7.4 },
  );
  s.addImage({ path: asset('internvlu_steps_poster_13k.png'), x: 0.56, y: 3.16, w: 2.75, h: 3.10, sizing: { type: 'contain', w: 2.75, h: 3.10 } });
  s.addText(
    '架构：Qwen3-1.7B + InternViT-24L + 20 层 DiT，160 层 LoRA r=64（35.39M），纯 BF16 16.10 GB。\n\n' +
    '优化：弃用 370 GB 缓存，改 26 GB VAE + 在线冻结 VLM；PyTorch 2.11 原生 SDPA 跳过 flash-attn。\n\n' +
    '停止原因：8K→13K 平台化；真实 15/16 对但 519.9 s/页过慢，且密集排版区偶改坏邻字，于 13,460 步保留为 B0。',
    { x: 3.44, y: 3.22, w: 2.96, h: 3.00, fontFace: FONT_ZH, fontSize: 8.1, color: C.body, lineSpacingMultiple: 1.25, valign: 'top' },
  );

  // Right: STD-UNet v1 & v2
  addCard(s, 6.76, 1.24, 6.15, 5.20, C.amber);
  addCardTitle(s, 6.76, 1.24, 6.15, 'STD-UNet v1 (36.5M) → StdAlignUNet v2 (47.0M)', '0.47–0.67 s/页', C.amber);
  addStyledTable(
    s,
    [
      ['方案 (119 槽)', '架构 / 步数', 'val / poster', 'SEV ok-zero', '真实 L1diff', '耗时'],
      ['S1 v1 22K', 'Concat · 1步', '33.97/30.17', '+0.00 dB', { text: '0.00080', mono: true }, { text: '0.472 s', bold: true }],
      [
        { text: 'v2_pure 16K', bold: true, color: C.teal, fill: C.mint },
        { text: 'CrossAttn · 1步', fill: C.mint },
        { text: '33.27/30.13', fill: C.mint },
        { text: '+4.09 dB', bold: true, color: C.teal, fill: C.mint },
        { text: '0.01372', mono: true, bold: true, color: C.teal, fill: C.mint },
        { text: '0.674 s', bold: true, color: C.teal, fill: C.mint },
      ],
      ['InternVL-U', '4.3B · 20步', '— / 27.01', '—', '15/16 对', '519.9 s'],
      ['Qwen2.1', '20B · 8步', '—', '—', { text: '16/16 最稳', bold: true }, '390.2 s'],
    ],
    { x: 6.90, y: 1.60, w: 5.87, colW: [1.14, 1.12, 0.96, 0.88, 0.97, 0.80], rowH: 0.28, fontSize: 7.2 },
  );
  s.addImage({ path: asset('fs159_v2_pure_16k_top16.jpg'), x: 6.90, y: 3.16, w: 2.75, h: 3.10, sizing: { type: 'contain', w: 2.75, h: 3.10 } });
  s.addText(
    '因果诊断：S1 22K 合成超 B0 +3.16 dB，但替换/置零 STD 仅差 0.0008（暴露合成数据残笔过强导致纯盲去噪捷径）。\n\n' +
    'v2 升级：CrossAttn2d + simkai sw=1 固定中心零泄露 STD 将真实敏感度提升 17×（0.01372），SEV ok-zero 达 +4.09 dB。\n\n' +
    '破局路线：轻中损路由 v2_pure（0.67s），重损路由 Qwen2.1 保 16/16，或用 Qwen2.1 真实拓片蒸馏小模型。',
    { x: 9.78, y: 3.22, w: 2.98, h: 3.00, fontFace: FONT_ZH, fontSize: 8.0, color: C.body, lineSpacingMultiple: 1.25, valign: 'top' },
  );

  addDarkBar(s, 6.58, '主线收敛：', '大模型主线锁定跳过视觉塔 + 纯 BF16 + 256²/192² 的 Qwen-Image-2.1-Turbo；轻量支线通过双模型路由与真实教师蒸馏承接轻中损槽位。');
}

// =========================================================================
// SLIDE 10: END-TO-END EVAL (real490 + HSR50 + 3090)
// =========================================================================
{
  const s = pptx.addSlide();
  addHeader(
    s,
    'END-TO-END EVAL',
    '10 / 16',
    'real490 全量验收、HSR50 配对实验与 3090 常驻底座',
    '490 页真实拓片全部交付（前 177 页 INT8 / 第 178 页起原生 BF16）· 定位瓶颈锁定轻中损筛选 · 3090 4 并发 Qwen3.8-27B 就绪',
  );

  addCard(s, 0.42, 1.24, 6.72, 2.95, C.teal);
  addCardTitle(s, 0.42, 1.24, 6.72, 'FPHDR real490 全量验收（490 页 / 32,420 槽）', '44h 53m 完成', C.teal);
  addStyledTable(
    s,
    [
      ['损伤分档', 'GT 标注', '匹配数', '召回 R', '认字 Acc', '联合命中'],
      ['轻损 (light)', '8,033', '762', '9.49%', '80.45%', '7.63% (613)'],
      ['中损 (medium)', '33,442', '23,184', '69.33%', '67.74%', '46.96% (15,704)'],
      ['重损 (severe)', '7,220', '6,765', '93.70%', '30.02%', '28.13% (2,031)'],
      [
        { text: '★ 合计', bold: true, color: C.teal, fill: C.mint },
        { text: '48,695', bold: true, fill: C.mint },
        { text: '30,711', bold: true, fill: C.mint },
        { text: '63.07%', bold: true, color: C.teal, fill: C.mint },
        { text: '59.74%*', bold: true, color: C.teal, fill: C.mint },
        { text: '37.68% (18,348)', bold: true, color: C.teal, fill: C.mint },
      ],
    ],
    { x: 0.56, y: 1.58, w: 6.44, colW: [1.26, 0.88, 0.88, 0.88, 0.94, 1.60], rowH: 0.28, fontSize: 7.5 },
  );
  s.addText(
    '定位：P=94.73% · R=63.07% · F1=75.72%（UniHIR 论文 F1 91.42%）。\n' +
    '漏检根因：轻+中损占 97.47%（17,529/17,984）；AutoHDR 覆盖 7,944 轻损但筛选压至 760。\n' +
    '空掩码与文献：4 页 DGL 全空（192 字）；15 页文献对齐 Acc 83.04% vs 其余 58.40%。',
    { x: 0.56, y: 3.12, w: 6.44, h: 0.98, fontFace: FONT_ZH, fontSize: 7.6, color: C.body, lineSpacingMultiple: 1.24 },
  );

  addCard(s, 7.30, 1.24, 5.61, 2.95, C.teal);
  addCardTitle(s, 7.30, 1.24, 5.61, '轻 / 中 / 重损分档指标对比');
  s.addImage({ path: asset('test490_severity.png'), x: 7.46, y: 1.60, w: 5.30, h: 2.25, sizing: { type: 'contain', w: 5.30, h: 2.25 } });
  s.addText('轻损高准确低召回 · 重损高召回低准确', { x: 7.46, y: 3.90, w: 5.30, h: 0.22, align: 'center', fontFace: FONT_ZH, fontSize: 7.4, color: C.muted });

  addCard(s, 0.42, 4.35, 6.16, 2.10, C.amber);
  addCardTitle(s, 0.42, 4.35, 6.16, 'HSR50 原生 vs Qwen BF16 配对实验', 'GPU 0 · LIVE', C.amber);
  addStyledTable(
    s,
    [
      ['前 3 页 (203 GT)', 'P', 'R', 'F1', '匹配 Acc', '联合命中'],
      ['previous (real490)', '93.46%', '70.44%', '80.34%', '68.53%', '48.28%'],
      ['原生 DGL (50 步)', '92.86%', '70.44%', '80.11%', '99.30%', '69.95%'],
      [
        { text: '★ 原生 HSR (6 轮)', bold: true, color: C.teal, fill: C.mint },
        { text: '92.66%', fill: C.mint },
        { text: '80.79%', fill: C.mint },
        { text: '86.32%', bold: true, color: C.teal, fill: C.mint },
        { text: '99.39%', bold: true, color: C.teal, fill: C.mint },
        { text: '80.30%', bold: true, color: C.teal, fill: C.mint },
      ],
    ],
    { x: 0.56, y: 4.70, w: 5.88, colW: [1.66, 0.80, 0.80, 0.82, 0.90, 0.90], rowH: 0.28, fontSize: 7.4 },
  );
  s.addText('首页 FS_13_157_1 (35 损)：原图 26/35 → 原版 AR 30/35 (114.9 s) = Qwen BF16 30/35 (85.3 s，快 25.8%)。', {
    x: 0.56, y: 5.96, w: 5.88, h: 0.40, fontFace: FONT_ZH, fontSize: 7.5, color: C.body,
  });

  addCard(s, 6.74, 4.35, 6.17, 2.10, C.teal);
  addCardTitle(s, 6.74, 4.35, 6.17, '3090 常驻 Qwen3.8-27B-UD-Q4_K_S 底座', 'fphdr-q27', C.teal);
  addStyledTable(
    s,
    [
      ['测试场景', 'Prefill', 'Decode', '显存 / 配置'],
      ['llama-bench (文本)', '1,559.9 t/s', '47.95 t/s', { text: '-ngl 99 -fa 1 q8_0', mono: true }],
      ['HTTP 1-way (视觉)', '1,115.5 t/s', '46.11 t/s', { text: 'mmproj-F16.gguf', mono: true }],
      [
        { text: '★ HTTP 4-way', bold: true, color: C.teal, fill: C.mint },
        { text: '—', fill: C.mint },
        { text: '93.08 t/s (总)', bold: true, color: C.teal, fill: C.mint },
        { text: '18,883/24,576 MiB*', fill: C.mint },
      ],
    ],
    { x: 6.88, y: 4.70, w: 5.89, colW: [1.66, 1.15, 1.24, 1.84], rowH: 0.28, fontSize: 7.4 },
  );
  s.addText('隧道 4094:18148 → 3090:18048 已验 0.38s 回复「白色」。*含 pred50k 2.3 GB，余 5.2 GB 安全余量。', {
    x: 6.88, y: 5.96, w: 5.89, h: 0.40, fontFace: FONT_ZH, fontSize: 7.5, color: C.body,
  });

  addDarkBar(s, 6.58, '关键启示：', '490 页暴露了纯视觉 DGL 漏检轻损与 4 页空掩码两大硬伤；3090 4 并发 Qwen3.8-27B 已就绪，直接支撑 GGL 几何引导复核。');
}

// =========================================================================
// SLIDE 11: GGL · REGION NET
// =========================================================================
{
  const s = pptx.addSlide();
  addHeader(
    s,
    'GGL · REGION NET',
    '11 / 16',
    'Geometry-Guided Localization：YD 整页特征与 TinyRegionUNet',
    '免训练 YD 几何特征验证 + 1,174 页冻结 YD 预计算（523s）+ 0.71M 轻量化整页损伤检测器（<15 ms/页 · 0/112 空掩码）',
  );

  addCard(s, 0.42, 1.24, 6.42, 2.75, C.teal);
  addCardTitle(s, 0.42, 1.24, 6.42, 'TinyRegionUNet 三臂与集成（n=85,683 未见字）', '0.71M · <15 ms', C.teal);
  addStyledTable(
    s,
    [
      ['模型 / 集成', 'ROC-AUC', 'PR-AUC', 'F1', 'val F1/L*', 'test F1/L*'],
      ['M0_Y_only', { text: '0.9320', mono: true }, { text: '0.8735', mono: true }, { text: '0.7781', mono: true }, '0.9031/55.7', '0.7761/19.9'],
      ['M1_YD_only', { text: '0.9233', mono: true }, { text: '0.8578', mono: true }, { text: '0.7634', mono: true }, 'L=0.51/26.3', 'L=0.51/13.8'],
      ['M2_Y_plus_YD', { text: '0.9301', mono: true }, { text: '0.8701', mono: true }, { text: '0.7746', mono: true }, '—', '—'],
      ['ENS (M0+M1)', { text: '0.9352', mono: true }, { text: '0.8779', mono: true }, '—', '—', '—'],
      [
        { text: '★ ENS (M0+M1+M2)', bold: true, color: C.teal, fill: C.mint },
        { text: '0.9356', mono: true, bold: true, color: C.teal, fill: C.mint },
        { text: '0.8784', mono: true, bold: true, color: C.teal, fill: C.mint },
        { text: '—', fill: C.mint },
        { text: '0.9079', bold: true, color: C.teal, fill: C.mint },
        { text: '0.7795', bold: true, color: C.teal, fill: C.mint },
      ],
    ],
    { x: 0.54, y: 1.58, w: 6.18, colW: [1.52, 0.88, 0.88, 0.78, 1.06, 1.06], rowH: 0.26, fontSize: 7.1 },
  );
  s.addText('免训练 CV（12 页）：YD dr_wide 胜 test21（PR 0.4201）；R1s resid 轻损召回 0.68；原始 rough 无效（AUC 0.545）。', {
    x: 0.54, y: 3.60, w: 6.18, h: 0.34, fontFace: FONT_ZH, fontSize: 7.2, color: C.body,
  });

  addCard(s, 0.42, 4.12, 6.42, 2.32, C.amber);
  addCardTitle(s, 0.42, 4.12, 6.42, 'YD 与几何特征 7 列直拍（FS_2_284_1）', '非 490 页', C.amber);
  s.addImage({ path: asset('FS_2_284_1_7col_v2.jpg'), x: 0.56, y: 4.48, w: 6.14, h: 1.62, sizing: { type: 'contain', w: 6.14, h: 1.62 } });
  s.addText('原图 ｜ GT 框 ｜ YD 深度 ｜ 掠射光 ｜ dr_wide ｜ R1s 残差 ｜ 几何候选', {
    x: 0.56, y: 6.14, w: 6.14, h: 0.22, align: 'center', fontFace: FONT_ZH, fontSize: 7.2, color: C.muted,
  });

  addCard(s, 7.00, 1.24, 5.91, 2.75, C.teal);
  addCardTitle(s, 7.00, 1.24, 5.91, 'val2 竖排整页区域预测（FS_2_284_1）');
  s.addImage({ path: asset('FS_2_284_1_region.jpg'), x: 7.14, y: 1.58, w: 5.63, h: 2.04, sizing: { type: 'contain', w: 5.63, h: 2.04 } });
  s.addText('M0+M1+M2 整页概率图与候选框 · 0/112 空掩码', {
    x: 7.14, y: 3.68, w: 5.63, h: 0.24, align: 'center', fontFace: FONT_ZH, fontSize: 7.4, color: C.muted,
  });

  addCard(s, 7.00, 4.12, 5.91, 2.32, C.teal);
  addCardTitle(s, 7.00, 4.12, 5.91, 'test21 横排整页预测（FS_21_389_2）');
  s.addImage({ path: asset('FS_21_389_2_region.jpg'), x: 7.14, y: 4.46, w: 5.63, h: 0.96, sizing: { type: 'contain', w: 5.63, h: 0.96 } });
  s.addText(
    '诚实结论 1：单模型 M2 (Y+YD) 略低 M0（0.9301 vs 0.9320），但异构集成创最优 AUC 0.9356 / PR 0.8784，证实特征互补。\n' +
    '诚实结论 2：已停用 4090 旧 DGL 服务，直接采用 HIRBench-DGL/real 1,114 页 GT 框严谨对照。',
    { x: 7.14, y: 5.52, w: 5.63, h: 0.84, fontFace: FONT_ZH, fontSize: 7.5, color: C.body, lineSpacingMultiple: 1.24 },
  );

  addDarkBar(s, 6.58, '物理意义升级：', 'TinyRegionUNet 以 0.71M 参数与 15 ms 延迟完成整页破损打框，完全避开逐字调用 VLM，为 Agent v7 与 3D 转台提供候选区。');
}

// =========================================================================
// SLIDE 12: GGL · VLM AGENTS
// =========================================================================
{
  const s = pptx.addSlide();
  addHeader(
    s,
    'GGL · VLM AGENTS',
    '12 / 16',
    'Agent v7 多工具复核消融（6-cell 条带 · n=240 均衡 GT 字）',
    '验证 YD 几何图、同页完好字锚点、分位数数值与 G4+4向掠射光升级对 Qwen3.8-27B 误报与召回的真实影响',
  );

  addCard(s, 0.42, 1.24, 6.46, 3.16, C.teal);
  addCardTitle(s, 0.42, 1.24, 6.46, '核心工具消融对照（3090 Qwen3.8-27B）', '同预算公平对比', C.teal);
  addStyledTable(
    s,
    [
      ['实验 / 工具', 'Acc', 'F1', 'P', 'R / FP_r', 'test FP', '说明'],
      ['A3 单字纯图', { text: '0.658', mono: true }, { text: '0.494', mono: true }, '—', '—', '—', '无上下文'],
      ['orig (6-cell)', { text: '0.646', mono: true }, { text: '0.669', mono: true }, '—', '—', '—', '纯视觉条带'],
      ['y2d_heat', { text: '0.692', mono: true }, { text: '0.664', mono: true }, '—', '—', '—', '+4.6pp Acc'],
      [
        { text: 'yd_only_heat', bold: true, color: C.teal, fill: C.mint },
        { text: '0.713', mono: true, bold: true, color: C.teal, fill: C.mint },
        { text: '0.706', mono: true, bold: true, color: C.teal, fill: C.mint },
        { text: '—', fill: C.mint },
        { text: '0.53/0.57/0.97', mono: true, fill: C.mint },
        { text: '0.56', mono: true, fill: C.mint },
        { text: 'L/M/S 召回', fill: C.mint },
      ],
      ['T1 同页锚点', '—', '—', '—', '—', { text: '0.00', mono: true, bold: true, color: C.teal }, '清零误报'],
      ['T5 锚点+百分位', { text: '0.696', mono: true }, { text: '0.664', mono: true }, { text: '0.742', mono: true }, 'FP_r=0.08', '—', '替 z-score'],
      [
        { text: '★ T6 G4+raking', bold: true, color: C.teal, fill: C.mint },
        { text: '0.713', mono: true, bold: true, color: C.teal, fill: C.mint },
        { text: '0.699', mono: true, bold: true, color: C.teal, fill: C.mint },
        { text: '0.734', mono: true, fill: C.mint },
        { text: 'FP_r=0.10', fill: C.mint },
        { text: '0.06', mono: true, fill: C.mint },
        { text: '+21.3pp 疑难', bold: true, color: C.teal, fill: C.mint },
      ],
      [{ text: 'T7 3×3 双视窗', bold: true, color: C.amber, fill: C.amberBg }, { text: '—', fill: C.amberBg }, { text: '0.454', mono: true, fill: C.amberBg }, { text: '—', fill: C.amberBg }, { text: '—', fill: C.amberBg }, { text: '—', fill: C.amberBg }, { text: '字小召回降', fill: C.amberBg }],
    ],
    { x: 0.54, y: 1.56, w: 6.22, colW: [1.34, 0.62, 0.62, 0.60, 1.24, 0.68, 1.12], rowH: 0.25, fontSize: 6.9 },
  );
  s.addText('T6 在疑难升级子集 (n=84) 较 T5 提升 +21.3 pp F1；T7 数值特征 nbr_max_dr AUC = 0.8009。', {
    x: 0.54, y: 4.10, w: 6.22, h: 0.24, fontFace: FONT_ZH, fontSize: 7.2, color: C.muted,
  });

  addCard(s, 0.42, 4.54, 6.46, 1.92, C.teal);
  addCardTitle(s, 0.42, 4.54, 6.46, 'T1 同页完好字锚点示例（strip_same_page）', 'test FP_r 0.56→0.00', C.teal);
  s.addImage({ path: asset('strip_same_page.png'), x: 0.56, y: 4.90, w: 6.18, h: 1.44, sizing: { type: 'contain', w: 6.18, h: 1.44 } });

  addCard(s, 7.04, 1.24, 5.87, 3.16, C.teal);
  addCardTitle(s, 7.04, 1.24, 5.87, 'F1 跨方案演进（n=240 → 整页 U-Net）');
  s.addImage({ path: asset('ggl_f1_progression.png'), x: 7.18, y: 1.60, w: 5.59, h: 2.46, sizing: { type: 'contain', w: 5.59, h: 2.46 } });
  s.addText('同页完好字锚点 + G4+raking 升级兼得高 F1 与低误报', {
    x: 7.18, y: 4.10, w: 5.59, h: 0.22, align: 'center', fontFace: FONT_ZH, fontSize: 7.3, color: C.muted,
  });

  addCard(s, 7.04, 4.54, 5.87, 1.92, C.amber);
  addCardTitle(s, 7.04, 4.54, 5.87, '4 向平滑掠射光（raking_4dir）', 'σ=1.0, z=1.0', C.amber);
  s.addImage({ path: asset('tool_raking_4dir_smooth.png'), x: 7.40, y: 4.90, w: 5.15, h: 1.46, sizing: { type: 'contain', w: 5.15, h: 1.46 } });

  addDarkBar(s, 6.58, '核心教训：', 'VLM 对绝对灰度极易误报，必须给出页内完好参照与归一化百分位；3D/多角度证据只适合按疑难区域按需升级调用。');
}

// =========================================================================
// SLIDE 13: FRONTEND VLM BENCHMARK & CHARACTER GROUNDING (NEW)
// =========================================================================
{
  const s = pptx.addSlide();
  addHeader(
    s,
    'VLM & GROUNDING',
    '13 / 16',
    '前段 VLM 公平评测、读取粒度 G1–G5 与打框三义',
    '同网格同修正 GT 严苛评测：整列 plain 全面优于半列与逐格；完整 Agent 达 0.991/1.000；AutoHDR+晶格补全高白斑漏检',
  );

  addCard(s, 0.42, 1.24, 6.46, 2.90, C.teal);
  addCardTitle(s, 0.42, 1.24, 6.46, '前段 VLM 四变体与原生 HSR 公平对照', '同网格 · 修正 GT', C.teal);
  addStyledTable(
    s,
    [
      ['场景 / 变体', 'FS159 ACC', 'FS138 ACC', '耗时/页', '关键特征'],
      [{ text: 'Q4P (Qwen4 plain)', bold: true, color: C.teal, fill: C.mint }, { text: '0.9060', mono: true, bold: true, color: C.teal, fill: C.mint }, { text: '0.9236', mono: true, bold: true, color: C.teal, fill: C.mint }, { text: '~19 s', bold: true, color: C.teal, fill: C.mint }, { text: '最快最稳 (4 并发)', fill: C.mint }],
      ['Q27H (Qwen27 half)', { text: '0.8702', mono: true }, { text: '0.9127', mono: true }, '102–112 s', '劣于同模型整列 plain'],
      ['BAGELP / BAGELN', { text: '0.667 / 0.844', mono: true }, { text: '0.686 / 0.921', mono: true }, '72s / 42s', '列条崩溃 · 草稿无框位'],
      ['HSR 原生 (草稿→6轮)', { text: '0.877→0.864', mono: true }, { text: '0.921→0.917', mono: true }, '257–357 s', '6 轮反思净微降'],
      [{ text: '★ 完整 Agent (FULL)', bold: true, color: C.teal, fill: C.mint }, { text: '0.9911', mono: true, bold: true, color: C.teal, fill: C.mint }, { text: '1.0000', mono: true, bold: true, color: C.teal, fill: C.mint }, { text: '132–137 s', bold: true, fill: C.mint }, { text: '有字格对齐 99.8%', bold: true, color: C.teal, fill: C.mint }],
    ],
    { x: 0.56, y: 1.58, w: 6.18, colW: [1.62, 1.06, 1.06, 0.92, 1.52], rowH: 0.28, fontSize: 7.2 },
  );
  s.addText(
    '读取粒度 (Qwen27)：G1 逐格 0.757/0.797 (255s) → G2 半列 0.873/0.913 → G3 整列 plain 0.917/0.943 (~20s)；\n' +
    '去搜索消融：检索对齐贡献 +52/+39 字；弹性网格贡献 +8/+4 字且空白拒识 11/11 vs 刚性 3/11。',
    { x: 0.56, y: 3.42, w: 6.18, h: 0.64, fontFace: FONT_ZH, fontSize: 7.4, color: C.body, lineSpacingMultiple: 1.24 },
  );

  addCard(s, 0.42, 4.28, 6.46, 2.16, C.amber);
  addCardTitle(s, 0.42, 4.28, 6.46, '打框三义与 Character Grounding（格框 / 紧框 / 损伤框）', '中心误差 ~2 px', C.amber);
  addStyledTable(
    s,
    [
      ['打框方式', 'FS159 F1', 'FS138 F1', '视觉子集 R', '中心误差 / 诊断'],
      ['墨迹紧框 / 中心融合 B', { text: '0.985', bold: true, color: C.teal }, { text: '0.999', bold: true, color: C.teal }, { text: '1.00 / 1.00', bold: true, color: C.teal }, '2.24 / 2.55 px · 面积缩至 1.21×'],
      ['AutoHDR 检测 (A2)', '0.941', '0.952', '0.655 / 0.926', '清晰字准，但高白斑成片漏检'],
      [{ text: '★ AutoHDR+晶格 (A6)', bold: true, color: C.teal, fill: C.mint }, { text: '0.948', fill: C.mint }, { text: '0.954', fill: C.mint }, { text: '1.00 / 0.963', bold: true, color: C.teal, fill: C.mint }, { text: '晶格补回白斑锚点', fill: C.mint }],
      ['DGL / RapidOCR', '损 R=0.723', '损 R=0.907', 'Rapid 0.11–0.49', 'DGL 专职损伤；RapidOCR 竖排失效'],
    ],
    { x: 0.56, y: 4.62, w: 6.18, colW: [1.62, 0.86, 0.86, 1.04, 1.80], rowH: 0.31, fontSize: 7.1 },
  );

  addCard(s, 7.04, 1.24, 5.87, 2.58, C.teal);
  addCardTitle(s, 7.04, 1.24, 5.87, 'HSR 6 轮反思逐格错误标注（FS159）', '耗时 13–18× Q4P', C.amber);
  s.addImage({ path: asset('hsr_fs159_errors.jpg'), x: 7.18, y: 1.60, w: 5.59, h: 1.86, sizing: { type: 'contain', w: 5.59, h: 1.86 } });
  s.addText('红框为变体口径错格（对齐缺位 12 + 异体 6 + 真错 15），整页反思无净字符收益。', {
    x: 7.18, y: 3.52, w: 5.59, h: 0.24, align: 'center', fontFace: FONT_ZH, fontSize: 7.2, color: C.muted,
  });

  addCard(s, 7.04, 3.96, 5.87, 2.48, C.amber);
  addCardTitle(s, 7.04, 3.96, 5.87, 'AutoHDR 漏检审计 vs AutoHDR+晶格融合 (FS159)', 'R: 0.655 → 1.00', C.teal);
  s.addImage({ path: asset('FS159_autohdr_audit.jpg'), x: 7.18, y: 4.32, w: 2.72, h: 1.78, sizing: { type: 'contain', w: 2.72, h: 1.78 } });
  s.addImage({ path: asset('FS159_fusion_audit.jpg'), x: 10.04, y: 4.32, w: 2.72, h: 1.78, sizing: { type: 'contain', w: 2.72, h: 1.78 } });
  s.addText('A2 纯 AutoHDR（红=重白斑漏检）', { x: 7.18, y: 6.14, w: 2.72, h: 0.22, align: 'center', fontFace: FONT_ZH, fontSize: 7.2, color: C.red });
  s.addText('A6 AutoHDR+晶格融合（漏检清零）', { x: 10.04, y: 6.14, w: 2.72, h: 0.22, align: 'center', fontFace: FONT_ZH, fontSize: 7.2, color: C.teal });

  addDarkBar(s, 6.58, '归因结论：', '弹性网格解锁可读性，整列 plain VLM 提供高质查询词，检索+SW 对齐负责纠错（+52/+39 字），DGL 门控与白斑掩码负责保护原迹。');
}

// =========================================================================
// SLIDE 14: EDGE AGENT v9.4 / v9.4.2 CHALK & BRIDGE (NEW)
// =========================================================================
{
  const s = pptx.addSlide();
  addHeader(
    s,
    'EDGE AGENT v9.4.2',
    '14 / 16',
    '白斑抗干扰网格、零泄漏掩码与跨列尾段桥接攻坚',
    '解决 6 大真实边缘与白斑根因 · 未提交高白斑泄漏 18/7 → 0/0 · 全量 steles_test_60 (n=60) 复验零重叠 · 28/28 单测全过',
  );

  addCard(s, 0.42, 1.24, 6.46, 3.00, C.teal);
  addCardTitle(s, 0.42, 1.24, 6.46, 'v9.4d / v9.4.2 终版双页实机量化验收', 'GPU3 零重启 · 28/28 单测', C.teal);
  addStyledTable(
    s,
    [
      ['验收指标', 'FS159 (#fed92f / #97bec7)', 'FS138 (#793c96)'],
      ['端到端耗时 (30 步)', { text: '137.0 s / 142.0 s', bold: true }, { text: '132.0 s', bold: true }],
      ['正文对齐格数', { text: '447 / 459 (+13 跨列恢复)', bold: true, color: C.teal }, { text: '458 / 459', bold: true, color: C.teal }],
      [{ text: '未提交高白斑泄漏', bold: true, color: C.teal, fill: C.mint }, { text: '0（原 18 处清零）', bold: true, color: C.teal, fill: C.mint }, { text: '0（原 7 处清零）', bold: true, color: C.teal, fill: C.mint }],
      ['全页重叠 / 简体泄漏', { text: '0 / 0', bold: true }, { text: '0 / 0', bold: true }],
      ['右缘经题 C01', '觀佛三昧海九 二 器', '觀佛三昧海經六 二'],
      ['左缘落款 C29', '施主陳國別駕 (6/6 正压)', '施主陳國別駕 天慶元年 (10/10)'],
    ],
    { x: 0.56, y: 1.58, w: 6.18, colW: [1.72, 2.30, 2.16], rowH: 0.27, fontSize: 7.3 },
  );
  s.addText(
    '6 项核心改造：① 白斑免疫弹性 y 网格 + 累积漂移锚定（C15_R17 cy: 946→937.5）；② chalk_safe 掩码强制置零；\n' +
    '③ 双模式跨列尾段桥接 + 1,980 字滑窗（修复 300 字截断）；④ 经题 3× 防「二→一」；⑤ 交换裁判多数投票 + 落款连续段保护；⑥ infer.py 字体居中（8px→0px）。',
    { x: 0.56, y: 3.52, w: 6.18, h: 0.66, fontFace: FONT_ZH, fontSize: 7.2, color: C.body, lineSpacingMultiple: 1.22 },
  );

  addCard(s, 0.42, 4.38, 6.46, 2.06, C.amber);
  addCardTitle(s, 0.42, 4.38, 6.46, '修复前漏洞审计：旧版 M4_stele 掩码向未提交高白斑泄漏', '18/7 → 0/0', C.amber);
  s.addImage({ path: asset('FS159_mask_m4_stele.jpg'), x: 0.56, y: 4.72, w: 6.18, h: 1.62, sizing: { type: 'contain', w: 6.18, h: 1.62 } });

  addCard(s, 7.04, 1.24, 5.87, 2.55, C.teal);
  addCardTitle(s, 7.04, 1.24, 5.87, 'FS159 左缘终版（C27 跨列 + C28 + C29 6/6）', 'v9.4d / v9.4.2', C.teal);
  s.addImage({ path: asset('v94d_FS159_left.jpg'), x: 7.18, y: 1.58, w: 5.59, h: 1.88, sizing: { type: 'contain', w: 5.59, h: 1.88 } });
  s.addText('完整恢复「說於往昔本生因緣唯」「願世尊加我威神」（无假佛告）与「施主陳國別駕」', {
    x: 7.18, y: 3.52, w: 5.59, h: 0.22, align: 'center', fontFace: FONT_ZH, fontSize: 7.2, color: C.muted,
  });

  addCard(s, 7.04, 3.94, 5.87, 2.50, C.teal);
  addCardTitle(s, 7.04, 3.94, 5.87, 'C15_R17「中」锚定 & C16_R16「釋」重锚终版', 'steles_test_60 0 重叠', C.teal);
  s.addImage({ path: asset('bagel_fs159_c15_r17_final.jpg'), x: 7.18, y: 4.30, w: 5.59, h: 1.78, sizing: { type: 'contain', w: 5.59, h: 1.78 } });
  s.addText('全量 60 张合成拓片复验：总重叠 0、最大行高比 1.011、平均 1.005、flagged 0', {
    x: 7.18, y: 6.14, w: 5.59, h: 0.22, align: 'center', fontFace: FONT_ZH, fontSize: 7.2, color: C.muted,
  });

  addDarkBar(s, 6.58, '工程结论：', '边缘与白斑长尾问题必须通过「物理白斑免疫 + 确定性窗桥接 + 多数投票校验」组合消除，避免把长尾漂移带入下游图像生成。');
}

// =========================================================================
// SLIDE 15: BAGEL-AS-AGENT TOOLS AUDIT (NEW)
// =========================================================================
{
  const s = pptx.addSlide();
  addHeader(
    s,
    'BAGEL TOOLS AUDIT',
    '15 / 16',
    'BAGEL-as-Agent 离线实测：纯文本循环 vs 生成图回灌',
    '复用 GPU3 常驻 UniHIR (/api/caption) 系统评测 Arm A–E2，实证验证「生成图不回灌」与模型分工边界',
  );

  addCard(s, 0.42, 1.24, 6.46, 2.50, C.teal);
  addCardTitle(s, 0.42, 1.24, 6.46, 'Arm A–D：BAGEL 接入外部工具全维度实测', 'vs 原生管线 / Qwen27', C.teal);
  addStyledTable(
    s,
    [
      ['任务臂', 'BAGEL 实测结果', '对照与失效根因'],
      ['Arm A 整页草稿', 'caption_only 6 / 59', '原生带 DGL 图 41 / 59（缺草稿上下文）'],
      ['Arm B 整列转写', '0.027–0.875 极不稳', '仅 FS138 经题证据 1.000；长列背诵经文'],
      ['Arm C 单格 5 臂', '纯图 0/13 · 双选 2/7', '上下文 0/12（抄邻字），训练前言劫持输出'],
      [
        { text: 'Arm D 交换裁判', bold: true, color: C.red, fill: C.redBg },
        { text: '0 / 3 一致（全灭）', bold: true, color: C.red, fill: C.redBg },
        { text: 'Qwen3.8-27B 8/8=100%；BAGEL 无法遵 JSON', fill: C.redBg },
      ],
    ],
    { x: 0.56, y: 1.58, w: 6.18, colW: [1.44, 1.88, 2.86], rowH: 0.38, fontSize: 7.5 },
  );

  addCard(s, 0.42, 3.88, 6.46, 2.56, C.amber);
  addCardTitle(s, 0.42, 3.88, 6.46, 'Arm E2：整页 HSR 24 框循环（初始 15/24 = 0.625）', '生成图回灌净负收益', C.amber);
  addStyledTable(
    s,
    [
      ['循环状态臂', 'Round 1', 'Round 2', '轨迹诊断'],
      [
        { text: '★ 纯文本状态（重绘蓝框）', bold: true, color: C.teal, fill: C.mint },
        { text: '0.708 (17/24)', mono: true, bold: true, color: C.teal, fill: C.mint },
        { text: '0.708', mono: true, bold: true, color: C.teal, fill: C.mint },
        { text: '唯一净正向（+2 框），零额外生成耗时', fill: C.mint },
      ],
      ['文本状态 + 检索证据', { text: '0.542 (13/24)', mono: true }, { text: '0.458', mono: true }, '证据触发幻觉串字「圓滿覺」，污染正确框'],
      [
        { text: '生成图状态（每轮生图）', bold: true, color: C.red, fill: C.redBg },
        { text: '0.708 (17/24)', mono: true, fill: C.redBg },
        { text: '0.625 (回落)', mono: true, bold: true, color: C.red, fill: C.redBg },
        { text: '对自家生成图二次幻觉，额外耗 ~65s/轮', fill: C.redBg },
      ],
      ['生成图 + 检索证据', { text: '0.542', mono: true }, { text: '0.542', mono: true }, '幻觉化且生成图无任何挽回'],
    ],
    { x: 0.56, y: 4.22, w: 6.18, colW: [1.80, 1.04, 0.94, 2.40], rowH: 0.39, fontSize: 7.3 },
  );

  addCard(s, 7.04, 1.24, 5.87, 3.24, C.teal);
  addCardTitle(s, 7.04, 1.24, 5.87, 'E2 实拍：原图 ｜ 文本臂 ｜ 生成图臂第 2 轮', '自幻觉证据', C.amber);
  s.addImage({ path: asset('bagel_e2_text_vs_gen.jpg'), x: 7.18, y: 1.60, w: 5.59, h: 2.48, sizing: { type: 'contain', w: 5.59, h: 2.48 } });
  s.addText('第 2 轮生成图纹理已偏离原拓片，BAGEL 将 C28_R03 连续枚举为「威神施主陳國別」串字。', {
    x: 7.18, y: 4.14, w: 5.59, h: 0.26, align: 'center', fontFace: FONT_ZH, fontSize: 7.2, color: C.muted,
  });

  addCard(s, 7.04, 4.62, 5.87, 1.82, C.dark);
  addCardTitle(s, 7.04, 4.62, 5.87, '架构分工定案（经 5 轮接入迭代仍成立）', '解耦更优', C.teal);
  s.addText(
    '1. 保留原版纯文本 HSR 设计：生成图不喂回反思循环，既省 ~65s/轮又避免自幻觉退化。\n\n' +
    '2. 明确模型职责边界：BAGEL 专职原生 DGL/AR 生成与风格一致性；单字/列读/交换裁判由通用 VLM（Qwen4 / Qwen27）+ 确定性算法门控承担。',
    { x: 7.18, y: 5.00, w: 5.59, h: 1.32, fontFace: FONT_ZH, fontSize: 8.1, color: C.body, lineSpacingMultiple: 1.25 },
  );

  addDarkBar(s, 6.58, '方法论启示：', '不是「工具没用」，而是强微调统一模型的输入与格式分布锁定在整页原生路径；通用 VLM 推理与专用生成解耦是当前最优架构。');
}

// =========================================================================
// SLIDE 16: 3D TURNTABLE & GLOBAL ROADMAP
// =========================================================================
{
  const s = pptx.addSlide();
  addHeader(
    s,
    '3D TOOLS & ROADMAP',
    '16 / 16',
    '博物馆级 3D 转台工具复核与 2027 全局交付路线图',
    '对 TinyRegionUNet 提出的 60 个候选区域（30 TP + 30 FP）执行陶土浮雕 3D 复核，并明确四卡收口与闭环集成路线',
  );

  const figs = [
    ['v2_tp_large_FS_21_270_2.png', 'TP 大面积剥落 · FS_21_270_2', '宽尺度凹陷与断崖清晰可见', C.teal],
    ['v2_tp_med_FS_21_51_1.png', 'TP 中等缺损 · FS_21_51_1', '绿色 3D 轮廓紧贴候选区', C.teal],
    ['v2_fp_FS_2_176_1.png', 'FP 完好字误报被拒 · FS_2_176_1', '整齐刻槽特征 → 精准拒绝', C.red],
  ];
  figs.forEach(([img, ttl, sub, acc], i) => {
    const fx = 0.42 + i * 4.22;
    addCard(s, fx, 1.24, 4.05, 3.06, acc);
    s.addImage({ path: asset(img), x: fx + 0.14, y: 1.36, w: 3.77, h: 2.34, sizing: { type: 'contain', w: 3.77, h: 2.34 } });
    s.addText(ttl, { x: fx + 0.12, y: 3.74, w: 3.81, h: 0.24, align: 'center', fontFace: FONT_ZH, fontSize: 8.6, bold: true, color: C.ink });
    s.addText(sub, { x: fx + 0.12, y: 3.98, w: 3.81, h: 0.24, align: 'center', fontFace: FONT_ZH, fontSize: 7.4, color: C.muted });
  });

  addCard(s, 0.42, 4.44, 12.49, 1.24, C.amber);
  addCardTitle(s, 0.42, 4.44, 7.60, '整区 3D 转台定量复核（60 区域：30 TP + 30 FP）');
  addStyledTable(
    s,
    [
      ['渲染模式', 'Acc', 'F1', 'P', 'R', 'FP 拒识 / TP'],
      ['R1_topdown / R2 v1 噪点', '0.583 / 0.533', '0.590 / 0.125', '0.581 / 1.000', '0.600 / 0.067', 'v1 仅 2 TP'],
      [
        { text: '★ R3 v2 陶土+3D 轮廓', bold: true, color: C.teal, fill: C.mint },
        { text: '0.600', bold: true, color: C.teal, fill: C.mint },
        { text: '0.368', bold: true, color: C.teal, fill: C.mint },
        { text: '0.875', bold: true, color: C.teal, fill: C.mint },
        { text: '0.233', fill: C.mint },
        { text: 'TN=29/30 (96.7%)', bold: true, color: C.teal, fill: C.mint },
      ],
    ],
    { x: 0.56, y: 4.78, w: 7.75, colW: [2.05, 1.15, 1.10, 1.10, 1.05, 1.30], rowH: 0.26, fontSize: 7.3 },
  );
  s.addText(
    'v2 修复：高斯平滑 · z_scale=7.5 · 暖陶土无纹理着色 · 绿色 3D 轮廓。\n' +
    '诚实局限：精确率 0.875 极高、拒伪 96.7%，但召回 0.233 偏保守，宜作高置信拒伪复核。',
    { x: 8.52, y: 4.74, w: 4.24, h: 0.86, fontFace: FONT_ZH, fontSize: 7.8, color: C.body, lineSpacingMultiple: 1.28 },
  );

  s.addShape('roundRect', { x: 0.42, y: 5.82, w: 12.49, h: 1.36, rectRadius: 0.06, fill: { color: C.dark }, line: { type: 'none' } });
  const cols = [
    ['① 当前运行中（零打扰收口）', C.mintText, '• 4094 GPU 2：YD refine (step 11,050)→P6\n• 4094 GPU 3：Qwen21 256² (2,575)→192²\n• 4094 GPU 0：HSR50（3/50 已分析）\n• 3090：qwen27 (18048) 常驻在线'],
    ['② 短期评测与关键改进', 'FBF2E4', '• YD V7.1 完成一次性 real490 评测\n• 重做去域差 P2 DS（高通 + R1 噪声）\n• 对比 Qwen21 256² vs 192² & 0.8B TE 蒸馏\n• 切换 Q27 部署为 G3 整列 plain 呈现'],
    ['③ 中期 GGL → 端到端闭环', C.mintText, '• TinyRegionUNet 集成替换 DGL 补轻损\n• 输出 Damage / Preserve / Uncertainty 三图\n• 提升 R3 转台召回 + 双模型生成路由\n• GPU 0 释放后再评估 Qwen-Image 工具'],
  ];
  cols.forEach(([h, hc, b], i) => {
    const cx = 0.60 + i * 4.10;
    s.addText(h, { x: cx, y: 5.90, w: 3.90, h: 0.24, fontFace: FONT_ZH, fontSize: 9.0, bold: true, color: hc });
    s.addText(b, { x: cx, y: 6.16, w: 3.90, h: 0.96, fontFace: FONT_ZH, fontSize: 7.6, color: C.darkText, lineSpacingMultiple: 1.24 });
  });
}

await pptx.writeFile({ fileName: OUT_PPTX });
console.log(`Generated 16-slide PPTX successfully: ${OUT_PPTX}`);
