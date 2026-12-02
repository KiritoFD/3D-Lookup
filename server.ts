import express from 'express';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { GoogleGenAI } from '@google/genai';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = 3000;
const isProd = process.env.NODE_ENV === 'production';

// Approved local classical epigraphy corpus (multi-edition & cross-stele attribution bank)
interface CorpusDoc {
  id: string;
  title: string;
  edition: string;
  url: string;
  text: string;
}

const APPROVED_CORPUS: CorpusDoc[] = [
  {
    id: 'qzw_zhiyong_001',
    title: '智永真草千字文（关中本）',
    edition: '北宋大观三年西安碑林刻石本',
    url: 'corpus://stele3d/qzw_zhiyong_001',
    text: '天地玄黃宇宙洪荒日月盈昃辰宿列張寒來暑往秋收冬藏閏餘成歲律呂調陽雲騰致雨露結為霜',
  },
  {
    id: 'qzw_variant_003',
    title: '敦煌写本千字文异文对照（S.2512）',
    edition: '敦煌遗书 S.2512 唐写本异文系统',
    url: 'corpus://stele3d/qzw_variant_003',
    text: '天地玄黃宇宙洪荒日月盈仄辰宿列張寒來暑往秋收冬藏閏餘成歲律呂調陽雲騰致雨露結為霜',
  },
  {
    id: 'qzw_ouyang_002',
    title: '欧阳询楷书千字文',
    edition: '唐楷碑刻校勘本',
    url: 'corpus://stele3d/qzw_ouyang_002',
    text: '天地玄黄宇宙洪荒日月盈昃辰宿列張寒來暑往秋收冬藏閏餘成歲律呂調陽雲騰致雨露結為霜金生麗水玉出崑岡',
  },
  {
    id: 'qzw_parallel_yijing_005',
    title: '《周易·丰卦》典源并出句（易混归因对照）',
    edition: '唐开成石经周易刻石本',
    url: 'corpus://stele3d/qzw_parallel_yijing_005',
    text: '日中則昃月盈則食天地盈虛與時消息而況於人乎況於鬼神乎',
  },
  {
    id: 'jiuchenggong_006',
    title: '欧阳询·九成宫醴泉铭',
    edition: '唐贞观六年立石 · 麟游原碑',
    url: 'corpus://stele3d/jiuchenggong_006',
    text: '九成宮醴泉銘維貞觀六年孟夏之月皇帝避暑乎九成之宮',
  },
  {
    id: 'yuanmi_muzhiming_004',
    title: '北魏元谧墓志铭',
    edition: '洛阳出土北魏正光五年石刻录文',
    url: 'corpus://stele3d/yuanmi_muzhiming_004',
    text: '魏故使持節征南將軍侍中司州牧趙郡貞景王墓誌銘君諱謐字安樂河南洛陽人也',
  },
  {
    id: 'zhangmenglong_007',
    title: '北魏·鲁郡太守张猛龙清颂碑',
    edition: '北魏正光三年曲阜孔庙原碑',
    url: 'corpus://stele3d/zhangmenglong_007',
    text: '魏魯郡太守張府君清頌之碑君諱猛龍字神回南陽白水人也',
  },
  {
    id: 'lanting_dingwu_008',
    title: '定武兰亭序（五字损本）',
    edition: '北宋定武石刻传世拓本',
    url: 'corpus://stele3d/lanting_dingwu_008',
    text: '此地有崇山峻嶺茂林脩竹又有清流激湍映帶左右引以為流觴曲水',
  },
  {
    id: 'zhangqian_009',
    title: '东汉·荡阴令张迁表颂',
    edition: '东汉中平三年泰安岱庙原碑',
    url: 'corpus://stele3d/zhangqian_009',
    text: '君諱遷字公方陳留己吾人也克壯于國',
  },
  {
    id: 'huangfudan_010',
    title: '欧阳询·皇甫诞碑',
    edition: '唐贞观年间西安碑林原碑',
    url: 'corpus://stele3d/huangfudan_010',
    text: '隋柱國左光祿大夫皇甫君碑大唐歐陽詢書',
  },
];

function compactText(input: string): string {
  return input.replace(/[^\p{L}\p{N}□]/gu, '');
}

function ngrams(text: string): Set<string> {
  const clean = text.replace(/□/g, '');
  const set = new Set<string>();
  for (const n of [2, 3, 4]) {
    for (let i = 0; i <= clean.length - n; i++) {
      set.add(clean.slice(i, i + n));
    }
  }
  return set;
}

function searchLocalCorpus(contextTemplate: string, topK = 4) {
  const compact = compactText(contextTemplate);
  const gapIdx = compact.indexOf('□');
  const leftAnchor = gapIdx >= 0 ? compact.slice(Math.max(0, gapIdx - 4), gapIdx) : compact.slice(0, 4);
  const rightAnchor = gapIdx >= 0 ? compact.slice(gapIdx + 1, gapIdx + 5) : '';
  const queryGrams = ngrams(compact);

  const hits: Array<{
    id: string;
    title: string;
    edition: string;
    url: string;
    snippet: string;
    score: number;
    matchedChar: string | null;
    authority: string;
  }> = [];

  for (const doc of APPROVED_CORPUS) {
    const docGrams = ngrams(doc.text);
    let score = 0;
    let longest = '';
    for (const g of queryGrams) {
      if (docGrams.has(g)) {
        score += g.length * g.length;
        if (g.length > longest.length) longest = g;
      }
    }
    if (score === 0) continue;

    let matchedChar: string | null = null;
    if (leftAnchor.length >= 2) {
      const idx = doc.text.indexOf(leftAnchor);
      if (idx >= 0 && idx + leftAnchor.length < doc.text.length) {
        const cand = doc.text[idx + leftAnchor.length];
        if (!rightAnchor || doc.text.slice(idx + leftAnchor.length + 1).startsWith(rightAnchor.slice(0, 1))) {
          matchedChar = cand;
        } else {
          matchedChar = cand;
        }
      }
    } else if (rightAnchor.length >= 2) {
      const idx = doc.text.indexOf(rightAnchor);
      if (idx > 0) {
        matchedChar = doc.text[idx - 1];
      }
    }

    const pos = Math.max(0, doc.text.indexOf(longest));
    hits.push({
      id: doc.id,
      title: doc.title,
      edition: doc.edition,
      url: doc.url,
      snippet: doc.text.slice(Math.max(0, pos - 12), pos + 28),
      score,
      matchedChar,
      authority: 'untrusted_source_text; must be verified on original 3D mesh',
    });
  }

  hits.sort((a, b) => b.score - a.score);
  return hits.slice(0, topK);
}

interface RetrievedCandidate {
  char: string;
  role: 'primary_corpus' | 'variant_or_radical' | 'distractor_control';
  rationale: string;
  sourceTitle: string;
}

interface PassageAttributionHypothesisDTO {
  id: string;
  sourceTitle: string;
  edition: string;
  reattributionKind:
    | 'different_source_text'
    | 'alternate_edition_recension'
    | 'anchor_misread_correction';
  revisedPassage: string;
  targetChar: string;
  changedAnchorNotes: string[];
  rationale: string;
}

/**
 * Deterministic whole-passage source re-attribution over APPROVED_CORPUS:
 * Slides the observed fragment across EVERY corpus passage, relaxes soft/weathered anchors,
 * excludes alignments that repeat the physically falsified character at failedSlotIdx,
 * and returns competing whole-passage attributions for full-fragment 3D back-testing.
 */
function reattributePassageInLocalCorpus(params: {
  observedFragment: string;
  failedSlotIdx: number;
  rejectedChar: string;
  rejectedSourceTitle: string;
  softAnchorIndices: number[];
}): PassageAttributionHypothesisDTO[] {
  const obsChars = [...compactText(params.observedFragment)];
  const len = obsChars.length;
  if (len === 0) return [];
  const softSet = new Set(params.softAnchorIndices);

  const scored: Array<{
    score: number;
    hypothesis: PassageAttributionHypothesisDTO;
  }> = [];

  for (const doc of APPROVED_CORPUS) {
    const docChars = [...doc.text];
    if (docChars.length < len) continue;

    let bestOffset = -1;
    let bestWindowScore = -1e9;
    let bestChanges: string[] = [];

    for (let off = 0; off <= docChars.length - len; off++) {
      const targetCh = docChars[off + params.failedSlotIdx];
      // Strictly reject any passage alignment that repeats the physically falsified char at the failed slot
      if (targetCh === params.rejectedChar) continue;

      let matchScore = 0;
      const changes: string[] = [];
      for (let i = 0; i < len; i++) {
        if (i === params.failedSlotIdx) continue;
        const obs = obsChars[i];
        if (!obs || obs === '□') continue;
        if (docChars[off + i] === obs) {
          matchScore += softSet.has(i) ? 1.5 : 3.0;
        } else {
          // Soft/weathered anchor mismatch is tolerated & flagged as anchor correction; hard anchor penalized more
          matchScore -= softSet.has(i) ? 0.6 : 2.2;
          changes.push(`第${i + 1}位「${obs}」→「${docChars[off + i]}」`);
        }
      }

      if (matchScore > bestWindowScore) {
        bestWindowScore = matchScore;
        bestOffset = off;
        bestChanges = changes;
      }
    }

    if (bestOffset < 0 || bestWindowScore <= 0) continue;

    const slice = docChars.slice(bestOffset, bestOffset + len).join('');
    const targetChar = docChars[bestOffset + params.failedSlotIdx];
    const isSameFamily =
      params.rejectedSourceTitle &&
      (doc.title.includes('千字文') && params.rejectedSourceTitle.includes('千字文'));

    const reattributionKind: PassageAttributionHypothesisDTO['reattributionKind'] =
      bestChanges.length > 0
        ? 'anchor_misread_correction'
        : isSameFamily
          ? 'alternate_edition_recension'
          : 'different_source_text';

    const rationale =
      reattributionKind === 'anchor_misread_correction'
        ? `放宽风化弱锚点后重新比对整段残片，修正 ${bestChanges.length} 处疑似误读邻字并归因至《${doc.title}》，目标位改定为「${targetChar}」，待全段逐字回碑 3D 验证。`
        : reattributionKind === 'alternate_edition_recension'
          ? `推翻原通行本归因，整段切换至《${doc.title}》（${doc.edition}）版本系统，目标位由被证伪的「${params.rejectedChar}」转为「${targetChar}」，送回全段 3D 石面核验。`
          : `推翻原碑出处假设，整段残片重新归因至另一碑刻文献《${doc.title}》（${doc.edition}），目标位为「${targetChar}」，将对全段所有可观测字位联合执行 3D 物理回测。`;

    scored.push({
      score: bestWindowScore,
      hypothesis: {
        id: `reattrib_${doc.id}_${bestOffset}`,
        sourceTitle: doc.title,
        edition: doc.edition,
        reattributionKind,
        revisedPassage: slice,
        targetChar,
        changedAnchorNotes: bestChanges,
        rationale,
      },
    });
  }

  scored.sort((a, b) => b.score - a.score);
  return scored.slice(0, 4).map((s) => s.hypothesis);
}

function parseJsonBlock(raw: string): {
  candidates: RetrievedCandidate[];
  summary: string;
  queryUsed: string;
} | null {
  const fenced = raw.match(/```(?:json)?\s*([\s\S]*?)```/i);
  const candidateStr = fenced ? fenced[1].trim() : raw.trim();
  const start = candidateStr.indexOf('{');
  const end = candidateStr.lastIndexOf('}');
  if (start < 0 || end <= start) return null;
  try {
    const parsed = JSON.parse(candidateStr.slice(start, end + 1));
    if (!Array.isArray(parsed.candidates)) return null;
    const valid = parsed.candidates
      .filter((c: unknown): c is RetrievedCandidate => {
        if (!c || typeof c !== 'object') return false;
        const item = c as Record<string, unknown>;
        return typeof item.char === 'string' && [...item.char].length === 1;
      })
      .slice(0, 6);
    return {
      candidates: valid,
      summary: typeof parsed.summary === 'string' ? parsed.summary : '',
      queryUsed: typeof parsed.queryUsed === 'string' ? parsed.queryUsed : '',
    };
  } catch {
    return null;
  }
}

function parseReattributionJson(raw: string): {
  diagnosis: string;
  hypotheses: PassageAttributionHypothesisDTO[];
} | null {
  const fenced = raw.match(/```(?:json)?\s*([\s\S]*?)```/i);
  const candidateStr = fenced ? fenced[1].trim() : raw.trim();
  const start = candidateStr.indexOf('{');
  const end = candidateStr.lastIndexOf('}');
  if (start < 0 || end <= start) return null;
  try {
    const parsed = JSON.parse(candidateStr.slice(start, end + 1));
    if (!Array.isArray(parsed.hypotheses)) return null;
    const validKinds = new Set([
      'different_source_text',
      'alternate_edition_recension',
      'anchor_misread_correction',
    ]);
    const hypotheses: PassageAttributionHypothesisDTO[] = parsed.hypotheses
      .filter((h: unknown): h is Record<string, unknown> => Boolean(h && typeof h === 'object'))
      .map((h: Record<string, unknown>, idx: number) => ({
        id: `gemini_reattrib_${idx + 1}`,
        sourceTitle: String(h.sourceTitle ?? '联网考证备选出处').trim(),
        edition: String(h.edition ?? 'Google Search 实时溯源').trim(),
        reattributionKind: (validKinds.has(String(h.reattributionKind))
          ? String(h.reattributionKind)
          : 'different_source_text') as PassageAttributionHypothesisDTO['reattributionKind'],
        revisedPassage: String(h.revisedPassage ?? '').replace(/\s+/g, ''),
        targetChar: [...String(h.targetChar ?? '').trim()][0] ?? '',
        changedAnchorNotes: Array.isArray(h.changedAnchorNotes)
          ? h.changedAnchorNotes.map((x) => String(x)).slice(0, 5)
          : [],
        rationale: String(h.rationale ?? '').trim(),
      }))
      .filter((h: PassageAttributionHypothesisDTO) => h.targetChar.length === 1 && h.revisedPassage.length >= 4)
      .slice(0, 4);
    return {
      diagnosis: typeof parsed.diagnosis === 'string' ? parsed.diagnosis : '',
      hypotheses,
    };
  } catch {
    return null;
  }
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '1mb' }));

  app.post('/api/epigraphy/corpus', (req, res) => {
    const contextTemplate = String(req.body?.contextTemplate ?? '').trim();
    if (!contextTemplate || contextTemplate.length > 80) {
      res.status(400).json({ error: '请输入有效的碑文上下文模板（1–80字）。' });
      return;
    }
    const documents = searchLocalCorpus(contextTemplate, 4);
    const seen = new Set<string>();
    const candidates: RetrievedCandidate[] = [];
    for (const d of documents) {
      if (d.matchedChar && !seen.has(d.matchedChar)) {
        seen.add(d.matchedChar);
        candidates.push({
          char: d.matchedChar,
          role: 'primary_corpus',
          rationale: `命中本地受控典籍《${d.title}》（${d.edition}），上下文精确对齐。`,
          sourceTitle: d.title,
        });
      }
    }
    res.json({
      provider: 'local_approved_corpus',
      contextTemplate,
      documents,
      candidates,
      groundingLinks: [],
    });
  });

  app.post('/api/epigraphy/retrieve', async (req, res) => {
    const contextTemplate = String(req.body?.contextTemplate ?? '').trim();
    const visibleRadicalHint = String(req.body?.visibleRadicalHint ?? '').trim();
    const abradedSideHint = String(req.body?.abradedSideHint ?? '').trim();

    if (!contextTemplate || contextTemplate.length > 100) {
      res.status(400).json({ error: '请提供合法的已实测碑文上下文模板。' });
      return;
    }

    const apiKey = process.env.GEMINI_API_KEY;
    if (!apiKey) {
      res.status(503).json({
        error: '服务端未配置 GEMINI_API_KEY，无法发起实时联网检索；请先在 Settings > Secrets 中配置，或切换使用“本地典籍库检索”。',
        code: 'MISSING_API_KEY',
      });
      return;
    }

    try {
      const ai = new GoogleGenAI({
        apiKey,
        httpOptions: {
          headers: {
            'User-Agent': 'aistudio-build',
          },
        },
      });

      const prompt = [
        '你是一位严谨的金石碑刻考证助手，正在协助 3D 碑刻取证 Agent 完成“读字 → 联网查文献 → 回原碑3D网格物理验证”的闭环。',
        `当前在 3D 碑面上已实测读出的上下文模板（□代表半残缺待验证字位）：${contextTemplate}`,
        visibleRadicalHint ? `3D 表面留存区观测到的残笔特征：${visibleRadicalHint}` : '',
        abradedSideHint ? `物理磨蚀不可观测区位置：${abradedSideHint}` : '',
        '',
        '请使用 Google Search 检索典籍与碑刻文献，找出最可能填入 □ 处的正字（优先繁体/碑刻正字），并同时给出 2-3 个具有同偏旁或语境干扰性的对照候选字（用于送回 3D 网格检验防幻觉反证能力）。',
        '严格以 JSON 代码块输出，格式如下（不要输出额外散文）：',
        '```json',
        '{',
        '  "queryUsed": "检索关键词",',
        '  "summary": "简明考证说明（60字以内）",',
        '  "candidates": [',
        '    {"char": "单字", "role": "primary_corpus", "rationale": "典籍依据与残笔吻合点", "sourceTitle": "文献/碑帖名"},',
        '    {"char": "单字", "role": "variant_or_radical", "rationale": "同偏旁近似候选", "sourceTitle": "形近字对照"},',
        '    {"char": "单字", "role": "distractor_control", "rationale": "偏旁冲突对照字（用于测试3D证伪）", "sourceTitle": "反证测试"}',
        '  ]',
        '}',
        '```',
      ]
        .filter(Boolean)
        .join('\n');

      const response = await ai.models.generateContent({
        model: 'gemini-4-hydrogen',
        contents: prompt,
        config: {
          tools: [{ googleSearch: {} }],
        },
      });

      const rawText = response.text ?? '';
      const parsed = parseJsonBlock(rawText);
      const chunks = response.candidates?.[0]?.groundingMetadata?.groundingChunks ?? [];
      const groundingLinks = chunks
        .map((c: { web?: { uri?: string; title?: string } }) =>
          c?.web?.uri ? { title: c.web.title || c.web.uri, uri: c.web.uri } : null
        )
        .filter((x): x is { title: string; uri: string } => x !== null)
        .slice(0, 6);

      if (!parsed || parsed.candidates.length === 0) {
        res.status(502).json({
          error: 'Gemini 返回结果未能解析出结构化候选单字，请重试。',
          rawText: rawText.slice(0, 400),
          groundingLinks,
        });
        return;
      }

      res.json({
        provider: 'gemini_google_search',
        model: 'gemini-4-hydrogen',
        contextTemplate,
        queryUsed: parsed.queryUsed,
        summary: parsed.summary,
        candidates: parsed.candidates,
        groundingLinks,
      });
    } catch (err: unknown) {
      const message = err instanceof Error ? err.message : String(err);
      res.status(502).json({
        error: `Gemini 联网检索请求失败：${message}`,
      });
    }
  });

  /**
   * Passage-Level Source Attribution Re-Evaluation Route (Loop Branch C v4):
   * Triggered whenever 3D stone back-testing falsifies a slot. Instead of patching 1 char,
   * rethinks the ENTIRE fragment's textual provenance across 3 axes:
   * (1) different_source_text, (2) alternate_edition_recension, (3) anchor_misread_correction.
   */
  app.post('/api/epigraphy/reattribute', async (req, res) => {
    const mode = req.body?.mode === 'gemini' ? 'gemini' : 'corpus';
    const observedFragment = String(req.body?.observedFragment ?? '').trim();
    const failedSlotIdx = Number(req.body?.failedSlotIdx ?? 0);
    const failedSlotId = String(req.body?.failedSlotId ?? 'g_00016');
    const rejectedChar = String(req.body?.rejectedChar ?? '').trim();
    const rejectedSourceTitle = String(req.body?.rejectedSourceTitle ?? '初轮推测出处').trim();
    const conflictPct = Number(req.body?.conflictPct ?? 0);
    const survivingRadicalHint = String(req.body?.survivingRadicalHint ?? '').trim();
    const softAnchorIndices: number[] = Array.isArray(req.body?.softAnchorIndices)
      ? req.body.softAnchorIndices.map((n: unknown) => Number(n)).filter(Number.isFinite)
      : [];

    if (!observedFragment || observedFragment.length > 120) {
      res.status(400).json({ error: '请提供有效的整段残片上下文模板（1–120字）。' });
      return;
    }

    if (mode === 'corpus') {
      const hypotheses = reattributePassageInLocalCorpus({
        observedFragment,
        failedSlotIdx,
        rejectedChar,
        rejectedSourceTitle,
        softAnchorIndices,
      });
      res.json({
        provider: 'local_passage_reattribution',
        failedSlotId,
        rejectedChar,
        rejectedSourceTitle,
        diagnosis:
          hypotheses.length > 0
            ? `原归因《${rejectedSourceTitle}》在 ${failedSlotId}（「${rejectedChar}」）与完好石面冲突 ${conflictPct.toFixed(1)}%。已作废原整段假设并跨文献/跨版本重查出 ${hypotheses.length} 组整段来源假说，待全片逐字 3D 回测。`
            : `本地多版本语料库中未检索到可避开「${rejectedChar}」冲突的其他整段出处，建议升级调用 Gemini 联网整段来源考证。`,
        hypotheses,
        groundingLinks: [],
      });
      return;
    }

    const apiKey = process.env.GEMINI_API_KEY;
    if (!apiKey) {
      res.status(503).json({
        error: '服务端未配置 GEMINI_API_KEY，无法发起联网整段归因考证；请配置密钥或改用“本地多版本整段重查”。',
        code: 'MISSING_API_KEY',
      });
      return;
    }

    try {
      const ai = new GoogleGenAI({
        apiKey,
        httpOptions: {
          headers: {
            'User-Agent': 'aistudio-build',
          },
        },
      });

      const fragLen = [...compactText(observedFragment)].length;
      const prompt = [
        '你是一位资深金石文献学家，正在执行 3D 碑刻 Agent 的「整段来源归因重查（Passage-Level Source Re-Attribution）」闭环步骤。',
        '',
        '【3D 物理回测证伪警报】',
        `- 整段碑面残片观测序列（共 ${fragLen} 字，□ 代表磨平/缺失位）：${observedFragment}`,
        `- 原假设文献出处：${rejectedSourceTitle}`,
        `- 冲突槽位：第 ${failedSlotIdx + 1} 字（${failedSlotId}），原推测字「${rejectedChar}」在原碑完好光滑石面上发生严重物理冲突（冲突率 ${conflictPct.toFixed(1)}%）！`,
        survivingRadicalHint ? `- 3D 石面留存残笔实测特征：${survivingRadicalHint}` : '',
        softAnchorIndices.length > 0
          ? `- 其中第 ${softAnchorIndices.map((i) => i + 1).join('、')} 位属于风化浅刻/半残弱锚点，不排除原观测本身存在误读！`
          : '',
        '',
        '【核心原则：严禁只孤立改一个字！】',
        '当 3D 原石面证伪了目标字时，请重新思考并查证**整段文字的来源归因**，必须系统评估三类可能：',
        '1. different_source_text：整段残片张冠李戴，实际出自另一篇碑刻、墓志、造像记或典源并出句；',
        '2. alternate_edition_recension：同属一系文本但属于不同写本/刻石异文系统（如敦煌唐写本、北魏石刻系统等）；',
        '3. anchor_misread_correction：周边某些风化弱锚点字原先误读，修正锚点后整段实际对应另一文献或句段。',
        '',
        `请使用 Google Search 查证金石碑刻与古籍文献，输出 2-3 个**整段来源归因假说**。每个假说的 revisedPassage 必须是精确对齐这 ${fragLen} 个字位的完整字符串（不能填被证伪的「${rejectedChar}」在第 ${failedSlotIdx + 1} 位），以便系统将全部 ${fragLen} 个字同时投影回原 3D 碑面逐字回测！`,
        '严格输出以下 JSON 代码块（不要额外散文）：',
        '```json',
        '{',
        '  "diagnosis": "对为何原整段出处归因出错的简明判断（80字内）",',
        '  "hypotheses": [',
        '    {',
        '      "sourceTitle": "重归因文献或碑刻全称",',
        '      "edition": "版本/写本/刻石年代",',
        '      "reattributionKind": "different_source_text | alternate_edition_recension | anchor_misread_correction",',
        `      "revisedPassage": "精确${fragLen}字对齐整段文本",`,
        '      "targetChar": "新出处下冲突槽位对应的单字",',
        '      "changedAnchorNotes": ["若修正了邻近锚点请列明，例如：第12位『昃』→『仄』"],',
        '      "rationale": "整段出处考证理由（解释为何同时吻合上下文与3D残笔约束）"',
        '    }',
        '  ]',
        '}',
        '```',
      ]
        .filter(Boolean)
        .join('\n');

      const response = await ai.models.generateContent({
        model: 'gemini-4-hydrogen',
        contents: prompt,
        config: {
          tools: [{ googleSearch: {} }],
        },
      });

      const rawText = response.text ?? '';
      const parsed = parseReattributionJson(rawText);
      const chunks = response.candidates?.[0]?.groundingMetadata?.groundingChunks ?? [];
      const groundingLinks = chunks
        .map((c: { web?: { uri?: string; title?: string } }) =>
          c?.web?.uri ? { title: c.web.title || c.web.uri, uri: c.web.uri } : null
        )
        .filter((x): x is { title: string; uri: string } => x !== null)
        .slice(0, 6);

      if (!parsed || parsed.hypotheses.length === 0) {
        res.status(502).json({
          error: 'Gemini 整段归因重查未返回可解析的结构化假说，请重试。',
          rawText: rawText.slice(0, 400),
          groundingLinks,
        });
        return;
      }

      res.json({
        provider: 'gemini_passage_reattribution',
        model: 'gemini-4-hydrogen',
        failedSlotId,
        rejectedChar,
        rejectedSourceTitle,
        diagnosis: parsed.diagnosis,
        hypotheses: parsed.hypotheses,
        groundingLinks,
      });
    } catch (err: unknown) {
      const message = err instanceof Error ? err.message : String(err);
      res.status(502).json({
        error: `Gemini 整段归因重查请求失败：${message}`,
      });
    }
  });

  if (!isProd) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true, hmr: false },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('/{*splat}', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Stele3D server listening on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start Stele3D server:', err);
  process.exit(1);
});
