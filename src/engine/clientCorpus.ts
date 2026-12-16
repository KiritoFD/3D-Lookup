import { CALIBRATED_SPECIMENS_36 } from './calibratedDataset36';
import type { PassageAttributionHypothesis, ReattributionHypothesisKind } from './types';

export interface ClientCorpusDoc {
  id: string;
  title: string;
  edition: string;
  url: string;
  text: string;
}

export interface ClientCorpusHit {
  id: string;
  title: string;
  edition: string;
  url: string;
  snippet: string;
  score: number;
  matchedChar: string | null;
  authority: string;
}

export interface ClientRetrievedCandidate {
  char: string;
  role: 'primary_corpus' | 'variant_or_radical' | 'distractor_control';
  rationale: string;
  sourceTitle: string;
}

export const EXTRA_CLASSICAL_DOCS: ClientCorpusDoc[] = [
  {
    id: 'lanting_full_text',
    title: '兰亭集序（神龙本全文·王羲之）',
    edition: '东晋王羲之 · 唐冯承素神龙本摹 · 维基文库校勘全文',
    url: 'https://zh.wikisource.org/wiki/蘭亭集序',
    text: '永和九年歲在癸丑暮春之初會于會稽山陰之蘭亭修禊事也群賢畢至少長咸集此地有崇山峻嶺茂林修竹又有清流激湍映帶左右引以為流觴曲水列坐其次雖無絲竹管弦之盛一觴一詠亦足以暢敘幽情是日也天朗氣清惠風和暢仰觀宇宙之大俯察品類之盛所以遊目騁懷足以極視聽之娛信可樂也夫人之相與俯仰一世或取諸懷抱悟言一室之內或因寄所託放浪形骸之外雖趣舍萬殊靜躁不同當其欣於所遇暫得於己快然自足不知老之將至及其所之既倦情隨事遷感慨係之矣向之所欣俯仰之間已為陳跡猶不能不以之興懷況修短隨化終期於盡古人云死生亦大矣豈不痛哉每覽昔人興感之由若合一契未嘗不臨文嗟悼不能喻之於懷固知一死生為虛誕齊彭殤為妄作後之視今亦猶今之視昔悲夫故列敘時人錄其所述雖世殊事異所以興懷其致一也後之覽者亦將有感於斯文',
  },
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
    id: 'qzw_parallel_yijing_005',
    title: '《周易·丰卦》典源并出句（易混归因对照）',
    edition: '唐开成石经周易刻石本',
    url: 'corpus://stele3d/qzw_parallel_yijing_005',
    text: '日中則昃月盈則食天地盈虛與時消息而況於人乎況於鬼神乎',
  },
];

let cachedDocs: ClientCorpusDoc[] | null = null;

function getClientCorpusDocs(): ClientCorpusDoc[] {
  if (cachedDocs) return cachedDocs;
  const seenText = new Set<string>();
  const docs: ClientCorpusDoc[] = [];

  for (const doc of EXTRA_CLASSICAL_DOCS) {
    seenText.add(doc.text);
    docs.push(doc);
  }

  for (const sp of CALIBRATED_SPECIMENS_36) {
    const text = sp.inscription16.join('');
    if (seenText.has(text)) continue;
    seenText.add(text);
    docs.push({
      id: `stele_${sp.id.toLowerCase()}`,
      title: sp.sourceText,
      edition: `${sp.provenance.carvingYear} · ${sp.provenance.museumOrSite}`,
      url: `corpus://stele3d/${sp.id.toLowerCase()}`,
      text,
    });
  }

  cachedDocs = docs;
  return docs;
}

function compactText(input: string): string {
  return input.replace(/[^\p{L}\p{N}□]/gu, '');
}

function compactQueryText(input: string): string {
  return input.replace(/[^\p{L}\p{N}]/gu, '');
}

function makeNgrams(text: string): Set<string> {
  const clean = compactQueryText(text);
  const set = new Set<string>();
  for (const n of [2, 3, 4]) {
    for (let i = 0; i <= clean.length - n; i++) set.add(clean.slice(i, i + n));
  }
  return set;
}

/**
 * 100% browser-local deterministic epigraphy corpus search.
 * Enables standalone single-file HTML / static hosting with zero backend dependencies.
 */
export function searchClientCorpusLocal(contextTemplate: string, topK = 4): {
  provider: string;
  contextTemplate: string;
  documents: ClientCorpusHit[];
  candidates: ClientRetrievedCandidate[];
} {
  const compact = compactText(contextTemplate);
  const gapIdx = compact.indexOf('□');
  const leftAnchor =
    gapIdx >= 0 ? compact.slice(Math.max(0, gapIdx - 4), gapIdx) : compact.slice(0, 4);
  const rightAnchor = gapIdx >= 0 ? compact.slice(gapIdx + 1, gapIdx + 5) : '';
  const queryGrams = makeNgrams(compact);
  const chars = Array.from(new Set(Array.from(compact)));

  const exact: { hit: ClientCorpusHit; score: number }[] = [];
  const substring: { hit: ClientCorpusHit; score: number }[] = [];
  const coverage: { hit: ClientCorpusHit; score: number }[] = [];

  for (const doc of getClientCorpusDocs()) {
    const docGrams = makeNgrams(doc.text);
    const shared = [...queryGrams].filter((g) => docGrams.has(g));
    let score = 0;
    let longest = '';
    for (const g of shared) {
      score += g.length * g.length;
      if (g.length > longest.length) longest = g;
    }
    const matchedChar =
      leftAnchor.length >= 2 && doc.text.includes(leftAnchor)
        ? doc.text[doc.text.indexOf(leftAnchor) + leftAnchor.length]
        : rightAnchor.length >= 2 && doc.text.includes(rightAnchor) && doc.text.indexOf(rightAnchor) > 0
          ? doc.text[doc.text.indexOf(rightAnchor) - 1]
          : null;
    const makeHit = (pos: number, hitScore: number): ClientCorpusHit => ({
      id: doc.id,
      title: doc.title,
      edition: doc.edition,
      url: doc.url,
      snippet: doc.text.slice(Math.max(0, pos - 24), pos + 80),
      score: hitScore,
      matchedChar,
      authority: 'offline_browser_corpus; must be verified on original 3D mesh',
    });

    if (shared.length > 0) {
      exact.push({ hit: makeHit(Math.max(0, doc.text.indexOf(longest)), score), score });
      continue;
    }
    const cleanDoc = compactQueryText(doc.text);
    if (compact && cleanDoc.includes(compact)) {
      substring.push({ hit: makeHit(Math.max(0, cleanDoc.indexOf(compact)), compact.length ** 2), score: compact.length ** 2 });
      continue;
    }
    const matched = chars.filter((ch) => doc.text.includes(ch));
    if (matched.length > 0) {
      const coverScore = matched.reduce((sum, ch) => sum + doc.text.split(ch).length - 1, 0);
      coverage.push({ hit: makeHit(doc.text.indexOf(matched[0]), coverScore), score: coverScore });
    }
  }

  const rank = (rows: { hit: ClientCorpusHit; score: number }[]) =>
    rows.sort((a, b) => b.score - a.score || a.hit.id.localeCompare(b.hit.id)).map((r) => r.hit);
  const topHits = [...rank(exact), ...rank(substring), ...rank(coverage)].slice(0, topK);

  const seen = new Set<string>();
  const candidates: ClientRetrievedCandidate[] = [];
  for (const d of topHits) {
    if (d.matchedChar && !seen.has(d.matchedChar)) {
      seen.add(d.matchedChar);
      candidates.push({
        char: d.matchedChar,
        role: 'primary_corpus',
        rationale: `命中内置 36 碑典籍库《${d.title}》（${d.edition}），上下文精确对齐。`,
        sourceTitle: d.title,
      });
    }
  }

  return {
    provider: 'offline_browser_corpus_v4',
    contextTemplate,
    documents: topHits,
    candidates,
  };
}

/**
 * 100% browser-local whole-passage source re-attribution fallback for standalone HTML / static deployments.
 */
export function reattributePassageClientLocal(params: {
  observedFragment: string;
  failedSlotIdx: number;
  failedSlotId: string;
  rejectedChar: string;
  rejectedSourceTitle: string;
  conflictPct: number;
  softAnchorIndices: number[];
}): {
  provider: string;
  diagnosis: string;
  hypotheses: PassageAttributionHypothesis[];
} {
  const obsChars = [...compactText(params.observedFragment)];
  const len = obsChars.length;
  if (len === 0) {
    return {
      provider: 'offline_passage_reattribution',
      diagnosis: '空残片模板，无法重查。',
      hypotheses: [],
    };
  }
  const softSet = new Set(params.softAnchorIndices);

  const scored: Array<{ score: number; hypothesis: PassageAttributionHypothesis }> = [];

  for (const doc of getClientCorpusDocs()) {
    const docChars = [...doc.text];
    if (docChars.length < len) continue;

    let bestOffset = -1;
    let bestWindowScore = -1e9;
    let bestChanges: string[] = [];

    for (let off = 0; off <= docChars.length - len; off++) {
      const targetCh = docChars[off + params.failedSlotIdx];
      if (!targetCh || targetCh === params.rejectedChar) continue;

      let matchScore = 0;
      const changes: string[] = [];
      for (let i = 0; i < len; i++) {
        if (i === params.failedSlotIdx) continue;
        const obs = obsChars[i];
        if (!obs || obs === '□') continue;
        if (docChars[off + i] === obs) {
          matchScore += softSet.has(i) ? 1.5 : 3.0;
        } else {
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
      Boolean(params.rejectedSourceTitle) &&
      doc.title.includes('千字文') &&
      params.rejectedSourceTitle.includes('千字文');

    const reattributionKind: ReattributionHypothesisKind =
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
          : `推翻原碑出处假设，整段残片重新归因至《${doc.title}》（${doc.edition}），目标位为「${targetChar}」，将对全段所有可观测字位联合执行 3D 物理回测。`;

    scored.push({
      score: bestWindowScore,
      hypothesis: {
        id: `offline_reattrib_${doc.id}_${bestOffset}`,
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
  const hypotheses = scored.slice(0, 4).map((s) => s.hypothesis);

  return {
    provider: 'offline_browser_passage_reattribution',
    diagnosis:
      hypotheses.length > 0
        ? `原归因《${params.rejectedSourceTitle}》在 ${params.failedSlotId}（「${params.rejectedChar}」）与完好石面冲突 ${params.conflictPct.toFixed(1)}%。已在浏览器内置 36 碑多版本库中跨碑重查出 ${hypotheses.length} 组整段出处假说，正执行全片 3D 回测。`
        : `内置 36 碑多版本库中未检索到可避开「${params.rejectedChar}」冲突的其他整段出处。`,
    hypotheses,
  };
}
