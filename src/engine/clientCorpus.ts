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

const EXTRA_CLASSICAL_DOCS: ClientCorpusDoc[] = [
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
  const queryGrams = ngrams(compact);

  const hits: ClientCorpusHit[] = [];

  for (const doc of getClientCorpusDocs()) {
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
        matchedChar = doc.text[idx + leftAnchor.length];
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
      authority: 'offline_browser_corpus; must be verified on original 3D mesh',
    });
  }

  hits.sort((a, b) => b.score - a.score);
  const topHits = hits.slice(0, topK);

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
