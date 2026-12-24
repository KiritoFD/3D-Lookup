import express from 'express';
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { GoogleGenAI } from '@google/genai';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

function parseCliArg(flag: string): string | undefined {
  const idx = process.argv.indexOf(flag);
  if (idx !== -1 && idx + 1 < process.argv.length) {
    return process.argv[idx + 1];
  }
  const prefix = `${flag}=`;
  const match = process.argv.find((arg) => arg.startsWith(prefix));
  return match ? match.slice(prefix.length) : undefined;
}

const PORT = Number(parseCliArg('--port') ?? process.env.PORT ?? 3000) || 3000;
const HOST = parseCliArg('--host') ?? process.env.HOST ?? '0.0.0.0';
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
    text: '永和九年歲在癸丑暮春之初會于會稽山陰之蘭亭修禊事也群賢畢至少長咸集此地有崇山峻嶺茂林脩竹又有清流激湍映帶左右引以為流觴曲水',
  },
  {
    id: 'lanting_full_text',
    title: '兰亭集序（神龙本全文·王羲之）',
    edition: '东晋王羲之 · 唐冯承素神龙本摹 · 维基文库校勘全文',
    url: 'https://zh.wikisource.org/wiki/蘭亭集序',
    text: '永和九年歲在癸丑暮春之初會于會稽山陰之蘭亭修禊事也群賢畢至少長咸集此地有崇山峻嶺茂林修竹又有清流激湍映帶左右引以為流觴曲水列坐其次雖無絲竹管弦之盛一觴一詠亦足以暢敘幽情是日也天朗氣清惠風和暢仰觀宇宙之大俯察品類之盛所以遊目騁懷足以極視聽之娛信可樂也夫人之相與俯仰一世或取諸懷抱悟言一室之內或因寄所託放浪形骸之外雖趣舍萬殊靜躁不同當其欣於所遇暫得於己快然自足不知老之將至及其所之既倦情隨事遷感慨係之矣向之所欣俯仰之間已為陳跡猶不能不以之興懷況修短隨化終期於盡古人云死生亦大矣豈不痛哉每覽昔人興感之由若合一契未嘗不臨文嗟悼不能喻之於懷固知一死生為虛誕齊彭殤為妄作後之視今亦猶今之視昔悲夫故列敘時人錄其所述雖世殊事異所以興懷其致一也後之覽者亦將有感於斯文',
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
  {
    id: 'mia_yuanmi_scan_011',
    title: '北魏元谧墓志铭（MIA 46.23.2a 实扫锁定切片）',
    edition: '北魏正光五年（524）· 明尼阿波利斯艺术博物馆 Acc. 46.23.2a（Jie Shi 录文锁定）',
    url: 'corpus://stele3d/mia_yuanmi_scan_011',
    text: '一人勞翔鵷脩高寢永何終第魏故使持節征南將軍侍中司州牧趙郡貞景王',
  },
  {
    id: 'qinyishan_012',
    title: '秦·峄山刻石（李斯小篆）',
    edition: '秦始皇二十八年立 · 北宋淳化四年西安碑林郑文宝摹刻',
    url: 'corpus://stele3d/qinyishan_012',
    text: '皇帝立國維初在昔嗣世稱王討伐亂逆威動四極武義直方',
  },
  {
    id: 'qintaishan_013',
    title: '秦·泰山刻石（李斯小篆）',
    edition: '秦始皇二十八年（前219）· 山东泰安岱庙残石对照',
    url: 'corpus://stele3d/qintaishan_013',
    text: '皇帝臨位作制明法臣下脩飭廿有六年皇帝盡并兼天下',
  },
  {
    id: 'xiyuehuashan_014',
    title: '东汉·西岳华山庙碑（四明本）',
    edition: '东汉延熹八年（165）· 故宫博物院藏宋拓四明本',
    url: 'corpus://stele3d/xiyuehuashan_014',
    text: '周禮職方氏河南山鎮曰華山謂之西嶽春秋傳曰山嶽則配天',
  },
  {
    id: 'shichen_015',
    title: '东汉·鲁相史晨祀孔子奏铭（史晨碑）',
    edition: '东汉建宁二年（169）· 山东曲阜孔庙原碑',
    url: 'corpus://stele3d/shichen_015',
    text: '建寧二年三月癸卯朔七日己酉魯相晨長史謙頓首死罪上尚書',
  },
  {
    id: 'liqi_016',
    title: '东汉·鲁相韩敕造孔庙礼器碑',
    edition: '东汉永寿二年（156）· 山东曲阜孔庙原碑',
    url: 'corpus://stele3d/liqi_016',
    text: '惟永壽二年青龍在涒灘霜月之靈和清皇極之日',
  },
  {
    id: 'caoquan_017',
    title: '东汉·郃阳令曹全碑',
    edition: '东汉中平二年（185）· 西安碑林博物馆原碑',
    url: 'corpus://stele3d/caoquan_017',
    text: '君諱全字景完敦煌效穀人也其先郃陽侯之苗裔',
  },
  {
    id: 'shimensong_018',
    title: '东汉·石门颂摩崖',
    edition: '东汉建和二年（148）· 陕西汉中博物馆原刻',
    url: 'corpus://stele3d/shimensong_018',
    text: '惟坤靈定位川澤攸同宇宙洪荒通利百谷',
  },
  {
    id: 'yiying_019',
    title: '东汉·鲁相乙瑛置孔庙百石卒史碑',
    edition: '东汉永兴元年（153）· 山东曲阜孔庙原碑',
    url: 'corpus://stele3d/yiying_019',
    text: '司徒臣雄司空臣戒稽首言魯前相瑛禮置百石卒史',
  },
  {
    id: 'hengfang_020',
    title: '东汉·卫尉卿衡方碑',
    edition: '东汉建宁元年（168）· 山东泰安岱庙原碑',
    url: 'corpus://stele3d/hengfang_020',
    text: '府君諱方字興祖肇先蓋堯之苗冑也漢室中興',
  },
  {
    id: 'cuanbaozi_021',
    title: '东晋·爨宝子碑（小爨）',
    edition: '东晋太亨四年（405）· 云南曲靖一中爨碑亭',
    url: 'corpus://stele3d/cuanbaozi_021',
    text: '晉故振威將軍建寧太守爨府君之墓寶子字寶子建寧同樂人也',
  },
  {
    id: 'cuanlongyan_022',
    title: '南朝宋·爨龙颜碑（大爨）',
    edition: '南朝宋大明二年（458）· 云南陆良薛官堡',
    url: 'corpus://stele3d/cuanlongyan_022',
    text: '宋故龍驤將軍護鎮蠻校尉寧州刺史碑邛都縣侯爨使君之碑',
  },
  {
    id: 'yiheming_023',
    title: '南朝梁·焦山瘗鹤铭',
    edition: '南朝梁天监十三年（514）· 镇江焦山碑林',
    url: 'corpus://stele3d/yiheming_023',
    text: '瘞鶴銘并序華陽真逸撰上皇山樵書也',
  },
  {
    id: 'zhengwengong_024',
    title: '北魏·郑文公下碑摩崖',
    edition: '北魏永平四年（511）· 山东莱州云峰山',
    url: 'corpus://stele3d/zhengwengong_024',
    text: '魏故中書令秘書監鄭文公之碑雲峰山石刻',
  },
  {
    id: 'jingshijun_025',
    title: '东魏·禅静寺敬使君碑',
    edition: '东魏兴和二年（540）· 河南长葛博物馆',
    url: 'corpus://stele3d/jingshijun_025',
    text: '大魏興和二年歲在庚申十月戊戌十朔禅靜寺剎前銘',
  },
  {
    id: 'kongzimiaotang_026',
    title: '初唐·虞世南孔子庙堂碑',
    edition: '唐武德九年（626）· 三井唐拓孤本 / 西安碑林陕西本',
    url: 'corpus://stele3d/kongzimiaotang_026',
    text: '微臣屬書東觀預聞前史若夫聖德貞明大哉乾元',
  },
  {
    id: 'jiwangshengjiao_027',
    title: '唐·怀仁集王羲之圣教序',
    edition: '唐咸亨三年（672）· 西安碑林博物馆原碑',
    url: 'corpus://stele3d/jiwangshengjiao_027',
    text: '蓋聞二儀有像顯覆載以含生四時無形潛寒暑以化物',
  },
  {
    id: 'yantashengjiao_028',
    title: '初唐·褚遂良雁塔圣教序',
    edition: '唐永徽四年（653）· 西安大雁塔原碑',
    url: 'corpus://stele3d/yantashengjiao_028',
    text: '蓋聞二儀有像顯覆載以含生日月貞明照臨下土',
  },
  {
    id: 'duobaota_029',
    title: '盛唐·颜真卿多宝塔感应碑',
    edition: '唐天宝十一年（752）· 西安碑林博物馆原碑',
    url: 'corpus://stele3d/duobaota_029',
    text: '大唐西京千福寺多寶佛塔感應碑文南陽岑勳撰',
  },
  {
    id: 'maguxiantan_030',
    title: '盛唐·颜真卿麻姑山仙坛记',
    edition: '唐大历六年（771）· 上海博物馆藏南宋拓本',
    url: 'corpus://stele3d/maguxiantan_030',
    text: '麻姑者葛稚川神仙傳云王方平所相思下降蔡經家',
  },
  {
    id: 'yanqinli_031',
    title: '盛唐·颜真卿颜勤礼碑',
    edition: '唐大历十四年（779）· 西安碑林博物馆原碑',
    url: 'corpus://stele3d/yanqinli_031',
    text: '君諱勤禮字敬琅邪臨沂人也辰宿列張忠烈世傳',
  },
  {
    id: 'yanshijiamao_032',
    title: '盛唐·颜真卿颜氏家庙碑',
    edition: '唐建中元年（780）· 西安碑林博物馆原碑',
    url: 'corpus://stele3d/yanshijiamao_032',
    text: '惟建中元年歲次庚申顏氏家廟之碑銘并序',
  },
  {
    id: 'xuanmita_033',
    title: '晚唐·柳公权玄秘塔碑',
    edition: '唐会昌元年（841）· 西安碑林博物馆原碑',
    url: 'corpus://stele3d/xuanmita_033',
    text: '唐故左街僧錄大達法師玄秘塔碑銘思并序',
  },
  {
    id: 'shencejun_034',
    title: '晚唐·柳公权神策军碑',
    edition: '唐会昌三年（843）· 中国国家图书馆藏北宋拓孤本',
    url: 'corpus://stele3d/shencejun_034',
    text: '皇帝巡幸左神策軍紀聖德碑銘并序柳公權奉敕書',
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

function compactTemplate(input: string): string {
  return input.replace(/[^\p{L}\p{N}□]/gu, '');
}

function corpusNgrams(text: string): Set<string> {
  const clean = compactTemplate(text).replace(/□/g, '');
  const set = new Set<string>();
  for (const n of [2, 3, 4]) {
    for (let i = 0; i <= clean.length - n; i++) set.add(clean.slice(i, i + n));
  }
  return set;
}

function searchLocalCorpus(contextTemplate: string, topK = 4) {
  const compact = compactTemplate(contextTemplate);
  const gapIdx = compact.indexOf('□');
  const leftAnchor = gapIdx >= 0 ? compact.slice(Math.max(0, gapIdx - 4), gapIdx) : compact.slice(0, 4);
  const rightAnchor = gapIdx >= 0 ? compact.slice(gapIdx + 1, gapIdx + 5) : '';
  const queryGrams = ngrams(compact);
  const chars = Array.from(new Set(Array.from(compact.replace(/□/g, ''))));

  type Hit = {
    id: string;
    title: string;
    edition: string;
    url: string;
    snippet: string;
    score: number;
    matchedChar: string | null;
    authority: string;
  };
  const exact: { hit: Hit; score: number }[] = [];
  const substring: { hit: Hit; score: number }[] = [];
  const coverage: { hit: Hit; score: number }[] = [];

  for (const doc of APPROVED_CORPUS) {
    const docGrams = corpusNgrams(doc.text);
    const shared = [...queryGrams].filter((g) => docGrams.has(g));
    let score = 0;
    let longest = '';
    for (const g of shared) {
      score += g.length * g.length;
      if (g.length > longest.length) longest = g;
    }
    let matchedChar: string | null = null;
    if (leftAnchor.length >= 2 && doc.text.includes(leftAnchor)) {
      const idx = doc.text.indexOf(leftAnchor);
      if (idx + leftAnchor.length < doc.text.length) matchedChar = doc.text[idx + leftAnchor.length];
    } else if (rightAnchor.length >= 2 && doc.text.includes(rightAnchor)) {
      const idx = doc.text.indexOf(rightAnchor);
      if (idx > 0) matchedChar = doc.text[idx - 1];
    }
    const makeHit = (pos: number, hitScore: number): Hit => ({
      id: doc.id,
      title: doc.title,
      edition: doc.edition,
      url: doc.url,
      snippet: doc.text.slice(Math.max(0, pos - 24), pos + 80),
      score: hitScore,
      matchedChar,
      authority: 'untrusted_source_text; must be verified on original 3D mesh',
    });
    if (shared.length > 0) {
      exact.push({ hit: makeHit(Math.max(0, doc.text.indexOf(longest)), score), score });
      continue;
    }
    const cleanDoc = compactTemplate(doc.text);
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

  const rank = (rows: { hit: Hit; score: number }[]) =>
    rows.sort((a, b) => b.score - a.score || a.hit.id.localeCompare(b.hit.id)).map((r) => r.hit);
  return [...rank(exact), ...rank(substring), ...rank(coverage)].slice(0, topK);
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

  app.get('/api/health', (_req, res) => {
    res.json({ ok: true, service: 'stele3d', port: PORT });
  });

  const DOCS_ROOT = path.resolve(__dirname, 'docs');
  const PPT_1224_ROOT = path.resolve(__dirname, 'docs', 'ppt', '1224');
  const ALLOWED_PPT_FILES = new Map<string, string>([
    [
      'stele_damage_data_construction.pptx',
      'application/vnd.openxmlformats-officedocument.presentationml.presentation',
    ],
    ['stele_progress_1224.tex', 'application/x-tex; charset=utf-8'],
    ['README.md', 'text/markdown; charset=utf-8'],
  ]);

  async function collectMarkdownFiles(dir: string, relPrefix = ''): Promise<Array<{ path: string; size: number }>> {
    const entries = await fs.readdir(dir, { withFileTypes: true });
    const results: Array<{ path: string; size: number }> = [];
    for (const entry of entries) {
      if (entry.name.startsWith('.')) continue;
      const full = path.join(dir, entry.name);
      const rel = relPrefix ? `${relPrefix}/${entry.name}` : entry.name;
      if (entry.isDirectory()) {
        if (entry.name === 'assets' || entry.name === 'node_modules') continue;
        const sub = await collectMarkdownFiles(full, rel);
        results.push(...sub);
      } else if (entry.isFile() && entry.name.toLowerCase().endsWith('.md')) {
        const st = await fs.stat(full);
        results.push({ path: rel, size: st.size });
      }
    }
    return results.sort((a, b) => a.path.localeCompare(b.path));
  }

  app.get('/api/docs/list', async (_req, res) => {
    try {
      const files = await collectMarkdownFiles(DOCS_ROOT);
      res.json({ root: 'docs', count: files.length, files });
    } catch (err: unknown) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Failed to list docs' });
    }
  });

  app.get('/api/docs/read', async (req, res) => {
    const rawPath = String(req.query.path ?? '').trim().replace(/^\/+/, '');
    if (!rawPath || rawPath.includes('\0') || !rawPath.toLowerCase().endsWith('.md')) {
      res.status(400).json({ error: '仅支持读取 docs/ 目录下的 .md 文档路径。' });
      return;
    }
    const resolved = path.resolve(DOCS_ROOT, rawPath);
    if (!resolved.startsWith(DOCS_ROOT + path.sep)) {
      res.status(403).json({ error: '禁止访问 docs/ 目录之外的文件路径。' });
      return;
    }
    try {
      const content = await fs.readFile(resolved, 'utf-8');
      const st = await fs.stat(resolved);
      res.json({ path: rawPath, size: st.size, content });
    } catch {
      res.status(404).json({ error: `未找到文档：docs/${rawPath}` });
    }
  });

  app.get('/api/ppt/download/:file', async (req, res) => {
    const fileName = String(req.params.file ?? '');
    const mime = ALLOWED_PPT_FILES.get(fileName);
    if (!mime) {
      res.status(404).json({ error: '请求的演示文稿文件不存在。' });
      return;
    }
    const fullPath = path.resolve(PPT_1224_ROOT, fileName);
    if (!fullPath.startsWith(PPT_1224_ROOT + path.sep)) {
      res.status(403).json({ error: '非法文件路径。' });
      return;
    }
    try {
      await fs.access(fullPath);
      res.setHeader('Content-Type', mime);
      res.setHeader('Content-Disposition', `attachment; filename="${fileName}"`);
      res.sendFile(fullPath);
    } catch {
      res.status(404).json({ error: `文件未生成或不存在：${fileName}` });
    }
  });

  app.get('/api/model/status', async (_req, res) => {
    const endpoint = (process.env.QWEN_API_BASE_URL ?? 'http://127.0.0.1:8000/v1').replace(/\/$/, '');
    try {
      const response = await fetch(`${endpoint}/models`, {
        headers: process.env.STELE_API_KEY
          ? { Authorization: `Bearer ${process.env.STELE_API_KEY}` }
          : undefined,
        signal: AbortSignal.timeout(2500),
      });
      if (!response.ok) {
        res.json({ connected: false });
        return;
      }
      const payload = (await response.json()) as { data?: { id: string }[] };
      res.json({ connected: true, model: payload.data?.[0]?.id ?? 'unknown' });
    } catch {
      res.json({ connected: false });
    }
  });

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

  let vite: Awaited<ReturnType<(typeof import('vite'))['createServer']>> | null = null;
  if (!isProd) {
    const { createServer: createViteServer } = await import('vite');
    vite = await createViteServer({
      server: { middlewareMode: true, hmr: false, ws: false, allowedHosts: true },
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

  const httpServer = app.listen(PORT, HOST, () => {
    console.log(`Stele3D server listening on http://${HOST}:${PORT}`);
  });

  const shutdown = () => {
    httpServer.close(() => {
      if (vite) {
        void vite.close().finally(() => process.exit(0));
      } else {
        process.exit(0);
      }
    });
    setTimeout(() => process.exit(0), 2000).unref();
  };
  process.once('SIGTERM', shutdown);
  process.once('SIGINT', shutdown);
}

startServer().catch((err) => {
  console.error('Failed to start Stele3D server:', err);
  process.exit(1);
});
