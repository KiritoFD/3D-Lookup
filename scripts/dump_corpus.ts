// Dump the browser corpus into the Python agent's approved JSONL format.
import { writeFileSync } from 'node:fs';
import { CALIBRATED_SPECIMENS_36 } from '../src/engine/calibratedDataset36';

const seen = new Set<string>();
const rows: Record<string, string>[] = [];
const push = (row: Record<string, string>) => {
  if (seen.has(row.text)) return;
  seen.add(row.text);
  rows.push(row);
};

for (const spec of CALIBRATED_SPECIMENS_36) {
  push({
    id: `stele_${spec.id.toLowerCase()}`,
    title: spec.sourceText,
    text: spec.inscription16.join(''),
    url: `corpus://stele3d/${spec.id.toLowerCase()}`,
    edition: `${spec.provenance.carvingYear} · ${spec.provenance.museumOrSite}`,
    asset_id: spec.id.toLowerCase(),
  });
}

push({ id: 'qzw_zhiyong_001', title: '智永真草千字文（关中本）',
  text: '天地玄黃宇宙洪荒日月盈昃辰宿列張寒來暑往秋收冬藏閏餘成歲律呂調陽雲騰致雨露結為霜',
  url: 'corpus://stele3d/qzw_zhiyong_001', edition: '北宋大观三年西安碑林刻石本', asset_id: 'qzw_zhiyong_001' });
push({ id: 'qzw_variant_003', title: '敦煌写本千字文异文对照（S.2512）',
  text: '天地玄黃宇宙洪荒日月盈仄辰宿列張寒來暑往秋收冬藏閏餘成歲律呂調陽雲騰致雨露結為霜',
  url: 'corpus://stele3d/qzw_variant_003', edition: '敦煌遗书 S.2512 唐写本异文系统', asset_id: 'qzw_variant_003' });
push({ id: 'qzw_parallel_yijing_005', title: '《周易·丰卦》典源并出句',
  text: '日中則昃月盈則食天地盈虛與時消息而況於人乎況於鬼神乎',
  url: 'corpus://stele3d/qzw_parallel_yijing_005', edition: '唐开成石经周易刻石本', asset_id: 'qzw_parallel_yijing_005' });

writeFileSync(process.argv[2], rows.map((r) => JSON.stringify(r)).join('\n') + '\n', 'utf8');
console.log(rows.length, 'documents');
