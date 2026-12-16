// Dump the browser corpus into the Python agent's approved JSONL format.
import { writeFileSync } from 'node:fs';
import { CALIBRATED_SPECIMENS_36 } from '../src/engine/calibratedDataset36';
import { EXTRA_CLASSICAL_DOCS } from '../src/engine/clientCorpus';

const seen = new Set<string>();
const rows: Record<string, string>[] = [];
const push = (row: Record<string, string>) => {
  if (seen.has(row.text)) return;
  seen.add(row.text);
  rows.push(row);
};

for (const doc of EXTRA_CLASSICAL_DOCS) {
  push({ id: doc.id, title: doc.title, text: doc.text, url: doc.url,
    edition: doc.edition, asset_id: doc.id });
}

for (const sp of CALIBRATED_SPECIMENS_36) {
  push({
    id: `stele_${sp.id.toLowerCase()}`,
    title: sp.sourceText,
    text: sp.inscription16.join(''),
    url: `corpus://stele3d/${sp.id.toLowerCase()}`,
    edition: `${sp.provenance.carvingYear} · ${sp.provenance.museumOrSite}`,
    asset_id: sp.id.toLowerCase(),
  });
}

writeFileSync(process.argv[2], rows.map((r) => JSON.stringify(r)).join('\n') + '\n', 'utf8');
console.log(rows.length, 'documents');
