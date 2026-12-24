import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { describe, it } from 'node:test';
import { DOC_CATALOG, EXPERIMENT_TRACKS, PRESENTATION_SLIDES } from '../data/showcaseData.ts';
import {
  clampSlideIndex,
  computePercentDelta,
  filterDocCatalog,
  filterSlidesByChapter,
  formatByteSize,
  parseInlineMarkdown,
  parseMarkdownBlocks,
  resolveDocsRelativePath,
  stepSlideIndex,
} from './showcaseLogic.ts';

describe('showcaseLogic slide navigation & filtering', () => {
  it('clamps out-of-range slide indices safely', () => {
    assert.equal(clampSlideIndex(-5, 16), 0);
    assert.equal(clampSlideIndex(0, 16), 0);
    assert.equal(clampSlideIndex(15, 16), 15);
    assert.equal(clampSlideIndex(99, 16), 15);
    assert.equal(clampSlideIndex(3.9, 16), 3);
    assert.equal(clampSlideIndex(Number.NaN, 16), 0);
    assert.equal(clampSlideIndex(2, 0), 0);
  });

  it('steps slides with clamp or wraparound', () => {
    assert.equal(stepSlideIndex(0, -1, 16, false), 0);
    assert.equal(stepSlideIndex(15, 1, 16, false), 15);
    assert.equal(stepSlideIndex(0, -1, 16, true), 15);
    assert.equal(stepSlideIndex(15, 1, 16, true), 0);
    assert.equal(stepSlideIndex(4, 2, 16, false), 6);
  });

  it('filters 16 slides by chapter accurately', () => {
    assert.equal(PRESENTATION_SLIDES.length, 16);
    assert.equal(filterSlidesByChapter(PRESENTATION_SLIDES, 'all').length, 16);
    assert.equal(filterSlidesByChapter(PRESENTATION_SLIDES, 'data').length, 3);
    assert.equal(filterSlidesByChapter(PRESENTATION_SLIDES, 'generation').length, 4);
    assert.equal(filterSlidesByChapter(PRESENTATION_SLIDES, 'eval').length, 2);
    assert.equal(filterSlidesByChapter(PRESENTATION_SLIDES, 'agent').length, 4);
    assert.equal(filterSlidesByChapter(PRESENTATION_SLIDES, 'overview').length, 3);
  });
});

describe('showcaseLogic docs catalog & markdown parsing', () => {
  it('filters docs by category and multi-token query', () => {
    const all = filterDocCatalog(DOC_CATALOG, 'all', '');
    assert.equal(all.length, DOC_CATALOG.length);

    const yd = filterDocCatalog(DOC_CATALOG, 'progress', 'YD-Net MAE');
    assert.ok(yd.length >= 1);
    assert.ok(yd.some((d) => d.path === 'exp/stele-v71-yd-ds.md'));

    const edge = filterDocCatalog(DOC_CATALOG, 'agent', 'v9.4.2 粉笔');
    assert.equal(edge.length, 1);
    assert.equal(edge[0].path, 'exp/edge-agent-v94-chalk.md');
  });

  it('parses headings, tables, lists, code blocks, quotes, and inline tokens', () => {
    const md = [
      '# 标题一',
      '',
      '普通段落包含 **加粗**、`code` 和 [链接](stele-v71-yd-ds.md)。',
      '',
      '> 引用内容',
      '',
      '| 模型 | MAE |',
      '| --- | --- |',
      '| P1-A | 0.1670 |',
      '| P1-B | 0.2139 |',
      '',
      '- 条目 A',
      '- 条目 B',
      '',
      '```bash',
      'node scripts/build_ppt_1224.mjs',
      '```',
    ].join('\n');

    const blocks = parseMarkdownBlocks(md);
    assert.equal(blocks[0].type, 'heading');
    assert.equal(blocks[1].type, 'paragraph');
    assert.equal(blocks[2].type, 'blockquote');
    assert.equal(blocks[3].type, 'table');
    if (blocks[3].type === 'table') {
      assert.deepEqual(blocks[3].headers, ['模型', 'MAE']);
      assert.equal(blocks[3].rows.length, 2);
      assert.equal(blocks[3].rows[0][1], '0.1670');
    }
    assert.equal(blocks[4].type, 'list');
    assert.equal(blocks[5].type, 'code');

    const inline = parseInlineMarkdown('对比 **P1-A** 与 `0.1670` ([详情](README.md))');
    assert.ok(inline.some((t) => t.type === 'strong' && t.text === 'P1-A'));
    assert.ok(inline.some((t) => t.type === 'code' && t.text === '0.1670'));
    assert.ok(inline.some((t) => t.type === 'link' && t.href === 'README.md'));
  });

  it('resolves relative docs markdown links and blocks external or upward traversal', () => {
    assert.equal(
      resolveDocsRelativePath('exp/PROGRESS_SUMMARY_2026-12-24.md', 'stele-v71-yd-ds.md'),
      'exp/stele-v71-yd-ds.md',
    );
    assert.equal(
      resolveDocsRelativePath('exp/README.md', '../ppt/1224/README.md'),
      'ppt/1224/README.md',
    );
    assert.equal(
      resolveDocsRelativePath('README.md', '../../etc/passwd.md'),
      null,
    );
    assert.equal(resolveDocsRelativePath('README.md', 'https://example.com/a.md'), null);
  });

  it('formats byte sizes and computes percentage deltas safely', () => {
    assert.equal(formatByteSize(512), '512 B');
    assert.equal(formatByteSize(2048), '2.0 KB');
    assert.equal(formatByteSize(14 * 1024 * 1024), '14.00 MB');

    const delta = computePercentDelta(0.2139, 0.1670);
    assert.ok(delta !== null && Math.abs(delta - -21.926) < 0.05);
    assert.equal(computePercentDelta(0, 1), null);
  });
});

describe('showcaseData asset and docs integrity', () => {
  it('ensures every slide image asset exists in public/showcase-assets and every doc exists in docs/', () => {
    const publicDir = path.resolve(process.cwd(), 'public');
    const docsDir = path.resolve(process.cwd(), 'docs');

    assert.equal(EXPERIMENT_TRACKS.length, 6);

    for (let i = 0; i < PRESENTATION_SLIDES.length; i++) {
      const slide = PRESENTATION_SLIDES[i];
      assert.equal(slide.id, i + 1);
      for (const img of slide.images ?? []) {
        assert.ok(img.src.startsWith('/showcase-assets/'), `Unexpected src: ${img.src}`);
        const diskPath = path.join(publicDir, img.src.replace(/^\/+/, ''));
        assert.ok(fs.existsSync(diskPath), `Missing image asset on disk: ${diskPath}`);
      }
      if (slide.relatedDocPath) {
        const docFile = path.join(docsDir, slide.relatedDocPath);
        assert.ok(fs.existsSync(docFile), `Missing slide doc on disk: ${docFile}`);
      }
    }

    for (const doc of DOC_CATALOG) {
      const diskDoc = path.join(docsDir, doc.path);
      assert.ok(fs.existsSync(diskDoc), `Missing catalog doc on disk: ${diskDoc}`);
    }
  });
});
