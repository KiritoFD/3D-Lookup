export type ShowcaseSectionId = 'overview' | 'deck' | 'experiments' | 'docs' | 'workbench3d';

export type SlideChapterId = 'all' | 'overview' | 'data' | 'generation' | 'eval' | 'agent';

export interface SlideSummaryItem {
  id: number;
  chapter: Exclude<SlideChapterId, 'all'>;
  chapterLabel: string;
  title: string;
  subtitle: string;
}

export interface DocCatalogEntry {
  path: string;
  title: string;
  category: 'progress' | 'ppt' | 'agent' | 'vlm' | 'deploy';
  categoryLabel: string;
  date: string;
  summary: string;
  keywords: string[];
  featured?: boolean;
}

/**
 * Clamp a slide index safely to [0, total - 1].
 */
export function clampSlideIndex(index: number, total: number): number {
  if (total <= 0 || !Number.isFinite(index)) return 0;
  return Math.max(0, Math.min(total - 1, Math.trunc(index)));
}

/**
 * Compute next slide index given delta (-1 or +1) with optional wrap.
 */
export function stepSlideIndex(current: number, delta: number, total: number, wrap = false): number {
  if (total <= 0) return 0;
  const raw = current + delta;
  if (wrap) {
    return ((raw % total) + total) % total;
  }
  return clampSlideIndex(raw, total);
}

/**
 * Filter slides by chapter while preserving order.
 */
export function filterSlidesByChapter<T extends { chapter: Exclude<SlideChapterId, 'all'> }>(
  slides: readonly T[],
  chapter: SlideChapterId,
): T[] {
  if (chapter === 'all') return [...slides];
  return slides.filter((s) => s.chapter === chapter);
}

/**
 * Filter docs by category and case-insensitive multi-token search query.
 */
export function filterDocCatalog(
  docs: readonly DocCatalogEntry[],
  category: DocCatalogEntry['category'] | 'all',
  query: string,
): DocCatalogEntry[] {
  const byCategory = category === 'all' ? docs : docs.filter((d) => d.category === category);
  const tokens = query
    .trim()
    .toLowerCase()
    .split(/\s+/)
    .filter(Boolean);
  if (tokens.length === 0) return [...byCategory];

  return byCategory.filter((doc) => {
    const haystack = [
      doc.title,
      doc.path,
      doc.summary,
      doc.categoryLabel,
      doc.date,
      ...doc.keywords,
    ]
      .join(' ')
      .toLowerCase();
    return tokens.every((t) => haystack.includes(t));
  });
}

/**
 * Format byte length into compact human-readable KB/MB string.
 */
export function formatByteSize(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) return '0 B';
  if (bytes < 1024) return `${Math.round(bytes)} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

/**
 * Compute relative delta percentage (e.g. +14.6% or -21.9%) with safe zero guard.
 */
export function computePercentDelta(baseline: number, current: number): number | null {
  if (!Number.isFinite(baseline) || !Number.isFinite(current) || baseline === 0) {
    return null;
  }
  return ((current - baseline) / Math.abs(baseline)) * 100;
}

/**
 * Safe structured Markdown AST for rendering real docs/*.md without raw HTML injection.
 */
export type MarkdownInlineToken =
  | { type: 'text'; text: string }
  | { type: 'code'; text: string }
  | { type: 'strong'; text: string }
  | { type: 'link'; text: string; href: string };

export type MarkdownBlock =
  | { type: 'heading'; level: 1 | 2 | 3 | 4; text: string }
  | { type: 'paragraph'; tokens: MarkdownInlineToken[] }
  | { type: 'blockquote'; lines: string[] }
  | { type: 'list'; ordered: boolean; items: MarkdownInlineToken[][] }
  | { type: 'code'; lang: string; content: string }
  | { type: 'table'; headers: string[]; rows: string[][] }
  | { type: 'hr' };

export function parseInlineMarkdown(line: string): MarkdownInlineToken[] {
  const tokens: MarkdownInlineToken[] = [];
  const regex = /(`[^`]+`|\*\*[^*]+\*\*|\[[^\]]+\]\([^)]+\))/g;
  let lastIndex = 0;
  let match: RegExpExecArray | null;

  while ((match = regex.exec(line)) !== null) {
    if (match.index > lastIndex) {
      tokens.push({ type: 'text', text: line.slice(lastIndex, match.index) });
    }
    const raw = match[0];
    if (raw.startsWith('`') && raw.endsWith('`')) {
      tokens.push({ type: 'code', text: raw.slice(1, -1) });
    } else if (raw.startsWith('**') && raw.endsWith('**')) {
      tokens.push({ type: 'strong', text: raw.slice(2, -2) });
    } else if (raw.startsWith('[')) {
      const m = raw.match(/^\[([^\]]+)\]\(([^)]+)\)$/);
      if (m) {
        tokens.push({ type: 'link', text: m[1], href: m[2] });
      } else {
        tokens.push({ type: 'text', text: raw });
      }
    }
    lastIndex = match.index + raw.length;
  }

  if (lastIndex < line.length) {
    tokens.push({ type: 'text', text: line.slice(lastIndex) });
  }
  return tokens.length > 0 ? tokens : [{ type: 'text', text: line }];
}

function splitTableRow(row: string): string[] {
  const trimmed = row.trim().replace(/^\|/, '').replace(/\|$/, '');
  return trimmed.split('|').map((cell) => cell.trim());
}

function isTableSeparator(line: string): boolean {
  const trimmed = line.trim();
  if (!trimmed.includes('-')) return false;
  return /^\|?[\s:|-]+\|?$/.test(trimmed);
}

/**
 * Parse Markdown text into safe structured blocks (headings, tables, lists, code blocks, quotes, paragraphs).
 */
export function parseMarkdownBlocks(source: string): MarkdownBlock[] {
  const lines = source.replace(/\r\n/g, '\n').split('\n');
  const blocks: MarkdownBlock[] = [];
  let i = 0;

  while (i < lines.length) {
    const raw = lines[i];
    const trimmed = raw.trim();

    if (!trimmed) {
      i += 1;
      continue;
    }

    // Fenced code block
    if (trimmed.startsWith('```')) {
      const lang = trimmed.slice(3).trim();
      const codeLines: string[] = [];
      i += 1;
      while (i < lines.length && !lines[i].trim().startsWith('```')) {
        codeLines.push(lines[i]);
        i += 1;
      }
      if (i < lines.length) i += 1;
      blocks.push({ type: 'code', lang, content: codeLines.join('\n') });
      continue;
    }

    // Horizontal rule
    if (/^(-{3,}|\*{3,}|_{3,})$/.test(trimmed)) {
      blocks.push({ type: 'hr' });
      i += 1;
      continue;
    }

    // Heading
    const headingMatch = trimmed.match(/^(#{1,4})\s+(.+)$/);
    if (headingMatch) {
      const level = headingMatch[1].length as 1 | 2 | 3 | 4;
      blocks.push({ type: 'heading', level, text: headingMatch[2].trim() });
      i += 1;
      continue;
    }

    // Blockquote
    if (trimmed.startsWith('>')) {
      const quoteLines: string[] = [];
      while (i < lines.length && lines[i].trim().startsWith('>')) {
        quoteLines.push(lines[i].trim().replace(/^>\s?/, ''));
        i += 1;
      }
      blocks.push({ type: 'blockquote', lines: quoteLines });
      continue;
    }

    // Pipe table
    if (
      trimmed.includes('|') &&
      i + 1 < lines.length &&
      isTableSeparator(lines[i + 1])
    ) {
      const headers = splitTableRow(trimmed);
      i += 2;
      const rows: string[][] = [];
      while (i < lines.length && lines[i].trim().includes('|') && lines[i].trim().length > 0) {
        rows.push(splitTableRow(lines[i]));
        i += 1;
      }
      blocks.push({ type: 'table', headers, rows });
      continue;
    }

    // Unordered or ordered list
    if (/^([-*+])\s+/.test(trimmed) || /^\d+\.\s+/.test(trimmed)) {
      const ordered = /^\d+\.\s+/.test(trimmed);
      const items: MarkdownInlineToken[][] = [];
      while (i < lines.length) {
        const cur = lines[i].trim();
        const itemMatch = ordered ? cur.match(/^\d+\.\s+(.+)$/) : cur.match(/^[-*+]\s+(.+)$/);
        if (!itemMatch) break;
        items.push(parseInlineMarkdown(itemMatch[1]));
        i += 1;
      }
      blocks.push({ type: 'list', ordered, items });
      continue;
    }

    // Paragraph (coalesce contiguous plain lines)
    const paraLines: string[] = [];
    while (i < lines.length) {
      const cur = lines[i].trim();
      if (
        !cur ||
        cur.startsWith('```') ||
        cur.startsWith('#') ||
        cur.startsWith('>') ||
        /^([-*+])\s+/.test(cur) ||
        /^\d+\.\s+/.test(cur) ||
        /^(-{3,}|\*{3,}|_{3,})$/.test(cur) ||
        (cur.includes('|') && i + 1 < lines.length && isTableSeparator(lines[i + 1]))
      ) {
        break;
      }
      paraLines.push(cur);
      i += 1;
    }
    blocks.push({ type: 'paragraph', tokens: parseInlineMarkdown(paraLines.join(' ')) });
  }

  return blocks;
}

/**
 * Resolve a relative markdown link inside docs/ to a canonical docs-relative path.
 */
export function resolveDocsRelativePath(currentDocPath: string, href: string): string | null {
  if (!href || /^(https?:|mailto:|#)/i.test(href)) return null;
  const cleanHref = href.split('#')[0].split('?')[0].trim();
  if (!cleanHref.toLowerCase().endsWith('.md')) return null;

  const baseSegments = currentDocPath.split('/').slice(0, -1);
  const relSegments = cleanHref.split('/');
  const stack = [...baseSegments];

  for (const seg of relSegments) {
    if (!seg || seg === '.') continue;
    if (seg === '..') {
      if (stack.length === 0) return null;
      stack.pop();
    } else {
      stack.push(seg);
    }
  }
  return stack.length > 0 ? stack.join('/') : null;
}

export interface DocsFileEntry {
  path: string;
  size: number;
}

export interface DocsTreeNode {
  name: string;
  path: string;
  type: 'folder' | 'file';
  size?: number;
  directFileCount?: number;
  totalFileCount?: number;
  children?: DocsTreeNode[];
}

/**
 * Convert flat docs-relative file paths into a sorted collapsible directory tree
 * with direct and recursive file counts per folder.
 */
export function buildDocsTree(files: readonly DocsFileEntry[]): DocsTreeNode[] {
  interface MutableFolder {
    name: string;
    path: string;
    folders: Map<string, MutableFolder>;
    files: DocsTreeNode[];
  }

  const root: MutableFolder = { name: 'docs', path: '', folders: new Map(), files: [] };

  for (const file of files) {
    const clean = file.path.replace(/^\/+/, '').trim();
    if (!clean) continue;
    const parts = clean.split('/');
    let cursor = root;
    for (let i = 0; i < parts.length - 1; i++) {
      const seg = parts[i];
      let next = cursor.folders.get(seg);
      if (!next) {
        next = {
          name: seg,
          path: cursor.path ? `${cursor.path}/${seg}` : seg,
          folders: new Map(),
          files: [],
        };
        cursor.folders.set(seg, next);
      }
      cursor = next;
    }
    cursor.files.push({
      name: parts[parts.length - 1],
      path: clean,
      type: 'file',
      size: file.size,
    });
  }

  function finalize(folder: MutableFolder): { nodes: DocsTreeNode[]; total: number } {
    const folderNodes: DocsTreeNode[] = [];
    let total = folder.files.length;

    const sortedSubfolders = [...folder.folders.values()].sort((a, b) =>
      a.name.localeCompare(b.name),
    );
    for (const sub of sortedSubfolders) {
      const res = finalize(sub);
      total += res.total;
      folderNodes.push({
        name: sub.name,
        path: sub.path,
        type: 'folder',
        directFileCount: sub.files.length,
        totalFileCount: res.total,
        children: res.nodes,
      });
    }

    const sortedFiles = [...folder.files].sort((a, b) => {
      if (a.name.toLowerCase() === 'readme.md') return -1;
      if (b.name.toLowerCase() === 'readme.md') return 1;
      return a.name.localeCompare(b.name);
    });

    return { nodes: [...folderNodes, ...sortedFiles], total };
  }

  return finalize(root).nodes;
}

