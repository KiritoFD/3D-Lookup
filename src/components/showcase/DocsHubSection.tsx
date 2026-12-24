import { useEffect, useMemo, useState } from 'react';
import { BookOpen, FileText, FolderTree, Search } from 'lucide-react';
import { DOC_CATALOG } from '../../data/showcaseData';
import {
  filterDocCatalog,
  formatByteSize,
  parseInlineMarkdown,
  parseMarkdownBlocks,
  resolveDocsRelativePath,
  type DocCatalogEntry,
  type MarkdownInlineToken,
} from '../../utils/showcaseLogic';

interface DocsHubSectionProps {
  initialDocPath?: string;
}

const CATEGORY_TABS: Array<{ id: DocCatalogEntry['category'] | 'all'; label: string }> = [
  { id: 'all', label: '全部文档' },
  { id: 'progress', label: '进展与实验' },
  { id: 'ppt', label: '演示文稿' },
  { id: 'vlm', label: 'VLM 评测' },
  { id: 'agent', label: 'Agent 架构' },
  { id: 'deploy', label: '双机部署' },
];

export function DocsHubSection({
  initialDocPath = 'exp/PROGRESS_SUMMARY_2026-12-24.md',
}: DocsHubSectionProps) {
  const [category, setCategory] = useState<DocCatalogEntry['category'] | 'all'>('all');
  const [query, setQuery] = useState<string>('');
  const [selectedPath, setSelectedPath] = useState<string>(initialDocPath);
  const [docContent, setDocContent] = useState<string>('');
  const [docSize, setDocSize] = useState<number>(0);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [allDiskDocsCount, setAllDiskDocsCount] = useState<number>(DOC_CATALOG.length);

  useEffect(() => {
    setSelectedPath(initialDocPath);
  }, [initialDocPath]);

  useEffect(() => {
    let active = true;
    fetch('/api/docs/list')
      .then((res) => (res.ok ? res.json() : null))
      .then((data: { count?: number } | null) => {
        if (active && typeof data?.count === 'number') {
          setAllDiskDocsCount(data.count);
        }
      })
      .catch(() => {
        // Non-blocking count refresh
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError(null);

    fetch(`/api/docs/read?path=${encodeURIComponent(selectedPath)}`)
      .then(async (res) => {
        const data = (await res.json()) as { content?: string; size?: number; error?: string };
        if (!res.ok) {
          throw new Error(data.error || `HTTP ${res.status}`);
        }
        return data;
      })
      .then((data) => {
        if (!active) return;
        setDocContent(data.content ?? '');
        setDocSize(data.size ?? 0);
        setLoading(false);
      })
      .catch((err: unknown) => {
        if (!active) return;
        setError(err instanceof Error ? err.message : '文档读取失败');
        setLoading(false);
      });

    return () => {
      active = false;
    };
  }, [selectedPath]);

  const filteredDocs = useMemo(
    () => filterDocCatalog(DOC_CATALOG, category, query),
    [category, query],
  );

  const selectedMeta = useMemo(
    () => DOC_CATALOG.find((d) => d.path === selectedPath) ?? null,
    [selectedPath],
  );

  const parsedBlocks = useMemo(() => parseMarkdownBlocks(docContent), [docContent]);

  const renderInlineTokens = (tokens: MarkdownInlineToken[]) =>
    tokens.map((tok, i) => {
      if (tok.type === 'code') {
        return (
          <code
            key={i}
            className="mx-0.5 border border-[#E5DFD3] bg-[#F3EFE6] px-1.5 py-0.5 font-mono-tabular text-[12px] text-[#1D6B5C]"
          >
            {tok.text}
          </code>
        );
      }
      if (tok.type === 'strong') {
        return (
          <strong key={i} className="font-semibold text-[#1B2430]">
            {tok.text}
          </strong>
        );
      }
      if (tok.type === 'link') {
        const resolved = resolveDocsRelativePath(selectedPath, tok.href);
        if (resolved) {
          return (
            <button
              key={i}
              type="button"
              onClick={() => setSelectedPath(resolved)}
              className="font-medium text-[#1D6B5C] underline decoration-[#1D6B5C]/45 underline-offset-4 hover:decoration-[#1D6B5C]"
            >
              {tok.text}
            </button>
          );
        }
        return (
          <span key={i} className="font-medium text-[#1D6B5C]">
            {tok.text}
          </span>
        );
      }
      return <span key={i}>{tok.text}</span>;
    });

  return (
    <div className="mx-auto max-w-[1380px] px-5 pb-20 pt-8 sm:px-8 lg:px-10">
      {/* Header */}
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-[#DDD6C8] pb-5">
        <div>
          <div className="font-mono-tabular text-xs tracking-[0.12em] text-[#1D6B5C] uppercase">
            docs/ Knowledge Archive · Live Markdown Reader
          </div>
          <h1 className="mt-1 font-display text-2xl font-bold text-[#1B2430] sm:text-3xl">
            整理后的实验与架构文档中心
          </h1>
        </div>
        <div className="flex items-center gap-3 font-mono-tabular text-xs text-[#5F6875]">
          <FolderTree className="h-4 w-4 text-[#1D6B5C]" />
          <span>精选核心报告 {DOC_CATALOG.length} 篇 · 仓库 docs/ 共 {allDiskDocsCount} 份 Markdown</span>
        </div>
      </div>

      {/* Category & Search Controls */}
      <div className="mt-5 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-1 border border-[#DDD6C8] bg-white p-1">
          {CATEGORY_TABS.map((tab) => {
            const active = category === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => setCategory(tab.id)}
                className={`px-3 py-1.5 text-xs font-medium transition-colors ${
                  active
                    ? 'bg-[#1D6B5C] text-white'
                    : 'text-[#4A5360] hover:bg-[#F3EFE6] hover:text-[#1B2430]'
                }`}
              >
                {tab.label}
              </button>
            );
          })}
        </div>

        <label className="relative flex w-full items-center sm:w-80">
          <Search className="pointer-events-none absolute left-3 h-4 w-4 text-[#7A828E]" />
          <input
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="检索关键词：YD-Net / real490 / Edge / BAGEL…"
            className="w-full border border-[#DDD6C8] bg-white py-2 pl-9 pr-3 text-xs text-[#1B2430] outline-none placeholder:text-[#8E95A0] focus:border-[#1D6B5C]"
          />
        </label>
      </div>

      {/* Master-Detail Reader Grid */}
      <div className="mt-5 grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Left Sidebar Catalog */}
        <aside className="space-y-2 lg:col-span-4">
          {filteredDocs.length === 0 ? (
            <div className="border border-[#DDD6C8] bg-white p-6 text-center text-xs text-[#5F6875]">
              未找到匹配“{query}”的文档，请清除筛选重试。
            </div>
          ) : (
            filteredDocs.map((doc) => {
              const active = doc.path === selectedPath;
              return (
                <button
                  key={doc.path}
                  type="button"
                  onClick={() => setSelectedPath(doc.path)}
                  className={`flex w-full flex-col border p-3.5 text-left transition-colors ${
                    active
                      ? 'border-[#1D6B5C] bg-[#E8F3F0]'
                      : 'border-[#DDD6C8] bg-white hover:border-[#1B2430]/40'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2 font-mono-tabular text-[11px] text-[#5F6875]">
                    <span className={active ? 'font-semibold text-[#1D6B5C]' : ''}>
                      {doc.categoryLabel}
                    </span>
                    <span>{doc.date}</span>
                  </div>
                  <div className="mt-1 text-sm font-bold text-[#1B2430]">{doc.title}</div>
                  <p className="mt-1 line-clamp-2 text-xs leading-relaxed text-[#525B68]">
                    {doc.summary}
                  </p>
                  <div className="mt-2 truncate font-mono-tabular text-[10.5px] text-[#7A828E]">
                    docs/{doc.path}
                  </div>
                </button>
              );
            })
          )}
        </aside>

        {/* Right Live Markdown Reader */}
        <article className="min-h-[620px] border border-[#DDD6C8] bg-white lg:col-span-8">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#DDD6C8] bg-[#FAF8F4] px-6 py-4">
            <div className="min-w-0">
              <div className="flex items-center gap-2 font-mono-tabular text-[11px] text-[#1D6B5C]">
                <FileText className="h-3.5 w-3.5 shrink-0" />
                <span className="truncate">docs/{selectedPath}</span>
              </div>
              <h2 className="mt-1 font-display text-xl font-bold text-[#1B2430]">
                {selectedMeta?.title ?? selectedPath}
              </h2>
            </div>
            <div className="flex items-center gap-3 font-mono-tabular text-xs text-[#5F6875]">
              {docSize > 0 && <span>{formatByteSize(docSize)}</span>}
              <BookOpen className="h-4 w-4 text-[#1D6B5C]" />
            </div>
          </div>

          <div className="max-h-[760px] overflow-y-auto px-6 py-6 sm:px-8">
            {loading ? (
              <div className="py-16 text-center text-sm text-[#5F6875]">正在加载文档内容…</div>
            ) : error ? (
              <div className="border border-[#F2D5D2] bg-[#FBECEA] p-4 text-sm text-[#8E2A20]">
                {error}
              </div>
            ) : (
              <div className="space-y-4 text-[14px] leading-[1.8] text-[#2B3440]">
                {parsedBlocks.map((block, idx) => {
                  if (block.type === 'heading') {
                    if (block.level === 1) {
                      return (
                        <h1
                          key={idx}
                          className="border-b border-[#EAE4D8] pb-2 pt-2 font-display text-2xl font-bold text-[#1B2430]"
                        >
                          {block.text}
                        </h1>
                      );
                    }
                    if (block.level === 2) {
                      return (
                        <h2
                          key={idx}
                          className="pt-4 font-display text-lg font-bold text-[#1D6B5C]"
                        >
                          {block.text}
                        </h2>
                      );
                    }
                    return (
                      <h3 key={idx} className="pt-2 font-display text-base font-bold text-[#1B2430]">
                        {block.text}
                      </h3>
                    );
                  }

                  if (block.type === 'hr') {
                    return <hr key={idx} className="border-[#EAE4D8]" />;
                  }

                  if (block.type === 'blockquote') {
                    return (
                      <blockquote
                        key={idx}
                        className="border border-[#DDD6C8] bg-[#FAF8F4] px-4 py-3 text-[13px] text-[#4A5360]"
                      >
                        {block.lines.map((line, li) => (
                          <p key={li}>{renderInlineTokens(parseInlineMarkdown(line))}</p>
                        ))}
                      </blockquote>
                    );
                  }

                  if (block.type === 'code') {
                    return (
                      <pre
                        key={idx}
                        className="overflow-x-auto border border-[#DDD6C8] bg-[#1B2430] p-4 font-mono-tabular text-xs leading-relaxed text-[#EFEAE0]"
                      >
                        <code>{block.content}</code>
                      </pre>
                    );
                  }

                  if (block.type === 'table') {
                    return (
                      <div key={idx} className="overflow-x-auto border border-[#DDD6C8]">
                        <table className="w-full border-collapse text-left text-xs">
                          <thead>
                            <tr className="border-b border-[#DDD6C8] bg-[#F3EFE6] font-semibold text-[#1B2430]">
                              {block.headers.map((h, hi) => (
                                <th key={hi} className="px-3 py-2">
                                  {renderInlineTokens(parseInlineMarkdown(h))}
                                </th>
                              ))}
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-[#EEE9DF]">
                            {block.rows.map((row, ri) => (
                              <tr key={ri} className="hover:bg-[#FAF8F4]">
                                {row.map((cell, ci) => (
                                  <td key={ci} className="px-3 py-2 text-[#3E4652]">
                                    {renderInlineTokens(parseInlineMarkdown(cell))}
                                  </td>
                                ))}
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    );
                  }

                  if (block.type === 'list') {
                    const ListTag = block.ordered ? 'ol' : 'ul';
                    return (
                      <ListTag
                        key={idx}
                        className={`space-y-1.5 pl-5 text-[13.5px] ${
                          block.ordered ? 'list-decimal' : 'list-disc'
                        }`}
                      >
                        {block.items.map((itemTokens, ii) => (
                          <li key={ii}>{renderInlineTokens(itemTokens)}</li>
                        ))}
                      </ListTag>
                    );
                  }

                  return (
                    <p key={idx} className="text-[14px] text-[#353E4B]">
                      {renderInlineTokens(block.tokens)}
                    </p>
                  );
                })}
              </div>
            )}
          </div>
        </article>
      </div>
    </div>
  );
}
