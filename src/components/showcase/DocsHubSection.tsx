import { useEffect, useMemo, useState } from 'react';
import {
  BookOpen,
  ChevronDown,
  ChevronRight,
  Compass,
  FileText,
  Folder,
  FolderOpen,
  FolderTree,
  Layers,
  ListFilter,
  Search,
} from 'lucide-react';
import { DOC_CATALOG } from '../../data/showcaseData';
import {
  buildDocsTree,
  filterDocCatalog,
  formatByteSize,
  parseInlineMarkdown,
  parseMarkdownBlocks,
  resolveDocsRelativePath,
  type DocCatalogEntry,
  type DocsFileEntry,
  type DocsTreeNode,
  type MarkdownInlineToken,
} from '../../utils/showcaseLogic';

interface DocsHubSectionProps {
  initialDocPath?: string;
}

const CATEGORY_TABS: Array<{ id: DocCatalogEntry['category'] | 'all'; label: string }> = [
  { id: 'all', label: '全部文档' },
  { id: 'progress', label: '深度整合与实验' },
  { id: 'ppt', label: '演示文稿' },
  { id: 'vlm', label: 'VLM 评测' },
  { id: 'agent', label: 'Agent 架构' },
  { id: 'deploy', label: '双机部署' },
];

const FEATURED_SYNTHESIS_DOCS = [
  {
    path: '01-overview/EXPERIMENT_AND_DATA_LEDGER.md',
    eyebrow: '01 · DATA & RESULTS LEDGER',
    title: '实验结果与数据全景台账',
    desc: '12+ 数据集切分与零泄漏矩阵、六大主线定量横评与 6 条负面结果止损清单。',
    accent: 'text-[#1D6B5C]',
  },
  {
    path: '02-physics-and-data/PHYSICS_SIMULATION_ANALYSIS.md',
    eyebrow: '02 · PHYSICS SIMULATION CRITIQUE',
    title: '物理模拟问题深度思考',
    desc: '解剖盲去噪捷径、P1-A 不可辨识、P2 饱和、eta 边界与 W3Dge/Nyquist 红线及 V4 演进。',
    accent: 'text-[#B36B16]',
  },
  {
    path: '01-overview/RESEARCH_SUMMARY_AND_NEXT_PLAN.md',
    eyebrow: '03 · SUMMARY & NEXT PLAN',
    title: '阶段总结与下一步研究计划',
    desc: '6 大已坐实结论、4 大悬而未决科学问题、P0–P2 可证伪验收门禁与双机算力排程。',
    accent: 'text-[#1D6B5C]',
  },
];

const FOLDER_LABELS: Record<string, string> = {
  '01-overview': '01 · 总览、台账与研究计划',
  '02-physics-and-data': '02 · 物理仿真与 3D 计量',
  '03-models-and-restoration': '03 · 核心深度模型与修复',
  '04-vlm-and-agents': '04 · VLM、Edge 与取证代理',
  '05-infra-and-deploy': '05 · 双机部署与基础设施',
  '06-artifacts': '06 · JSON 锁定件与图表索引',
  ppt: 'PPT · 1224 精修演示包',
};

export function DocsHubSection({
  initialDocPath = '01-overview/RESEARCH_SUMMARY_AND_NEXT_PLAN.md',
}: DocsHubSectionProps) {
  const [sidebarMode, setSidebarMode] = useState<'curated' | 'tree'>('tree');
  const [category, setCategory] = useState<DocCatalogEntry['category'] | 'all'>('all');
  const [query, setQuery] = useState<string>('');
  const [selectedPath, setSelectedPath] = useState<string>(initialDocPath);
  const [docContent, setDocContent] = useState<string>('');
  const [docSize, setDocSize] = useState<number>(0);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [diskFiles, setDiskFiles] = useState<DocsFileEntry[]>([]);
  const [expandedFolders, setExpandedFolders] = useState<Set<string>>(
    () =>
      new Set([
        '01-overview',
        '02-physics-and-data',
        '03-models-and-restoration',
        '03-models-and-restoration/core-tracks',
        '04-vlm-and-agents',
        'ppt',
        'ppt/1224',
      ]),
  );

  useEffect(() => {
    setSelectedPath(initialDocPath);
    // Auto-expand ancestor folders for deep-linked docs
    const parts = initialDocPath.split('/');
    if (parts.length > 1) {
      setExpandedFolders((prev) => {
        const next = new Set(prev);
        let prefix = '';
        for (let i = 0; i < parts.length - 1; i++) {
          prefix = prefix ? `${prefix}/${parts[i]}` : parts[i];
          next.add(prefix);
        }
        return next;
      });
    }
  }, [initialDocPath]);

  useEffect(() => {
    let active = true;
    fetch('/api/docs/list')
      .then((res) => (res.ok ? res.json() : null))
      .then((data: { files?: DocsFileEntry[] } | null) => {
        if (active && Array.isArray(data?.files)) {
          setDiskFiles(data.files);
        }
      })
      .catch(() => {
        // Non-blocking list refresh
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

  const filteredDiskFiles = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return diskFiles;
    const tokens = q.split(/\s+/).filter(Boolean);
    return diskFiles.filter((f) => {
      const meta = DOC_CATALOG.find((d) => d.path === f.path);
      const hay = `${f.path} ${meta?.title ?? ''} ${meta?.summary ?? ''}`.toLowerCase();
      return tokens.every((t) => hay.includes(t));
    });
  }, [diskFiles, query]);

  const docsTree = useMemo(() => buildDocsTree(filteredDiskFiles), [filteredDiskFiles]);

  const selectedMeta = useMemo(
    () => DOC_CATALOG.find((d) => d.path === selectedPath) ?? null,
    [selectedPath],
  );

  const parsedBlocks = useMemo(() => parseMarkdownBlocks(docContent), [docContent]);

  const toggleFolder = (folderPath: string) => {
    setExpandedFolders((prev) => {
      const next = new Set(prev);
      if (next.has(folderPath)) {
        next.delete(folderPath);
      } else {
        next.add(folderPath);
      }
      return next;
    });
  };

  const renderTreeNodes = (nodes: DocsTreeNode[], depth = 0) =>
    nodes.map((node) => {
      if (node.type === 'folder') {
        const isExpanded = query.trim().length > 0 || expandedFolders.has(node.path);
        const displayName = depth === 0 && FOLDER_LABELS[node.name] ? FOLDER_LABELS[node.name] : node.name;
        return (
          <div key={node.path}>
            <button
              type="button"
              onClick={() => toggleFolder(node.path)}
              style={{ paddingLeft: `${10 + depth * 14}px` }}
              className="flex w-full items-center justify-between gap-2 py-2 pr-3 text-left text-xs font-semibold text-[#1B2430] transition-colors hover:bg-[#F3EFE6]"
            >
              <span className="flex min-w-0 items-center gap-1.5">
                {isExpanded ? (
                  <ChevronDown className="h-3.5 w-3.5 shrink-0 text-[#5F6875]" />
                ) : (
                  <ChevronRight className="h-3.5 w-3.5 shrink-0 text-[#5F6875]" />
                )}
                {isExpanded ? (
                  <FolderOpen className="h-3.5 w-3.5 shrink-0 text-[#1D6B5C]" />
                ) : (
                  <Folder className="h-3.5 w-3.5 shrink-0 text-[#B36B16]" />
                )}
                <span className="truncate">{displayName}</span>
              </span>
              <span className="shrink-0 font-mono-tabular text-[10.5px] font-normal text-[#7A828E]">
                {node.totalFileCount} 篇
              </span>
            </button>
            {isExpanded && node.children && (
              <div className="border-l border-[#EAE4D8] ml-3.5">
                {renderTreeNodes(node.children, depth + 1)}
              </div>
            )}
          </div>
        );
      }

      const active = node.path === selectedPath;
      const meta = DOC_CATALOG.find((d) => d.path === node.path);
      return (
        <button
          key={node.path}
          type="button"
          onClick={() => setSelectedPath(node.path)}
          style={{ paddingLeft: `${14 + depth * 14}px` }}
          className={`flex w-full items-center justify-between gap-2 py-1.5 pr-3 text-left text-xs transition-colors ${
            active
              ? 'bg-[#E8F3F0] font-semibold text-[#1D6B5C]'
              : 'text-[#3E4652] hover:bg-[#FAF8F4] hover:text-[#1B2430]'
          }`}
        >
          <span className="flex min-w-0 items-center gap-1.5">
            <FileText
              className={`h-3.5 w-3.5 shrink-0 ${active ? 'text-[#1D6B5C]' : 'text-[#8E95A0]'}`}
            />
            <span className="truncate" title={meta ? `${meta.title} (${node.path})` : node.path}>
              {meta ? meta.title : node.name}
            </span>
          </span>
          {typeof node.size === 'number' && (
            <span className="shrink-0 font-mono-tabular text-[10px] text-[#8E95A0]">
              {formatByteSize(node.size)}
            </span>
          )}
        </button>
      );
    });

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

  const totalDocsCount = diskFiles.length || DOC_CATALOG.length;

  return (
    <div className="mx-auto max-w-[1380px] px-5 pb-20 pt-8 sm:px-8 lg:px-10">
      {/* Header */}
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-[#DDD6C8] pb-5">
        <div>
          <div className="font-mono-tabular text-xs tracking-[0.12em] text-[#1D6B5C] uppercase">
            docs/ Strict Hierarchical Tree · ≤ 10 Files Per Directory
          </div>
          <h1 className="mt-1 font-display text-2xl font-bold text-[#1B2430] sm:text-3xl">
            分层树状文档中心与深度研究整合
          </h1>
        </div>
        <div className="flex items-center gap-3 font-mono-tabular text-xs text-[#5F6875]">
          <FolderTree className="h-4 w-4 text-[#1D6B5C]" />
          <span>全库 7 大分支 · 单目录 ≤ 10 文件 · 共 {totalDocsCount} 份 Markdown 实时可读</span>
        </div>
      </div>

      {/* 3-Card Deep Synthesis Spotlight */}
      <section className="mt-5 grid grid-cols-1 gap-3 md:grid-cols-3">
        {FEATURED_SYNTHESIS_DOCS.map((item) => {
          const active = selectedPath === item.path;
          return (
            <button
              key={item.path}
              type="button"
              onClick={() => setSelectedPath(item.path)}
              className={`flex flex-col border p-4 text-left transition-colors ${
                active
                  ? 'border-[#1D6B5C] bg-[#E8F3F0]'
                  : 'border-[#DDD6C8] bg-white hover:border-[#1D6B5C]/60 hover:bg-[#FAF8F4]'
              }`}
            >
              <div className={`flex items-center gap-1.5 font-mono-tabular text-[11px] font-semibold ${item.accent}`}>
                <Compass className="h-3.5 w-3.5 shrink-0" />
                <span>{item.eyebrow}</span>
              </div>
              <div className="mt-1.5 font-display text-base font-bold text-[#1B2430]">
                {item.title}
              </div>
              <p className="mt-1 text-xs leading-relaxed text-[#525B68]">{item.desc}</p>
            </button>
          );
        })}
      </section>

      {/* View Mode, Category & Search Controls */}
      <div className="mt-5 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          {/* Tree vs Curated toggle */}
          <div className="flex items-center border border-[#DDD6C8] bg-white p-1">
            <button
              type="button"
              onClick={() => setSidebarMode('tree')}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-semibold transition-colors ${
                sidebarMode === 'tree'
                  ? 'bg-[#1B2430] text-white'
                  : 'text-[#4A5360] hover:bg-[#F3EFE6] hover:text-[#1B2430]'
              }`}
            >
              <Layers className="h-3.5 w-3.5" />
              <span>树状目录 ({totalDocsCount})</span>
            </button>
            <button
              type="button"
              onClick={() => setSidebarMode('curated')}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-semibold transition-colors ${
                sidebarMode === 'curated'
                  ? 'bg-[#1B2430] text-white'
                  : 'text-[#4A5360] hover:bg-[#F3EFE6] hover:text-[#1B2430]'
              }`}
            >
              <ListFilter className="h-3.5 w-3.5" />
              <span>精选专题 ({DOC_CATALOG.length})</span>
            </button>
          </div>

          {sidebarMode === 'curated' && (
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
          )}
        </div>

        <label className="relative flex w-full items-center sm:w-80">
          <Search className="pointer-events-none absolute left-3 h-4 w-4 text-[#7A828E]" />
          <input
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="检索路径或关键词：物理模拟 / YD-Net / real490…"
            className="w-full border border-[#DDD6C8] bg-white py-2 pl-9 pr-3 text-xs text-[#1B2430] outline-none placeholder:text-[#8E95A0] focus:border-[#1D6B5C]"
          />
        </label>
      </div>

      {/* Master-Detail Reader Grid */}
      <div className="mt-5 grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Left Sidebar: Interactive Tree OR Curated Cards */}
        <aside className="lg:col-span-4">
          {sidebarMode === 'tree' ? (
            <div className="border border-[#DDD6C8] bg-white">
              <div className="flex items-center justify-between border-b border-[#EAE4D8] bg-[#FAF8F4] px-3.5 py-2.5">
                <span className="font-mono-tabular text-[11px] font-semibold text-[#1D6B5C]">
                  docs/ 分层目录树
                </span>
                <span className="font-mono-tabular text-[10.5px] text-[#5F6875]">
                  命中 {filteredDiskFiles.length} 篇
                </span>
              </div>
              <div className="max-h-[720px] overflow-y-auto py-1.5">
                {docsTree.length === 0 ? (
                  <div className="p-6 text-center text-xs text-[#5F6875]">
                    {diskFiles.length === 0
                      ? '正在扫描 docs/ 目录树…'
                      : `未找到匹配“${query}”的文档。`}
                  </div>
                ) : (
                  renderTreeNodes(docsTree)
                )}
              </div>
            </div>
          ) : (
            <div className="max-h-[760px] space-y-2 overflow-y-auto pr-1">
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
            </div>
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
