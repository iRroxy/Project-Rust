"use client";

import React, { useEffect, useRef, useState } from "react";
import {
  BookOpen,
  Check,
  ChevronLeft,
  ChevronRight,
  Copy,
  FileCode2,
  FileText,
  Hash,
  Layers,
  Sparkles,
  X,
} from "lucide-react";
import { Badge } from "./ui/badge";
import { Button } from "./ui/button";
import { Separator } from "./ui/separator";
import { cn } from "@/lib/utils";
import type { CitationMeta, RagRetrievalMeta } from "@/types/api";

interface CitationDrawerProps {
  open: boolean;
  citations: CitationMeta[];
  activeIndex: number;
  retrievalMeta?: RagRetrievalMeta;
  onSelectIndex: (index: number) => void;
  onClose: () => void;
}

function formatScorePercent(score: number): string {
  const clamped = Math.max(0, Math.min(1, score));
  return `${(clamped * 100).toFixed(1)}%`;
}

export function CitationDrawer({
  open,
  citations,
  activeIndex,
  retrievalMeta,
  onSelectIndex,
  onClose,
}: CitationDrawerProps) {
  const dialogRef = useRef<HTMLDivElement>(null);
  const headingRef = useRef<HTMLHeadingElement>(null);
  const [copiedPath, setCopiedPath] = useState(false);
  const [copiedContent, setCopiedContent] = useState(false);

  const currentPos = citations.findIndex((c) => c.index === activeIndex);
  const citation = currentPos >= 0 ? citations[currentPos] : citations[0];

  // Move initial focus to drawer heading on open and handle Escape + Tab focus trap
  useEffect(() => {
    if (!open) return;

    headingRef.current?.focus();

    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        onClose();
        return;
      }

      if (e.key === "Tab" && dialogRef.current) {
        const focusable = dialogRef.current.querySelectorAll<HTMLElement>(
          'button:not([disabled]), [href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])'
        );
        if (focusable.length === 0) return;

        const first = focusable[0];
        const last = focusable[focusable.length - 1];
        if (e.shiftKey) {
          if (document.activeElement === first || document.activeElement === headingRef.current) {
            e.preventDefault();
            last.focus();
          }
        } else if (document.activeElement === last) {
          e.preventDefault();
          first.focus();
        }
      }
    };

    document.addEventListener("keydown", handleKeyDown);
    return () => document.removeEventListener("keydown", handleKeyDown);
  }, [open, onClose]);

  if (!open || !citation) {
    return null;
  }

  const isDualChannel =
    citation.vector_score !== undefined && citation.keyword_score !== undefined;
  const hasPrev = currentPos > 0;
  const hasNext = currentPos >= 0 && currentPos < citations.length - 1;
  const showLineNumbers = Boolean(citation.line_start != null || citation.language);
  const startLineNumber = citation.line_start ?? 1;
  const contentLines = citation.content.split("\n");

  const handleCopyPath = async () => {
    try {
      await navigator.clipboard.writeText(citation.file_path);
      setCopiedPath(true);
      setTimeout(() => setCopiedPath(false), 1800);
    } catch {
      // clipboard unavailable
    }
  };

  const handleCopyContent = async () => {
    try {
      await navigator.clipboard.writeText(citation.content);
      setCopiedContent(true);
      setTimeout(() => setCopiedContent(false), 1800);
    } catch {
      // clipboard unavailable
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-end justify-end sm:items-stretch">
      {/* Blocking modal backdrop (30% black) */}
      <div
        aria-hidden="true"
        onClick={onClose}
        className="fixed inset-0 bg-black/30 backdrop-blur-[1px] transition-opacity"
      />

      {/* Slide-over right drawer on desktop, bottom sheet on mobile (<600px) */}
      <div
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby="citation-drawer-title"
        className="relative z-10 flex max-h-[85vh] w-full flex-col overflow-hidden rounded-t-2xl border bg-background text-foreground shadow-2xl overscroll-contain sm:h-full sm:max-h-none sm:max-w-lg sm:rounded-none sm:border-l sm:border-t-0"
      >
        {/* Header */}
        <div className="flex items-start justify-between gap-3 border-b bg-muted/30 px-4 py-3.5">
          <div className="min-w-0 flex-1">
            <div className="flex flex-wrap items-center gap-1.5">
              <Badge
                variant="default"
                className="h-5 rounded-md px-1.5 font-mono text-[11px] font-semibold"
              >
                [^{citation.index}]
              </Badge>
              <span className="text-[11px] font-medium text-muted-foreground">
                原文引用溯源
              </span>
              {isDualChannel && (
                <Badge
                  variant="secondary"
                  className="h-5 gap-1 bg-emerald-500/15 px-1.5 text-[10px] font-medium text-emerald-700 dark:text-emerald-300"
                >
                  <Sparkles className="h-2.5 w-2.5" />
                  <span>双路召回共识</span>
                </Badge>
              )}
              {citation.truncated && (
                <Badge
                  variant="outline"
                  className="h-5 border-amber-500/40 px-1.5 text-[10px] text-amber-600 dark:text-amber-400"
                >
                  Token 预算截断
                </Badge>
              )}
            </div>
            <h2
              id="citation-drawer-title"
              ref={headingRef}
              tabIndex={-1}
              className="mt-1.5 break-words text-sm font-semibold leading-snug text-foreground outline-none"
            >
              {citation.title}
            </h2>
          </div>

          <div className="flex shrink-0 items-center gap-1">
            {citations.length > 1 && (
              <div className="mr-1 flex items-center gap-0.5 rounded-md border bg-background p-0.5">
                <Button
                  type="button"
                  size="icon"
                  variant="ghost"
                  disabled={!hasPrev}
                  aria-label="上一条引用"
                  className="h-6 w-6"
                  onClick={() => hasPrev && onSelectIndex(citations[currentPos - 1].index)}
                >
                  <ChevronLeft className="h-3.5 w-3.5" />
                </Button>
                <span className="px-1 font-mono text-[11px] text-muted-foreground">
                  {currentPos + 1}/{citations.length}
                </span>
                <Button
                  type="button"
                  size="icon"
                  variant="ghost"
                  disabled={!hasNext}
                  aria-label="下一条引用"
                  className="h-6 w-6"
                  onClick={() => hasNext && onSelectIndex(citations[currentPos + 1].index)}
                >
                  <ChevronRight className="h-3.5 w-3.5" />
                </Button>
              </div>
            )}
            <Button
              type="button"
              size="icon"
              variant="ghost"
              aria-label="关闭溯源抽屉"
              className="h-7 w-7 text-muted-foreground hover:text-foreground"
              onClick={onClose}
            >
              <X className="h-4 w-4" />
            </Button>
          </div>
        </div>

        {/* Scrollable Body */}
        <div className="flex-1 space-y-4 overflow-y-auto p-4 overscroll-contain">
          {/* File Provenance */}
          <section className="rounded-lg border bg-card p-3">
            <div className="flex items-center justify-between gap-2">
              <div className="flex min-w-0 items-center gap-1.5 text-xs font-medium text-foreground">
                {citation.language ? (
                  <FileCode2 className="h-3.5 w-3.5 shrink-0 text-primary" />
                ) : (
                  <FileText className="h-3.5 w-3.5 shrink-0 text-primary" />
                )}
                <span className="truncate font-mono text-[11px]" title={citation.file_path}>
                  {citation.file_path}
                </span>
              </div>
              <Button
                type="button"
                size="sm"
                variant="ghost"
                className="h-6 shrink-0 gap-1 px-2 text-[11px] text-muted-foreground"
                onClick={handleCopyPath}
              >
                {copiedPath ? (
                  <>
                    <Check className="h-3 w-3 text-emerald-500" />
                    <span>已复制</span>
                  </>
                ) : (
                  <>
                    <Copy className="h-3 w-3" />
                    <span>路径</span>
                  </>
                )}
              </Button>
            </div>

            <div className="mt-2 flex flex-wrap items-center gap-1.5 text-[11px] text-muted-foreground">
              <Badge variant="outline" className="gap-1 font-mono text-[10px]">
                <Hash className="h-2.5 w-2.5" />
                Chunk #{citation.chunk_index}
              </Badge>
              {citation.line_start != null && citation.line_end != null && (
                <Badge variant="secondary" className="font-mono text-[10px]">
                  Lines {citation.line_start}–{citation.line_end}
                </Badge>
              )}
              {citation.language && (
                <Badge variant="outline" className="font-mono text-[10px] uppercase">
                  {citation.language}
                </Badge>
              )}
              <span className="ml-auto font-mono text-[10px] opacity-70" title={citation.chunk_id}>
                ID: {citation.chunk_id.slice(0, 12)}
              </span>
            </div>
          </section>

          {/* Relevance Scores Breakdown */}
          <section className="rounded-lg border bg-card p-3">
            <div className="mb-2.5 flex items-center justify-between">
              <div className="flex items-center gap-1.5 text-xs font-semibold text-foreground">
                <Layers className="h-3.5 w-3.5 text-primary" />
                <span>混合检索与 RRF 重排得分</span>
              </div>
              {retrievalMeta && (
                <span className="font-mono text-[10px] text-muted-foreground">
                  耗时 {retrievalMeta.retrieval_time_ms.toFixed(1)} ms
                </span>
              )}
            </div>

            <div className="grid grid-cols-3 gap-2">
              <div className="rounded-md border bg-muted/30 p-2">
                <div className="text-[10px] text-muted-foreground">RRF 融合分</div>
                <div className="mt-0.5 font-mono text-sm font-semibold text-primary">
                  {citation.rrf_score.toFixed(4)}
                </div>
              </div>

              <div className="rounded-md border bg-muted/30 p-2">
                <div className="text-[10px] text-muted-foreground">向量余弦相似度</div>
                <div className="mt-0.5 font-mono text-sm font-semibold text-foreground">
                  {citation.vector_score !== undefined
                    ? formatScorePercent(citation.vector_score)
                    : "—"}
                </div>
                {citation.vector_score !== undefined && (
                  <div className="mt-1 h-1 w-full overflow-hidden rounded-full bg-muted">
                    <div
                      className="h-full rounded-full bg-primary transition-all"
                      style={{
                        width: `${Math.max(4, Math.min(100, citation.vector_score * 100))}%`,
                      }}
                    />
                  </div>
                )}
              </div>

              <div className="rounded-md border bg-muted/30 p-2">
                <div className="text-[10px] text-muted-foreground">BM25 关键词分</div>
                <div className="mt-0.5 font-mono text-sm font-semibold text-foreground">
                  {citation.keyword_score !== undefined
                    ? citation.keyword_score.toFixed(4)
                    : "—"}
                </div>
              </div>
            </div>

            {retrievalMeta && (
              <div className="mt-2.5 flex flex-wrap items-center gap-x-3 gap-y-1 text-[10px] text-muted-foreground">
                <span>向量候选：{retrievalMeta.vector_candidates}</span>
                <span>全文候选：{retrievalMeta.keyword_candidates}</span>
                <span>
                  上下文预算：{retrievalMeta.total_context_tokens} /{" "}
                  {retrievalMeta.available_context_budget} tokens
                </span>
              </div>
            )}
          </section>

          {/* Raw Source Content */}
          <section className="overflow-hidden rounded-lg border bg-card">
            <div className="flex items-center justify-between border-b bg-muted/40 px-3 py-2">
              <div className="flex items-center gap-1.5 text-xs font-semibold text-foreground">
                <BookOpen className="h-3.5 w-3.5 text-primary" />
                <span>原始段落内容</span>
              </div>
              <Button
                type="button"
                size="sm"
                variant="ghost"
                className="h-6 gap-1 px-2 text-[11px] text-muted-foreground"
                onClick={handleCopyContent}
              >
                {copiedContent ? (
                  <>
                    <Check className="h-3 w-3 text-emerald-500" />
                    <span>已复制</span>
                  </>
                ) : (
                  <>
                    <Copy className="h-3 w-3" />
                    <span>复制原文</span>
                  </>
                )}
              </Button>
            </div>

            {showLineNumbers ? (
              <div className="overflow-x-auto bg-zinc-950 p-3 font-mono text-[11px] leading-5 text-zinc-100 dark:bg-zinc-900">
                <table className="w-full border-collapse">
                  <tbody>
                    {contentLines.map((line, i) => (
                      <tr key={i} className="hover:bg-zinc-800/50">
                        <td className="select-none pr-3 text-right align-top text-zinc-500">
                          {startLineNumber + i}
                        </td>
                        <td className="whitespace-pre-wrap break-words">{line || " "}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <div className="whitespace-pre-wrap break-words p-3.5 text-xs leading-relaxed text-foreground">
                {citation.content}
              </div>
            )}
          </section>
        </div>

        {/* Footer Quick-Switch List for Multi-Citation Answers */}
        {citations.length > 1 && (
          <>
            <Separator />
            <div className="bg-muted/20 px-4 py-2.5">
              <div className="mb-1.5 text-[10px] font-medium text-muted-foreground">
                本条回答的全部引用来源（共 {citations.length} 条）
              </div>
              <div className="flex flex-wrap gap-1.5">
                {citations.map((item) => {
                  const isSelected = item.index === citation.index;
                  const shortName =
                    item.file_path.split("/").pop() || item.file_path;
                  return (
                    <button
                      key={item.chunk_id + "-" + item.index}
                      type="button"
                      onClick={() => onSelectIndex(item.index)}
                      className={cn(
                        "inline-flex max-w-[180px] items-center gap-1 rounded-md border px-2 py-1 text-[11px] transition-colors",
                        isSelected
                          ? "border-primary bg-primary text-primary-foreground font-medium"
                          : "bg-background text-muted-foreground hover:border-primary/40 hover:text-foreground"
                      )}
                    >
                      <span className="font-mono text-[10px]">[{item.index}]</span>
                      <span className="truncate">{shortName}</span>
                    </button>
                  );
                })}
              </div>
            </div>
          </>
        )}
      </div>
    </div>
  );
}
