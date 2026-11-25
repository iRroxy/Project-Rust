"use client";

import React, { useMemo, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { Check, Copy } from "lucide-react";
import { Button } from "./ui/button";
import { cn } from "@/lib/utils";
import type { CitationMeta } from "@/types/api";

interface MarkdownMessageProps {
  content: string;
  citations?: CitationMeta[];
  activeCitationIndex?: number | null;
  onSelectCitation?: (citation: CitationMeta, triggerEl?: HTMLElement | null) => void;
}

function safeUrlTransform(url: string): string {
  const trimmed = url.trim();
  if (/^(https?:|mailto:|#)/i.test(trimmed)) {
    return trimmed;
  }
  return "";
}

/**
 * Rewrites inline `[^N]` citation markers into internal `#cite-N` markdown links
 * outside fenced code blocks and inline code spans, only for indices present in `validIndices`.
 */
function injectCitationLinks(markdown: string, validIndices: Set<number>): string {
  if (validIndices.size === 0 || !markdown.includes("[^")) {
    return markdown;
  }

  const lines = markdown.split("\n");
  let inFence = false;
  let fenceChar = "";
  let fenceLen = 0;

  const replaceOutsideInlineCode = (line: string): string => {
    let out = "";
    let i = 0;

    while (i < line.length) {
      if (line[i] === "`") {
        let tickCount = 0;
        while (i + tickCount < line.length && line[i + tickCount] === "`") {
          tickCount += 1;
        }
        const delimiter = "`".repeat(tickCount);
        const closeIdx = line.indexOf(delimiter, i + tickCount);
        if (closeIdx !== -1) {
          out += line.slice(i, closeIdx + tickCount);
          i = closeIdx + tickCount;
          continue;
        }
        out += delimiter;
        i += tickCount;
        continue;
      }

      const nextTick = line.indexOf("`", i);
      const segment = nextTick === -1 ? line.slice(i) : line.slice(i, nextTick);
      out += segment.replace(/\[\^(\d+)\]/g, (full, digits: string) => {
        const num = Number.parseInt(digits, 10);
        if (Number.isInteger(num) && validIndices.has(num)) {
          return `[${num}](#cite-${num})`;
        }
        return full;
      });

      if (nextTick === -1) break;
      i = nextTick;
    }

    return out;
  };

  const processed = lines.map((line) => {
    const fenceMatch = /^\s*(`{3,}|~{3,})/.exec(line);
    if (fenceMatch) {
      const marker = fenceMatch[1];
      if (!inFence) {
        inFence = true;
        fenceChar = marker[0];
        fenceLen = marker.length;
      } else if (marker[0] === fenceChar && marker.length >= fenceLen) {
        inFence = false;
        fenceChar = "";
        fenceLen = 0;
      }
      return line;
    }

    if (inFence) {
      return line;
    }
    return replaceOutsideInlineCode(line);
  });

  return processed.join("\n");
}

export function MarkdownMessage({
  content,
  citations,
  activeCitationIndex,
  onSelectCitation,
}: MarkdownMessageProps) {
  const citationMap = useMemo(() => {
    const map = new Map<number, CitationMeta>();
    if (citations) {
      for (const item of citations) {
        map.set(item.index, item);
      }
    }
    return map;
  }, [citations]);

  const renderedContent = useMemo(() => {
    if (citationMap.size === 0) return content;
    return injectCitationLinks(content, new Set(citationMap.keys()));
  }, [content, citationMap]);

  return (
    <div className="max-w-none space-y-2 break-words leading-relaxed">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        disallowedElements={["img"]}
        urlTransform={safeUrlTransform}
        components={{
          pre({ children }) {
            return <>{children}</>;
          },
          a({ href, children }) {
            if (href?.startsWith("#cite-")) {
              const idx = Number.parseInt(href.slice(6), 10);
              const citation = Number.isInteger(idx) ? citationMap.get(idx) : undefined;
              if (citation) {
                const isSelected = activeCitationIndex === citation.index;
                return (
                  <button
                    type="button"
                    onClick={(e) => onSelectCitation?.(citation, e.currentTarget)}
                    title={`${citation.title}${
                      citation.line_start != null && citation.line_end != null
                        ? ` (L${citation.line_start}-${citation.line_end})`
                        : ""
                    }`}
                    aria-label={`查看引用 [${citation.index}]: ${citation.title}`}
                    className={cn(
                      "mx-0.5 inline-flex h-[18px] min-w-[18px] -translate-y-[1px] items-center justify-center rounded-full border px-1 align-middle font-mono text-[10px] font-semibold leading-none transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
                      isSelected
                        ? "border-primary bg-primary text-primary-foreground shadow-xs"
                        : "border-primary/30 bg-primary/10 text-primary hover:border-primary hover:bg-primary hover:text-primary-foreground"
                    )}
                  >
                    {citation.index}
                  </button>
                );
              }
            }

            return (
              <a
                href={href}
                target="_blank"
                rel="noopener noreferrer"
                className="text-primary underline underline-offset-2 hover:opacity-80"
              >
                {children}
              </a>
            );
          },
          code({ node: _node, className, children, ...props }) {
            void _node;
            const match = /language-([^\s]+)/.exec(className || "");
            const text = String(children).replace(/\n$/, "");
            const isInline = !match && !text.includes("\n");

            if (isInline) {
              return (
                <code
                  className="rounded bg-muted px-1.5 py-0.5 font-mono text-xs font-semibold"
                  {...props}
                >
                  {children}
                </code>
              );
            }

            return <CodeBlock language={match?.[1] || "text"} value={text} />;
          },
          table({ children }) {
            return (
              <div className="my-3 overflow-x-auto rounded-md border">
                <table className="w-full text-left text-xs">{children}</table>
              </div>
            );
          },
          th({ children }) {
            return <th className="border-b bg-muted/60 p-2 font-medium">{children}</th>;
          },
          td({ children }) {
            return <td className="border-b p-2 last:border-b-0">{children}</td>;
          },
        }}
      >
        {renderedContent}
      </ReactMarkdown>
    </div>
  );
}

function CodeBlock({ language, value }: { language: string; value: string }) {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(value);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      // fallback
    }
  };

  return (
    <div className="group relative my-3 overflow-hidden rounded-lg border bg-zinc-950 text-zinc-100 dark:bg-zinc-900">
      <div className="flex items-center justify-between border-b border-zinc-800 bg-zinc-900/80 px-3 py-1.5 text-xs text-zinc-400">
        <span className="font-mono uppercase">{language}</span>
        <Button
          variant="ghost"
          size="sm"
          onClick={handleCopy}
          className="h-6 gap-1 px-2 text-xs text-zinc-400 hover:bg-zinc-800 hover:text-zinc-100"
        >
          {copied ? (
            <>
              <Check className="h-3 w-3 text-emerald-400" />
              <span>Copied</span>
            </>
          ) : (
            <>
              <Copy className="h-3 w-3" />
              <span>Copy</span>
            </>
          )}
        </Button>
      </div>
      <div className="overflow-x-auto p-3 font-mono text-xs leading-5">
        <pre>{value}</pre>
      </div>
    </div>
  );
}
