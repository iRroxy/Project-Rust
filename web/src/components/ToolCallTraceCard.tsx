"use client";

import React, { useState } from "react";
import {
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Clock,
  Loader2,
  RotateCcw,
  Wrench,
  XCircle,
} from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { cn } from "@/lib/utils";
import type { ToolCallStatus, ToolCallTraceItem } from "@/types/api";

interface ToolCallTraceCardProps {
  toolCalls: ToolCallTraceItem[];
  steps?: number;
  isStreaming?: boolean;
}

function formatArguments(raw: string): string {
  const trimmed = raw.trim();
  if (!trimmed) return "{}";
  try {
    return JSON.stringify(JSON.parse(trimmed), null, 2);
  } catch {
    return raw;
  }
}

function statusMeta(status: ToolCallStatus): {
  label: string;
  badgeClass: string;
  icon: React.ReactNode;
} {
  switch (status) {
    case "running":
      return {
        label: "执行中",
        badgeClass: "border-sky-500/30 bg-sky-500/10 text-sky-700 dark:text-sky-300",
        icon: <Loader2 className="h-3 w-3 animate-spin" />,
      };
    case "retrying":
      return {
        label: "自愈重试",
        badgeClass: "border-amber-500/30 bg-amber-500/10 text-amber-700 dark:text-amber-300",
        icon: <RotateCcw className="h-3 w-3" />,
      };
    case "failed":
      return {
        label: "失败",
        badgeClass: "border-rose-500/30 bg-rose-500/10 text-rose-700 dark:text-rose-300",
        icon: <XCircle className="h-3 w-3" />,
      };
    case "succeeded":
      return {
        label: "成功",
        badgeClass:
          "border-emerald-500/30 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300",
        icon: <CheckCircle2 className="h-3 w-3" />,
      };
  }
}

export function ToolCallTraceCard({
  toolCalls,
  steps,
  isStreaming = false,
}: ToolCallTraceCardProps) {
  const [isOpen, setIsOpen] = useState(true);

  if (toolCalls.length === 0) return null;

  const hasRunning = isStreaming && toolCalls.some((item) => item.status === "running");
  const hasFailed = toolCalls.some((item) => item.status === "failed");
  const hasRetrying = toolCalls.some((item) => item.status === "retrying");
  const totalDurationMs = toolCalls.reduce((sum, item) => sum + (item.duration_ms ?? 0), 0);

  const summaryStatus = hasRunning
    ? {
        label: "执行中",
        cls: "border-sky-500/30 bg-sky-500/10 text-sky-700 dark:text-sky-300",
        icon: <Loader2 className="h-3 w-3 animate-spin" />,
      }
    : hasFailed
      ? {
          label: "调用失败",
          cls: "border-rose-500/30 bg-rose-500/10 text-rose-700 dark:text-rose-300",
          icon: <XCircle className="h-3 w-3" />,
        }
      : hasRetrying
        ? {
            label: "含自愈重试",
            cls: "border-amber-500/30 bg-amber-500/10 text-amber-700 dark:text-amber-300",
            icon: <RotateCcw className="h-3 w-3" />,
          }
        : {
            label: "已完成",
            cls: "border-emerald-500/30 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300",
            icon: <CheckCircle2 className="h-3 w-3" />,
          };

  return (
    <div
      data-testid="tool-call-trace-card"
      className="mb-3 overflow-hidden rounded-lg border border-border/80 bg-muted/25 text-xs"
    >
      <button
        type="button"
        aria-expanded={isOpen}
        onClick={() => setIsOpen((prev) => !prev)}
        className="flex w-full items-center justify-between gap-2 px-3 py-2 text-left transition-colors hover:bg-muted/50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
      >
        <div className="flex min-w-0 items-center gap-2">
          <Wrench className="h-3.5 w-3.5 shrink-0 text-primary" />
          <span className="font-semibold text-foreground">工具调用轨迹</span>
          <span className="font-mono text-[11px] text-muted-foreground">
            {toolCalls.length} 次调用
            {steps != null ? ` · ${steps} 步` : ""}
            {totalDurationMs > 0 ? ` · ${totalDurationMs} ms` : ""}
          </span>
        </div>

        <div className="flex shrink-0 items-center gap-2">
          <Badge
            variant="outline"
            className={cn("gap-1 px-1.5 py-0 text-[10px] font-medium", summaryStatus.cls)}
          >
            {summaryStatus.icon}
            <span>{summaryStatus.label}</span>
          </Badge>
          {isOpen ? (
            <ChevronDown className="h-3.5 w-3.5 text-muted-foreground" />
          ) : (
            <ChevronRight className="h-3.5 w-3.5 text-muted-foreground" />
          )}
        </div>
      </button>

      {isOpen && (
        <div className="space-y-2 border-t border-border/60 bg-background/60 p-2.5">
          {toolCalls.map((item) => {
            const meta = statusMeta(item.status);
            return (
              <div
                key={`${item.step}-${item.call_id}`}
                data-testid="tool-call-trace-item"
                className="rounded-md border border-border/70 bg-card p-2.5 shadow-2xs"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex min-w-0 items-center gap-1.5">
                    <Badge variant="secondary" className="px-1.5 py-0 font-mono text-[10px]">
                      Step {item.step}
                    </Badge>
                    <code className="truncate font-mono text-[11px] font-semibold text-foreground">
                      {item.tool_name}
                    </code>
                  </div>

                  <div className="flex items-center gap-1.5">
                    {item.duration_ms != null && (
                      <span className="inline-flex items-center gap-0.5 font-mono text-[10px] text-muted-foreground">
                        <Clock className="h-2.5 w-2.5" />
                        {item.duration_ms} ms
                      </span>
                    )}
                    <Badge
                      variant="outline"
                      className={cn("gap-1 px-1.5 py-0 text-[10px]", meta.badgeClass)}
                    >
                      {meta.icon}
                      <span>{meta.label}</span>
                    </Badge>
                  </div>
                </div>

                <div className="mt-2 space-y-1.5">
                  <div>
                    <div className="mb-0.5 text-[10px] font-medium text-muted-foreground">
                      入参 (Arguments)
                    </div>
                    <pre className="max-h-28 overflow-auto rounded bg-muted/60 px-2 py-1.5 font-mono text-[11px] text-foreground/90">
                      {formatArguments(item.arguments_raw)}
                    </pre>
                  </div>

                  {item.output_preview && (
                    <div>
                      <div className="mb-0.5 text-[10px] font-medium text-muted-foreground">
                        {item.status === "retrying" || item.status === "failed"
                          ? "错误反馈 (Feedback)"
                          : "结果摘要 (Output Preview)"}
                      </div>
                      <pre
                        className={cn(
                          "max-h-32 overflow-auto whitespace-pre-wrap break-words rounded px-2 py-1.5 font-mono text-[11px]",
                          item.status === "retrying"
                            ? "bg-amber-500/10 text-amber-900 dark:text-amber-200"
                            : item.status === "failed"
                              ? "bg-rose-500/10 text-rose-900 dark:text-rose-200"
                              : "bg-muted/40 text-muted-foreground"
                        )}
                      >
                        {item.output_preview}
                      </pre>
                    </div>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
