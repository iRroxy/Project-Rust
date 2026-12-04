import { useCallback, useLayoutEffect, useMemo, useRef } from "react";
import { defaultRangeExtractor, useVirtualizer } from "@tanstack/react-virtual";
import { AlertCircle, Bot } from "lucide-react";
import { AgentRunPanel } from "@/components/AgentRunPanel";
import { TechReportCard } from "@/components/TechReportCard";
import type { useAgentRuns } from "@/lib/useAgentRuns";
import type { Message, TechReport } from "@/types/api";
import { MessageItem, type OpenCitation } from "./MessageItem";
import type { MessageDraft } from "./messageDraft";

const VIRTUAL_MESSAGE_THRESHOLD = 32;
const SCROLL_END_THRESHOLD = 80;
const SCROLL_KEYS = new Set(["ArrowUp", "ArrowDown", "PageUp", "PageDown", "Home", "End", " "]);

interface MessageListProps {
  messages: Message[];
  draft?: MessageDraft;
  errorMsg: string | null;
  report: TechReport | null;
  agentRuns: ReturnType<typeof useAgentRuns>;
  activeCitation: { messageId: string; activeIndex: number } | null;
  openCitationDrawer: OpenCitation;
}

type ThreadRow =
  | { kind: "message"; key: string; message: Message }
  | { kind: "error" | "empty" | "agent" | "report"; key: string };

export function MessageList({
  messages, draft, errorMsg, report, agentRuns, activeCitation, openCitationDrawer,
}: MessageListProps) {
  "use no memo";

  const viewport = useRef<HTMLDivElement>(null);
  const content = useRef<HTMLDivElement>(null);
  const followLatest = useRef(true);
  const rows = useMemo(() => {
    const result: ThreadRow[] = [];
    if (errorMsg) result.push({ kind: "error", key: "error" });
    for (const message of messages) {
      result.push({ kind: "message", key: message.id, message });
    }
    if (messages.length === 0 && !report && !agentRuns.run) {
      result.push({ kind: "empty", key: "empty" });
    }
    if (agentRuns.run) result.push({ kind: "agent", key: "agent" });
    if (report) result.push({ kind: "report", key: "report" });
    return result;
  }, [messages, errorMsg, report, agentRuns.run]);

  const virtualized = messages.length >= VIRTUAL_MESSAGE_THRESHOLD;
  const activeCitationRow = activeCitation
    ? rows.findIndex((row) => row.key === activeCitation.messageId)
    : -1;
  const getItemKey = useCallback((index: number) => rows[index].key, [rows]);
  const rangeExtractor: NonNullable<Parameters<typeof useVirtualizer>[0]["rangeExtractor"]> =
    useCallback((range) => {
      const visible = defaultRangeExtractor(range);
      // Keep the drawer trigger mounted so closing the drawer can restore focus.
      if (activeCitationRow < 0 || visible.includes(activeCitationRow)) return visible;
      return [...visible, activeCitationRow].sort((a, b) => a - b);
    }, [activeCitationRow]);
  // The virtualizer owns mutable measurements. This component opts out of compiler memoization.
  // eslint-disable-next-line react-hooks/incompatible-library
  const virtualizer = useVirtualizer({
    count: rows.length,
    enabled: virtualized,
    getScrollElement: () => viewport.current,
    getItemKey,
    rangeExtractor,
    estimateSize: () => 80,
    anchorTo: "end",
    followOnAppend: true,
    scrollEndThreshold: SCROLL_END_THRESHOLD,
    gap: 16,
    paddingStart: 24,
    paddingEnd: 24,
    overscan: 6,
  });

  useLayoutEffect(() => {
    const scroll = viewport.current;
    if (!scroll || !followLatest.current) return;
    if (virtualized) {
      virtualizer.scrollToEnd();
    } else {
      scroll.scrollTop = scroll.scrollHeight;
    }
  }, [rows.length, virtualized, virtualizer]);

  useLayoutEffect(() => {
    const scroll = viewport.current;
    const thread = content.current;
    if (virtualized || !scroll || !thread) return;
    // The live message subscribes directly to its draft, so text growth can
    // change the measured height without rerendering the surrounding thread.
    const observer = new ResizeObserver(() => {
      if (followLatest.current) scroll.scrollTop = scroll.scrollHeight;
    });
    observer.observe(thread);
    return () => observer.disconnect();
  }, [virtualized]);

  function renderRow(row: ThreadRow) {
    switch (row.kind) {
      case "message":
        return (
          <MessageItem
            msg={row.message}
            draft={draft?.messageId === row.key ? draft : undefined}
            activeDrawerIndex={activeCitation?.messageId === row.key ? activeCitation.activeIndex : null}
            openCitationDrawer={openCitationDrawer}
          />
        );
      case "error":
        return (
          <div
            role="alert"
            className="flex items-center gap-2 rounded-lg border border-destructive/20 bg-destructive/10 p-3 text-xs text-destructive"
          >
            <AlertCircle className="h-4 w-4 shrink-0" />
            <span>{errorMsg}</span>
          </div>
        );
      case "empty":
        return (
          <div className="flex flex-col items-center justify-center py-20 text-center">
            <Bot className="mb-3 h-10 w-10 text-muted-foreground/40" />
            <h3 className="text-sm font-semibold text-foreground">
              欢迎使用 Rust + Next.js 全栈 AI 工作台
            </h3>
            <p className="mt-1 max-w-md text-xs text-muted-foreground">
              支持毫秒级 SSE Token 流式打字机输出、混合检索（pgvector + BM25 + RRF）与可点击引用溯源抽屉，以及强类型 JSON Schema 结构化卡片分析。
            </p>
          </div>
        );
      case "agent":
        return agentRuns.run && (
          <AgentRunPanel run={agentRuns.run} onDecision={agentRuns.decide} onRefresh={agentRuns.refresh} />
        );
      case "report":
        return report && (
          <div className="mx-auto max-w-2xl">
            <TechReportCard report={report} />
          </div>
        );
    }
  }

  return (
    <div
      className="flex-1 overflow-y-auto px-4 sm:px-6"
      ref={viewport}
      aria-label="消息列表"
      tabIndex={0}
      onWheel={virtualized ? virtualizer.cancelScroll : undefined}
      onTouchStart={virtualized ? virtualizer.cancelScroll : undefined}
      onKeyDown={(event) => {
        if (virtualized && event.target === event.currentTarget && SCROLL_KEYS.has(event.key)) {
          virtualizer.cancelScroll();
        }
      }}
      onScroll={(event) => {
        const { scrollHeight, scrollTop, clientHeight } = event.currentTarget;
        followLatest.current = scrollHeight - scrollTop - clientHeight <= SCROLL_END_THRESHOLD;
      }}
    >
      {virtualized ? (
        <div className="relative mx-auto max-w-3xl" style={{ height: virtualizer.getTotalSize() }}>
          {virtualizer.getVirtualItems().map((item) => (
            <div
              className="absolute inset-x-0 top-0"
              key={item.key}
              data-index={item.index}
              ref={virtualizer.measureElement}
              style={{ transform: "translateY(" + item.start + "px)" }}
            >
              {renderRow(rows[item.index])}
            </div>
          ))}
        </div>
      ) : (
        <div className="mx-auto flex max-w-3xl flex-col gap-4 py-4 sm:py-6" ref={content}>
          {rows.map((row) => <div key={row.key}>{renderRow(row)}</div>)}
        </div>
      )}
    </div>
  );
}
