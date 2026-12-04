import { memo, useSyncExternalStore } from "react";
import { BookOpen, Bot, User } from "lucide-react";
import { MarkdownMessage } from "@/components/MarkdownMessage";
import { ToolCallTraceCard } from "@/components/ToolCallTraceCard";
import { cn } from "@/lib/utils";
import type { CitationMeta, Message } from "@/types/api";
import type { MessageDraft } from "./messageDraft";

export type OpenCitation = (message: Message, citation: CitationMeta, trigger?: HTMLElement | null) => void;

const emptySnapshot = () => "";
const subscribeToNothing = () => () => {};

export const MessageItem = memo(function MessageItem({
  msg, draft, activeDrawerIndex, openCitationDrawer,
}: {
  msg: Message;
  draft?: MessageDraft;
  activeDrawerIndex: number | null;
  openCitationDrawer: OpenCitation;
}) {
  const isUser = msg.role === "user";
  const isStreaming = draft !== undefined;
  const draftText = useSyncExternalStore(
    draft?.subscribe ?? subscribeToNothing,
    draft?.getSnapshot ?? emptySnapshot,
    emptySnapshot,
  );
  const citations = msg.citations ?? [];
  const referencedSet = new Set(msg.referenced_citations ?? []);

  return (
    <div
      className={`flex gap-3 ${isUser ? "justify-end" : "justify-start"}`}
    >
      {!isUser && (
        <div className="flex h-7 w-7 shrink-0 select-none items-center justify-center rounded-full bg-primary/10 text-primary">
          <Bot className="h-4 w-4" />
        </div>
      )}
      <div
        className={`rounded-xl px-3.5 py-2.5 text-xs ${
          isUser
            ? "max-w-[80%] bg-primary text-primary-foreground"
            : "max-w-[85%] border bg-card text-card-foreground shadow-xs"
        }`}
      >
        {isUser ? (
          <div className="whitespace-pre-wrap">{msg.content}</div>
        ) : (
          <>
            {msg.tool_calls && msg.tool_calls.length > 0 && (
              <ToolCallTraceCard
                toolCalls={msg.tool_calls}
                steps={msg.agent_steps}
                isStreaming={isStreaming}
              />
            )}

            <MarkdownMessage
              content={draftText || msg.content || (isStreaming ? "▍" : "")}
              citations={citations}
              activeCitationIndex={activeDrawerIndex}
              onSelectCitation={(citation, triggerEl) =>
                openCitationDrawer(msg, citation, triggerEl)
              }
            />

            {citations.length > 0 && (
              <div className="mt-3 border-t pt-2.5">
                <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2 text-[10px] text-muted-foreground">
                  <span className="inline-flex items-center gap-1 font-medium text-foreground/80">
                    <BookOpen className="h-3 w-3 text-primary" />
                    引用来源（点击角标或卡片查看原文）
                  </span>
                  {msg.retrieval_meta && (
                    <span className="font-mono">
                      {msg.retrieval_meta.retrieval_time_ms.toFixed(1)} ms ·{" "}
                      {msg.retrieval_meta.total_context_tokens} tokens
                    </span>
                  )}
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {citations.map((citation) => {
                    const isCitedInBody = referencedSet.has(citation.index);
                    const isDrawerActive = activeDrawerIndex === citation.index;
                    const shortName =
                      citation.file_path.split("/").pop() || citation.file_path;
                    return (
                      <button
                        key={`${citation.chunk_id}-${citation.index}`}
                        type="button"
                        onClick={(e) =>
                          openCitationDrawer(msg, citation, e.currentTarget)
                        }
                        className={cn(
                          "inline-flex max-w-[240px] items-center gap-1.5 rounded-md border px-2 py-1 text-left text-[11px] transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
                          isDrawerActive
                            ? "border-primary bg-primary text-primary-foreground"
                            : isCitedInBody
                              ? "border-primary/40 bg-primary/5 text-foreground hover:border-primary hover:bg-primary/10"
                              : "border-border bg-muted/40 text-muted-foreground hover:border-primary/40 hover:text-foreground"
                        )}
                      >
                        <span
                          className={cn(
                            "inline-flex h-4 min-w-4 shrink-0 items-center justify-center rounded-full px-1 font-mono text-[10px] font-semibold",
                            isDrawerActive
                              ? "bg-primary-foreground/20 text-primary-foreground"
                              : "bg-primary/15 text-primary"
                          )}
                        >
                          {citation.index}
                        </span>
                        <span className="truncate font-medium">{shortName}</span>
                        {citation.line_start != null && citation.line_end != null && (
                          <span className="shrink-0 font-mono text-[10px] opacity-75">
                            L{citation.line_start}-{citation.line_end}
                          </span>
                        )}
                      </button>
                    );
                  })}
                </div>
              </div>
            )}
          </>
        )}
      </div>
      {isUser && (
        <div className="flex h-7 w-7 shrink-0 select-none items-center justify-center rounded-full bg-muted text-muted-foreground">
          <User className="h-4 w-4" />
        </div>
      )}
    </div>
  );
});
