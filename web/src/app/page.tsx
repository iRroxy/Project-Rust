"use client";

import React, { useEffect, useState, useRef, useCallback } from "react";
import Link from "next/link";
import {
  Plus,
  Trash2,
  Send,
  Square,
  Bot,
  User,
  Sparkles,
  Zap,
  Cpu,
  MessageSquare,
  AlertCircle,
  FileCode2,
  BookOpen,
  Wrench,
  GitBranch,
  KeyRound,
  BarChart3,
  CreditCard,
} from "lucide-react";
import { Button, buttonVariants } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { Badge } from "@/components/ui/badge";
import { ScrollArea } from "@/components/ui/scroll-area";
import { MarkdownMessage } from "@/components/MarkdownMessage";
import { TechReportCard } from "@/components/TechReportCard";
import { CitationDrawer } from "@/components/CitationDrawer";
import { ToolCallTraceCard } from "@/components/ToolCallTraceCard";
import { AgentRunPanel } from "@/components/AgentRunPanel";
import { useAuth } from "@/components/AuthProvider";
import { QuotaBanner } from "@/components/QuotaBanner";
import { WorkspaceAuthBar } from "@/components/WorkspaceAuthBar";
import { api, isBillingAlertError, streamAgentChat, streamConversationChat } from "@/lib/api";
import { getAccessToken } from "@/lib/auth-storage";
import { cn } from "@/lib/utils";
import { useAgentRuns } from "@/lib/useAgentRuns";
import type {
  AgentHistoryTurn,
  CitationMeta,
  Conversation,
  Message,
  ModelsInfo,
  ModelTier,
  RagRetrievalMeta,
  TechReport,
  ToolCallTraceItem,
} from "@/types/api";

interface CitationDrawerState {
  messageId: string;
  citations: CitationMeta[];
  activeIndex: number;
  retrievalMeta?: RagRetrievalMeta;
}

type WorkspaceMode = "chat" | "analysis" | "rag" | "tools" | "agent";

export default function WorkspacePage() {
  const { authRevision } = useAuth();
  // Reset all tenant-bound state in the same render as a session change.
  return <Workspace key={authRevision} />;
}

function Workspace() {
  const { status, tenant, token, isRedirecting, refreshSession, quotaAlert } = useAuth();
  const ready = status !== "loading" && !isRedirecting;
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [modelsInfo, setModelsInfo] = useState<ModelsInfo | null>(null);
  const [selectedTier, setSelectedTier] = useState<ModelTier>("fast");
  const [mode, setMode] = useState<WorkspaceMode>("chat");
  const deepAnalysisMode = mode === "analysis";
  const ragMode = mode === "rag";
  const agentMode = mode === "tools";
  const agentRunMode = mode === "agent";
  const agentRuns = useAgentRuns(activeId, tenant?.id, ready);

  const [isStreaming, setIsStreaming] = useState(false);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [structuredReport, setStructuredReport] = useState<TechReport | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [drawerState, setDrawerState] = useState<CitationDrawerState | null>(null);

  const streamAbortRef = useRef<AbortController | null>(null);
  const messagesAbortRef = useRef<AbortController | null>(null);
  const analyzeAbortRef = useRef<AbortController | null>(null);
  const conversationMutationRef = useRef<AbortController | null>(null);
  const skipNextLoadIdRef = useRef<string | null>(null);
  const activeIdRef = useRef<string | null>(null);
  const messagesEndRef = useRef<HTMLDivElement>(null);
  const drawerTriggerRef = useRef<HTMLElement | null>(null);

  useEffect(() => {
    activeIdRef.current = activeId;
  }, [activeId]);

  const openCitationDrawer = useCallback(
    (
      message: Message,
      citation: CitationMeta,
      triggerEl?: HTMLElement | null
    ) => {
      if (!message.citations || message.citations.length === 0) return;
      drawerTriggerRef.current = triggerEl ?? (document.activeElement as HTMLElement | null);
      setDrawerState({
        messageId: message.id,
        citations: message.citations,
        activeIndex: citation.index,
        retrievalMeta: message.retrieval_meta,
      });
    },
    []
  );

  const closeCitationDrawer = useCallback(() => {
    setDrawerState(null);
    const trigger = drawerTriggerRef.current;
    drawerTriggerRef.current = null;
    if (trigger && trigger.isConnected) {
      requestAnimationFrame(() => trigger.focus());
    }
  }, []);

  const abortActiveRequests = useCallback((resetUi = true) => {
    if (streamAbortRef.current) {
      streamAbortRef.current.abort();
      streamAbortRef.current = null;
      if (resetUi) setIsStreaming(false);
    }
    if (analyzeAbortRef.current) {
      analyzeAbortRef.current.abort();
      analyzeAbortRef.current = null;
      if (resetUi) setIsAnalyzing(false);
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    conversationMutationRef.current = controller;
    return () => {
      abortActiveRequests(false);
      messagesAbortRef.current?.abort();
      controller.abort();
    };
  }, [abortActiveRequests]);

  // Auto-scroll to bottom
  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages, structuredReport, isStreaming, agentRuns.run?.goal]);

  const loadConversations = useCallback(async (signal?: AbortSignal) => {
    try {
      const list = await api.listConversations(signal);
      if (signal?.aborted) return;
      setConversations(list);
      if (list.length > 0) {
        setActiveId((prev) => prev ?? list[0].id);
      }
    } catch (err: unknown) {
      if (signal?.aborted) return;
      const msg = err instanceof Error ? err.message : String(err);
      setErrorMsg(`获取会话列表失败: ${msg}`);
    }
  }, []);

  const loadMessages = useCallback(async (convId: string) => {
    messagesAbortRef.current?.abort();
    const controller = new AbortController();
    messagesAbortRef.current = controller;

    try {
      setErrorMsg(null);
      const history = await api.listMessages(convId, 50, controller.signal);
      if (controller.signal.aborted) return;
      setMessages(history);
      setStructuredReport(null);
      setDrawerState(null);
    } catch (err: unknown) {
      if (controller.signal.aborted) return;
      const msg = err instanceof Error ? err.message : String(err);
      setErrorMsg(`加载消息历史失败: ${msg}`);
    }
  }, []);

  useEffect(() => {
    if (!ready) return;
    const controller = new AbortController();
    api
      .getModels(controller.signal)
      .then((info) => {
        if (controller.signal.aborted) return;
        setModelsInfo(info);
        setSelectedTier(info.default_tier);
      })
      .catch((err) => {
        if (!controller.signal.aborted) {
          console.warn("Could not fetch models metadata:", err);
        }
      });

    void loadConversations(controller.signal);
    return () => controller.abort();
  }, [loadConversations, ready]);

  // When active conversation changes, load its message history (unless just auto-created)
  useEffect(() => {
    if (!activeId) return;
    if (skipNextLoadIdRef.current === activeId) {
      skipNextLoadIdRef.current = null;
      return;
    }
    void loadMessages(activeId);
  }, [activeId, loadMessages]);

  const handleSelectConversation = (convId: string) => {
    if (convId === activeId) return;
    abortActiveRequests();
    setDrawerState(null);
    setActiveId(convId);
  };

  const handleNewConversation = async () => {
    const signal = conversationMutationRef.current?.signal;
    if (!ready || !signal || getAccessToken() !== token) return;
    abortActiveRequests();
    try {
      setErrorMsg(null);
      const conv = await api.createConversation(undefined, signal);
      if (signal.aborted || getAccessToken() !== token) return;
      skipNextLoadIdRef.current = conv.id;
      setConversations((prev) => [conv, ...prev]);
      setActiveId(conv.id);
      setMessages([]);
      setStructuredReport(null);
      setDrawerState(null);
    } catch (err: unknown) {
      if (signal.aborted || getAccessToken() !== token) return;
      const msg = err instanceof Error ? err.message : String(err);
      setErrorMsg(`创建新会话失败: ${msg}`);
    }
  };

  const handleDeleteConversation = async (e: React.MouseEvent, convId: string) => {
    e.stopPropagation();
    const signal = conversationMutationRef.current?.signal;
    if (!ready || !signal || getAccessToken() !== token) return;
    if (activeIdRef.current === convId) {
      abortActiveRequests();
    }
    try {
      await api.deleteConversation(convId, signal);
      if (signal.aborted || getAccessToken() !== token) return;
      let nextActive: string | null | undefined;
      setConversations((prev) => {
        const updated = prev.filter((c) => c.id !== convId);
        if (activeIdRef.current === convId) {
          nextActive = updated.length > 0 ? updated[0].id : null;
        }
        return updated;
      });
      if (nextActive !== undefined) {
        setActiveId(nextActive);
        setDrawerState(null);
        if (nextActive === null) {
          setMessages([]);
          setStructuredReport(null);
        }
      }
    } catch (err: unknown) {
      if (signal.aborted || getAccessToken() !== token) return;
      const msg = err instanceof Error ? err.message : String(err);
      setErrorMsg(`删除会话失败: ${msg}`);
    }
  };

  const handleStopGeneration = () => {
    if (streamAbortRef.current) {
      streamAbortRef.current.abort();
      streamAbortRef.current = null;
    }
    setIsStreaming(false);
  };

  const toggleMode = (next: WorkspaceMode) => setMode((current) => current === next ? "chat" : next);

  const handleSend = async () => {
    const prompt = input.trim();
    const mutationSignal = conversationMutationRef.current?.signal;
    if (!ready || !mutationSignal || getAccessToken() !== token || !prompt || isStreaming
      || isAnalyzing || (agentRunMode && agentRuns.blocksNewRun)) return;

    function syncBalance(signal: AbortSignal) {
      if (!signal.aborted && getAccessToken() === token) {
        void refreshSession().catch(() => {
          // Keep the chat result available if the separate session refresh fails.
        });
      }
    }

    function reportSendError(error: unknown, context: string, signal: AbortSignal) {
      if (signal.aborted || getAccessToken() !== token) return;
      if (isBillingAlertError(error)) {
        if (error.status === 402) syncBalance(signal);
        return;
      }
      setErrorMsg(`${context}: ${error instanceof Error ? error.message : String(error)}`);
    }

    setErrorMsg(null);
    setInput("");

    if (agentRunMode) {
      await agentRuns.start(prompt, selectedTier);
      return;
    }

    // Generative UI Mode: Structured TechReport Analysis
    if (deepAnalysisMode) {
      analyzeAbortRef.current?.abort();
      const controller = new AbortController();
      analyzeAbortRef.current = controller;
      setIsAnalyzing(true);
      try {
        const report = await api.analyzeTechReport(
          prompt,
          { tier: selectedTier },
          controller.signal
        );
        if (!controller.signal.aborted) {
          setStructuredReport(report);
        }
      } catch (err: unknown) {
        if (!controller.signal.aborted) {
          reportSendError(err, "结构化分析失败", controller.signal);
          setInput(prompt);
        }
      } finally {
        if (analyzeAbortRef.current === controller) {
          analyzeAbortRef.current = null;
        }
        setIsAnalyzing(false);
      }
      return;
    }

    // Agent Tool-Calling Streaming Mode (/api/agent/chat/stream)
    if (agentMode) {
      const sessionConvId = activeId ?? "agent-session";
      const history: AgentHistoryTurn[] = messages
        .filter(
          (m): m is Message & { role: "user" | "assistant" } =>
            (m.role === "user" || m.role === "assistant") && m.content.trim().length > 0
        )
        .slice(-20)
        .map((m) => ({ role: m.role, content: m.content }));

      const userMsgId = `temp-user-${Date.now()}`;
      const assistantMsgId = `temp-assistant-${Date.now()}`;

      const optimisticUserMessage: Message = {
        id: userMsgId,
        conversation_id: sessionConvId,
        role: "user",
        content: prompt,
        token_count: null,
        created_at: new Date().toISOString(),
      };

      const optimisticAssistantMessage: Message = {
        id: assistantMsgId,
        conversation_id: sessionConvId,
        role: "assistant",
        content: "",
        token_count: null,
        created_at: new Date().toISOString(),
        tool_calls: [],
      };

      setMessages((prev) => [...prev, optimisticUserMessage, optimisticAssistantMessage]);
      setIsStreaming(true);

      const controller = new AbortController();
      streamAbortRef.current = controller;
      let receivedAnyDelta = false;
      let receivedAnyToolCall = false;

      try {
        await streamAgentChat(
          prompt,
          {
            tier: selectedTier,
            history,
            signal: controller.signal,
          },
          {
            onToolCall: (callEvent) => {
              if (activeIdRef.current !== activeId) return;
              receivedAnyToolCall = true;
              const nextCall: ToolCallTraceItem = {
                step: callEvent.step,
                call_id: callEvent.call_id,
                tool_name: callEvent.tool_name,
                arguments_raw: callEvent.arguments_raw,
                status: "running",
              };
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantMsgId
                    ? { ...m, tool_calls: [...(m.tool_calls ?? []), nextCall] }
                    : m
                )
              );
            },
            onToolResult: (resultEvent) => {
              if (activeIdRef.current !== activeId) return;
              receivedAnyToolCall = true;
              setMessages((prev) =>
                prev.map((m) => {
                  if (m.id !== assistantMsgId) return m;
                  const existing = m.tool_calls ?? [];
                  const matchIdx = existing.findIndex(
                    (item) =>
                      item.call_id === resultEvent.call_id && item.step === resultEvent.step
                  );
                  if (matchIdx === -1) {
                    return {
                      ...m,
                      tool_calls: [
                        ...existing,
                        {
                          step: resultEvent.step,
                          call_id: resultEvent.call_id,
                          tool_name: resultEvent.tool_name,
                          arguments_raw: "{}",
                          status: resultEvent.status,
                          output_preview: resultEvent.output_preview,
                          duration_ms: resultEvent.duration_ms,
                        },
                      ],
                    };
                  }
                  const updated = existing.map((item, idx) =>
                    idx === matchIdx
                      ? {
                          ...item,
                          status: resultEvent.status,
                          output_preview: resultEvent.output_preview,
                          duration_ms: resultEvent.duration_ms,
                        }
                      : item
                  );
                  return { ...m, tool_calls: updated };
                })
              );
            },
            onDelta: (chunk) => {
              if (activeIdRef.current !== activeId) return;
              receivedAnyDelta = true;
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantMsgId ? { ...m, content: m.content + chunk } : m
                )
              );
            },
            onDone: (donePayload) => {
              syncBalance(controller.signal);
              if (activeIdRef.current !== activeId) return;
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantMsgId
                    ? {
                        ...m,
                        agent_steps: donePayload.steps,
                        tool_calls:
                          donePayload.trace.length > 0 ? donePayload.trace : m.tool_calls,
                      }
                    : m
                )
              );
            },
            onError: (err) => {
              if (activeIdRef.current !== activeId) return;
              reportSendError(err, "Agent 执行异常", controller.signal);
              if (!receivedAnyDelta && !receivedAnyToolCall) {
                setMessages((prev) =>
                  prev.filter((m) => m.id !== userMsgId && m.id !== assistantMsgId)
                );
                setInput(prompt);
              } else {
                setMessages((prev) =>
                  prev.map((m) =>
                    m.id === assistantMsgId && m.tool_calls
                      ? {
                          ...m,
                          tool_calls: m.tool_calls.map((t) =>
                            t.status === "running" ? { ...t, status: "failed" } : t
                          ),
                        }
                      : m
                  )
                );
              }
            },
          }
        );
      } catch {
        // onError callback already reported the error; cleanup happens in finally
      } finally {
        if (streamAbortRef.current === controller) {
          streamAbortRef.current = null;
        }
        setIsStreaming(false);
      }
      return;
    }

    // Standard or RAG Multi-turn Streaming Conversation
    let currentConvId = activeId;
    if (!currentConvId) {
      try {
        const title = prompt.length > 20 ? prompt.slice(0, 20) + "..." : prompt;
        const newConv = await api.createConversation(title, mutationSignal);
        if (mutationSignal.aborted || getAccessToken() !== token) return;
        // Prevent the activeId useEffect from racing with the optimistic bubbles & SSE stream
        skipNextLoadIdRef.current = newConv.id;
        activeIdRef.current = newConv.id;
        setConversations((prev) => [newConv, ...prev]);
        setActiveId(newConv.id);
        currentConvId = newConv.id;
      } catch (err: unknown) {
        if (mutationSignal.aborted || getAccessToken() !== token) return;
        reportSendError(err, "创建会话失败", mutationSignal);
        setInput(prompt);
        return;
      }
    }

    const userMsgId = `temp-user-${Date.now()}`;
    const assistantMsgId = `temp-assistant-${Date.now()}`;

    const optimisticUserMessage: Message = {
      id: userMsgId,
      conversation_id: currentConvId,
      role: "user",
      content: prompt,
      token_count: null,
      created_at: new Date().toISOString(),
    };

    const optimisticAssistantMessage: Message = {
      id: assistantMsgId,
      conversation_id: currentConvId,
      role: "assistant",
      content: "",
      token_count: null,
      created_at: new Date().toISOString(),
    };

    setMessages((prev) => [...prev, optimisticUserMessage, optimisticAssistantMessage]);
    setIsStreaming(true);

    const controller = new AbortController();
    streamAbortRef.current = controller;
    let receivedAnyDelta = false;

    try {
      await streamConversationChat(
        currentConvId,
        prompt,
        {
          tier: selectedTier,
          signal: controller.signal,
          useRag: ragMode,
          ...(ragMode ? { rag: { top_k: 6 } } : {}),
        },
        {
          onCitations: (payload) => {
            if (activeIdRef.current !== currentConvId) return;
            const { citations, ...retrievalMeta } = payload;
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantMsgId
                  ? { ...m, citations, retrieval_meta: retrievalMeta }
                  : m
              )
            );
          },
          onDelta: (chunk) => {
            if (activeIdRef.current !== currentConvId) return;
            receivedAnyDelta = true;
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantMsgId ? { ...m, content: m.content + chunk } : m
              )
            );
          },
          onDone: (donePayload) => {
            syncBalance(controller.signal);
            if (activeIdRef.current !== currentConvId) return;
            const resolvedId = donePayload.message_id || assistantMsgId;
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantMsgId
                  ? {
                      ...m,
                      id: resolvedId,
                      citations: donePayload.citations ?? m.citations,
                      referenced_citations:
                        donePayload.referenced_citations ?? m.referenced_citations,
                    }
                  : m
              )
            );
            setDrawerState((prev) =>
              prev && prev.messageId === assistantMsgId
                ? {
                    ...prev,
                    messageId: resolvedId,
                    citations: donePayload.citations ?? prev.citations,
                  }
                : prev
            );
          },
          onError: (err) => {
            if (activeIdRef.current !== currentConvId) return;
            reportSendError(err, "流式输出异常", controller.signal);
            if (!receivedAnyDelta) {
              setMessages((prev) =>
                prev.filter((m) => m.id !== userMsgId && m.id !== assistantMsgId)
              );
              setInput(prompt);
            }
          },
        }
      );
    } catch {
      // onError callback already reported the error; cleanup happens in finally
    } finally {
      if (streamAbortRef.current === controller) {
        streamAbortRef.current = null;
      }
      setIsStreaming(false);
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing && e.nativeEvent.keyCode !== 229) {
      e.preventDefault();
      e.currentTarget.form?.requestSubmit();
    }
  };

  const reasoningAvailable = modelsInfo === null || Boolean(modelsInfo.tiers.reasoning);
  const agentRunBlocked = agentRunMode && agentRuns.blocksNewRun;

  return (
    <div className="flex h-dvh w-full overflow-hidden bg-background text-foreground">
      {/* 1. Left Sidebar */}
      <aside className="flex w-64 flex-col border-r bg-muted/20">
        <div className="flex items-center justify-between border-b p-3">
          <div className="flex items-center gap-2 font-semibold">
            <Bot className="h-5 w-5 text-primary" />
            <span className="text-sm">Rust AI SaaS</span>
          </div>
          <Button
            size="sm"
            variant="outline"
            className="h-8 gap-1 px-2 text-xs"
            disabled={!ready}
            onClick={handleNewConversation}
          >
            <Plus className="h-3.5 w-3.5" />
            <span>新建会话</span>
          </Button>
        </div>

        <ScrollArea className="flex-1 p-2">
          {conversations.length === 0 ? (
            <div className="p-4 text-center text-xs text-muted-foreground">
              暂无历史会话，点击上方新建
            </div>
          ) : (
            <div className="space-y-1">
              {conversations.map((conv) => {
                const isActive = conv.id === activeId;
                return (
                  <div
                    key={conv.id}
                    className={`group flex items-center justify-between rounded-md px-1.5 py-1 text-xs transition-colors ${
                      isActive
                        ? "bg-accent text-accent-foreground font-medium"
                        : "hover:bg-muted/80 text-muted-foreground"
                    }`}
                  >
                    <button
                      type="button"
                      onClick={() => handleSelectConversation(conv.id)}
                      className="flex min-w-0 flex-1 items-center gap-2 px-1.5 py-1 text-left"
                    >
                      <MessageSquare className="h-3.5 w-3.5 shrink-0 opacity-70" />
                      <span className="truncate">{conv.title || "新对话"}</span>
                    </button>
                    <Button
                      size="icon"
                      variant="ghost"
                      aria-label={`删除会话 ${conv.title || "新对话"}`}
                      className="h-6 w-6 shrink-0 opacity-0 transition-opacity group-hover:opacity-100 focus-visible:opacity-100"
                      onClick={(e) => handleDeleteConversation(e, conv.id)}
                    >
                      <Trash2 className="h-3 w-3 text-destructive" />
                    </Button>
                  </div>
                );
              })}
            </div>
          )}
        </ScrollArea>

        <nav aria-label="工作台导航" className="space-y-1 border-t p-2">
          <Link
            href="/analytics"
            className={cn(
              buttonVariants({ size: "sm", variant: "ghost" }),
              "w-full justify-start gap-2 text-xs text-muted-foreground hover:text-foreground"
            )}
          >
            <BarChart3 className="h-3.5 w-3.5 text-primary" />
            <span>用量与缓存分析</span>
          </Link>
          <Link
            href="/documents"
            className={cn(
              buttonVariants({ size: "sm", variant: "ghost" }),
              "w-full justify-start gap-2 text-xs text-muted-foreground hover:text-foreground"
            )}
          >
            <FileCode2 className="h-3.5 w-3.5 text-primary" />
            <span>文档与代码 AST 解析</span>
          </Link>
          <Link
            href="/settings/api-keys"
            className={cn(
              buttonVariants({ size: "sm", variant: "ghost" }),
              "w-full justify-start gap-2 text-xs text-muted-foreground hover:text-foreground"
            )}
          >
            <KeyRound className="h-3.5 w-3.5 text-primary" />
            <span>API Keys 与租户设置</span>
          </Link>
          <Link
            href="/pricing"
            className={cn(
              buttonVariants({ size: "sm", variant: "ghost" }),
              "w-full justify-start gap-2 text-xs text-muted-foreground hover:text-foreground"
            )}
          >
            <CreditCard className="h-3.5 w-3.5 text-primary" />
            <span>产品与套餐</span>
          </Link>
        </nav>

        {/* Engine status banner */}
        <div className="border-t p-3 text-[11px] text-muted-foreground">
          <div className="flex items-center justify-between">
            <span>后端引擎</span>
            <Badge variant="outline" className="font-mono text-[10px]">
              Axum + Tokio
            </Badge>
          </div>
        </div>
      </aside>

      {/* 2. Main Workspace */}
      <main className="flex flex-1 flex-col overflow-hidden">
        {/* Header / Model Toolbar */}
        <header className="flex min-h-12 flex-wrap items-center justify-between gap-2 border-b px-4 py-1.5">
          <div className="flex items-center gap-2">
            <span className="hidden text-xs font-medium text-muted-foreground sm:inline">
              当前模型路由：
            </span>
            <div className="flex items-center gap-1.5">
              <Button
                size="sm"
                variant={selectedTier === "fast" ? "default" : "outline"}
                className="h-7 gap-1 px-2.5 text-xs"
                onClick={() => setSelectedTier("fast")}
              >
                <Zap className="h-3 w-3" />
                <span>日常 (Fast)</span>
              </Button>
              <Button
                size="sm"
                variant={selectedTier === "reasoning" ? "default" : "outline"}
                className="h-7 gap-1 px-2.5 text-xs"
                disabled={!reasoningAvailable}
                title={
                  reasoningAvailable
                    ? modelsInfo?.tiers.reasoning ?? "推理模型"
                    : "后端未配置 LLM_REASONING_MODEL"
                }
                onClick={() => setSelectedTier("reasoning")}
              >
                <Cpu className="h-3 w-3" />
                <span>推理 (Reasoning)</span>
              </Button>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            <Button
              size="sm"
              variant={agentRunMode ? "secondary" : "ghost"}
              aria-pressed={agentRunMode}
              className={cn("h-7 gap-1 px-2.5 text-xs", agentRunMode && "bg-violet-500/10 font-semibold text-violet-700 dark:text-violet-300")}
              onClick={() => toggleMode("agent")}
            >
              <GitBranch aria-hidden="true" className="h-3 w-3" />
              <span>Agent 模式</span>
            </Button>
            <Button
              size="sm"
              variant={agentMode ? "secondary" : "ghost"}
              aria-pressed={agentMode}
              className={cn(
                "h-7 gap-1 px-2.5 text-xs",
                agentMode &&
                  "border border-violet-500/40 bg-violet-500/10 font-semibold text-violet-700 dark:text-violet-300"
              )}
              onClick={() => toggleMode("tools")}
            >
              <Wrench className="h-3 w-3" />
              <span>{agentMode ? "Agent 工具 [开]" : "Agent 工具"}</span>
            </Button>

            <Button
              size="sm"
              variant={ragMode ? "secondary" : "ghost"}
              aria-pressed={ragMode}
              className={cn(
                "h-7 gap-1 px-2.5 text-xs",
                ragMode && "border border-emerald-500/40 bg-emerald-500/10 font-semibold text-emerald-700 dark:text-emerald-300"
              )}
              onClick={() => toggleMode("rag")}
            >
              <BookOpen className="h-3 w-3" />
              <span>{ragMode ? "知识库 RAG [开]" : "知识库 RAG"}</span>
            </Button>

            <Button
              size="sm"
              variant={deepAnalysisMode ? "secondary" : "ghost"}
              aria-pressed={deepAnalysisMode}
              className={cn(
                "h-7 gap-1 px-2.5 text-xs",
                deepAnalysisMode && "border border-primary/30 font-semibold"
              )}
              onClick={() => toggleMode("analysis")}
            >
              <Sparkles className="h-3 w-3 text-amber-500" />
              <span>{deepAnalysisMode ? "深度分析卡片 [开]" : "深度分析模式"}</span>
            </Button>
          </div>
          <div className="ml-auto min-w-0">
            <WorkspaceAuthBar />
          </div>
        </header>

        {quotaAlert && <div className="shrink-0 px-4 pt-2"><QuotaBanner /></div>}

        {/* Messages Scroll Area */}
        <div className="flex-1 overflow-y-auto p-4 sm:p-6">
          <div className="mx-auto max-w-3xl space-y-4">
            {errorMsg && (
              <div
                role="alert"
                className="flex items-center gap-2 rounded-lg border border-destructive/20 bg-destructive/10 p-3 text-xs text-destructive"
              >
                <AlertCircle className="h-4 w-4 shrink-0" />
                <span>{errorMsg}</span>
              </div>
            )}

            {messages.length === 0 && !structuredReport && !agentRuns.run ? (
              <div className="flex flex-col items-center justify-center py-20 text-center">
                <Bot className="mb-3 h-10 w-10 text-muted-foreground/40" />
                <h3 className="text-sm font-semibold text-foreground">
                  欢迎使用 Rust + Next.js 全栈 AI 工作台
                </h3>
                <p className="mt-1 max-w-md text-xs text-muted-foreground">
                  支持毫秒级 SSE Token 流式打字机输出、混合检索（pgvector + BM25 + RRF）与可点击引用溯源抽屉，以及强类型 JSON Schema 结构化卡片分析。
                </p>
              </div>
            ) : null}

            {messages.map((msg, idx) => {
              const isUser = msg.role === "user";
              const isLatestAssistant = !isUser && idx === messages.length - 1;
              const citations = msg.citations ?? [];
              const referencedSet = new Set(msg.referenced_citations ?? []);
              const activeDrawerIndex =
                drawerState && drawerState.messageId === msg.id
                  ? drawerState.activeIndex
                  : null;

              return (
                <div
                  key={msg.id}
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
                            isStreaming={isStreaming && isLatestAssistant}
                          />
                        )}

                        <MarkdownMessage
                          content={msg.content || (isStreaming && isLatestAssistant ? "▍" : "")}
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
            })}

            {agentRuns.run && (
              <AgentRunPanel run={agentRuns.run} onDecision={agentRuns.decide} onRefresh={agentRuns.refresh} />
            )}

            {/* Generative UI Structured Card Display */}
            {structuredReport && (
              <div className="mx-auto max-w-2xl">
                <TechReportCard report={structuredReport} />
              </div>
            )}

            <div ref={messagesEndRef} />
          </div>
        </div>

        {/* Input Bar */}
        <div className="border-t bg-background/80 p-3 backdrop-blur-sm sm:p-4">
          <form className="mx-auto max-w-3xl" onSubmit={(event) => {
            event.preventDefault();
            void handleSend();
          }}>
            <div className="relative rounded-xl border bg-card shadow-xs focus-within:ring-1 focus-within:ring-ring">
              <Textarea
                aria-label="聊天消息输入框"
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={handleKeyDown}
                placeholder={
                  deepAnalysisMode
                    ? "输入需分析的技术栈或主题（将直接渲染为强类型可视化卡片）..."
                    : agentRunMode
                      ? "输入需要 Agent 规划和执行的目标…"
                      : agentMode
                      ? "输入工程或知识库任务（Agent 将实时展示可折叠的工具调用与自愈重试轨迹）..."
                      : ragMode
                        ? "基于已入库文档与代码库提问（将自动双路召回并输出可点击 [^1] 引用角标）..."
                        : "向 Rust 流式后端发送消息... (Enter 发送，Shift+Enter 换行)"
                }
                className="min-h-[50px] max-h-36 resize-none border-0 bg-transparent p-3 text-xs shadow-none focus-visible:ring-0"
                rows={1}
              />
              <div className="flex items-center justify-between border-t px-3 py-2 text-xs">
                <div className="flex items-center gap-1.5 text-muted-foreground">
                  <span className="text-[11px]">
                    {deepAnalysisMode
                      ? "模式：结构化 JSON 评估"
                      : agentRunMode
                        ? "模式：Agent 规划与审批"
                        : agentMode
                        ? "模式：Agent 多步工具调用 + 自愈轨迹"
                        : ragMode
                          ? "模式：RAG 混合检索 + 原文溯源"
                          : "模式：SSE 实时打字机"}
                  </span>
                </div>
                <div className="flex items-center gap-2">
                  {isStreaming ? (
                    <Button
                      type="button"
                      size="sm"
                      variant="destructive"
                      className="h-7 gap-1 px-2.5 text-xs"
                      onClick={handleStopGeneration}
                    >
                      <Square className="h-3 w-3" />
                      <span>停止生成</span>
                    </Button>
                  ) : (
                    <Button
                      type="submit"
                      size="sm"
                      disabled={!ready || !input.trim() || isAnalyzing || agentRunBlocked}
                      className="h-7 gap-1 px-3 text-xs"
                    >
                      <Send className="h-3 w-3" />
                      <span>{isAnalyzing ? "正在生成..." : "发送"}</span>
                    </Button>
                  )}
                </div>
              </div>
            </div>
          </form>
        </div>
      </main>

      {/* 3. Slide-over Citation Source Preview Drawer */}
      <CitationDrawer
        open={drawerState !== null}
        citations={drawerState?.citations ?? []}
        activeIndex={drawerState?.activeIndex ?? 1}
        retrievalMeta={drawerState?.retrievalMeta}
        onSelectIndex={(nextIndex) =>
          setDrawerState((prev) => (prev ? { ...prev, activeIndex: nextIndex } : null))
        }
        onClose={closeCitationDrawer}
      />
    </div>
  );
}
