"use client";

import React, { useEffect, useState, useRef, useCallback } from "react";
import { BookOpen, Cpu, GitBranch, Zap, Wrench, Sparkles } from "lucide-react";
import { Button } from "@/components/ui/button";
import { CitationDrawer } from "@/components/CitationDrawer";
import { Sidebar } from "@/components/workspace/Sidebar";
import { MessageList } from "@/components/workspace/MessageList";
import { Composer } from "@/components/workspace/Composer";
import { useWorkspaceChat, type WorkspaceMode } from "@/components/workspace/useWorkspaceChat";
import { useAuth } from "@/components/AuthProvider";
import { QuotaBanner } from "@/components/QuotaBanner";
import { WorkspaceAuthBar } from "@/components/WorkspaceAuthBar";
import { api } from "@/lib/api";
import { cn } from "@/lib/utils";
import { getAccessToken } from "@/lib/auth-storage";
import { useAgentRuns } from "@/lib/useAgentRuns";
import type {
  CitationMeta,
  Conversation,
  Message,
  ModelsInfo,
  ModelTier,
  RagRetrievalMeta,
  TechReport,
} from "@/types/api";

interface CitationDrawerState {
  messageId: string;
  citations: CitationMeta[];
  activeIndex: number;
  retrievalMeta?: RagRetrievalMeta;
}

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
  const [modelsInfo, setModelsInfo] = useState<ModelsInfo | null>(null);
  const [selectedTier, setSelectedTier] = useState<ModelTier>("fast");
  const [mode, setMode] = useState<WorkspaceMode>("chat");
  const deepAnalysisMode = mode === "analysis";
  const ragMode = mode === "rag";
  const agentMode = mode === "tools";
  const agentRunMode = mode === "agent";
  const agentRuns = useAgentRuns(activeId, tenant?.id, ready);

  const [structuredReport, setStructuredReport] = useState<TechReport | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [drawerState, setDrawerState] = useState<CitationDrawerState | null>(null);

  const messagesAbortRef = useRef<AbortController | null>(null);
  const conversationMutationRef = useRef<AbortController | null>(null);
  const skipNextLoadIdRef = useRef<string | null>(null);
  const activeIdRef = useRef<string | null>(null);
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

  const {
    input, setInput, draft, isAnalyzing, abortActiveRequests, handleSend, handleStopGeneration,
  } = useWorkspaceChat({
    ready, token, refreshSession, activeId, activeIdRef, skipNextLoadIdRef, conversationMutationRef,
    mode, selectedTier, agentRuns, messages, setActiveId, setConversations, setMessages, setErrorMsg,
    setStructuredReport,
    onResolvedMessage: (draftId, messageId, citations) => {
      setDrawerState((previous) =>
        previous?.messageId === draftId
          ? { ...previous, messageId, citations: citations ?? previous.citations }
          : previous
      );
    },
  });
  const isStreaming = draft !== undefined;

  useEffect(() => {
    const controller = new AbortController();
    conversationMutationRef.current = controller;
    return () => {
      abortActiveRequests(false);
      messagesAbortRef.current?.abort();
      controller.abort();
    };
  }, [abortActiveRequests]);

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

  const toggleMode = (next: WorkspaceMode) => setMode((current) => current === next ? "chat" : next);

  const reasoningAvailable = modelsInfo === null || Boolean(modelsInfo.tiers.reasoning);
  const agentRunBlocked = agentRunMode && agentRuns.blocksNewRun;

  return (
    <div className="flex h-dvh w-full overflow-hidden bg-background text-foreground">
      <Sidebar
        ready={ready}
        activeId={activeId}
        conversations={conversations}
        onNew={handleNewConversation}
        onSelect={handleSelectConversation}
        onDelete={handleDeleteConversation}
      />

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

        <MessageList
          key={activeId ?? "unsaved"}
          messages={messages}
          draft={draft}
          errorMsg={errorMsg}
          report={structuredReport}
          agentRuns={agentRuns}
          activeCitation={drawerState}
          openCitationDrawer={openCitationDrawer}
        />

        <Composer
          mode={mode}
          input={input}
          onInput={setInput}
          onSend={() => void handleSend()}
          onStop={handleStopGeneration}
          isStreaming={isStreaming}
          isAnalyzing={isAnalyzing}
          agentRunBlocked={agentRunBlocked}
          ready={ready}
        />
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
