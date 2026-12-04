import { useCallback, useRef, useState } from "react";
import type { Dispatch, RefObject, SetStateAction } from "react";
import { api, isBillingAlertError, streamAgentChat, streamConversationChat } from "@/lib/api";
import { getAccessToken } from "@/lib/auth-storage";
import type { useAgentRuns } from "@/lib/useAgentRuns";
import type { AgentHistoryTurn, CitationMeta, Conversation, Message, ModelTier, TechReport, ToolCallTraceItem } from "@/types/api";
import { createMessageDraft, type MessageDraft } from "./messageDraft";

export type WorkspaceMode = "chat" | "analysis" | "rag" | "tools" | "agent";

interface WorkspaceChatOptions {
  ready: boolean; token: string | null; refreshSession: () => Promise<void>; activeId: string | null;
  activeIdRef: RefObject<string | null>; skipNextLoadIdRef: RefObject<string | null>;
  conversationMutationRef: RefObject<AbortController | null>; mode: WorkspaceMode; selectedTier: ModelTier;
  agentRuns: ReturnType<typeof useAgentRuns>; messages: Message[];
  setActiveId: Dispatch<SetStateAction<string | null>>; setConversations: Dispatch<SetStateAction<Conversation[]>>;
  setMessages: Dispatch<SetStateAction<Message[]>>; setErrorMsg: Dispatch<SetStateAction<string | null>>;
  setStructuredReport: Dispatch<SetStateAction<TechReport | null>>;
  onResolvedMessage: (draftId: string, messageId: string, citations?: CitationMeta[]) => void;
}

const mkOptimisticMsg = (conversationId: string, id: string, role: "user" | "assistant", content: string, extra?: Partial<Message>): Message => ({
  id, conversation_id: conversationId, role, content, token_count: null, created_at: new Date().toISOString(), ...extra,
});

export function useWorkspaceChat({
  ready, token, refreshSession, activeId, activeIdRef, skipNextLoadIdRef, conversationMutationRef,
  mode, selectedTier, agentRuns, messages, setActiveId, setConversations, setMessages, setErrorMsg,
  setStructuredReport, onResolvedMessage,
}: WorkspaceChatOptions) {
  const [input, setInput] = useState("");
  const [draft, setDraft] = useState<MessageDraft>();
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const activeStreamRef = useRef<{ controller: AbortController; draft: MessageDraft } | null>(null);
  const analyzeAbortRef = useRef<AbortController | null>(null);

  const finishStream = useCallback((controller: AbortController, updateUi = true) => {
    const stream = activeStreamRef.current;
    if (stream?.controller !== controller) return;
    activeStreamRef.current = null;
    const content = stream.draft.finish();
    if (!updateUi) return;
    if (content) {
      setMessages((prev) => {
        const last = prev.at(-1);
        if (!last || last.id !== stream.draft.messageId || last.content === content) return prev;
        return [...prev.slice(0, -1), { ...last, content }];
      });
    }
    setDraft(undefined);
  }, [setMessages]);

  const abortActiveRequests = useCallback((updateUi = true) => {
    const stream = activeStreamRef.current;
    if (stream) { stream.controller.abort(); finishStream(stream.controller, updateUi); }
    if (analyzeAbortRef.current) { analyzeAbortRef.current.abort(); analyzeAbortRef.current = null; if (updateUi) setIsAnalyzing(false); }
  }, [finishStream]);

  const handleStopGeneration = () => {
    const stream = activeStreamRef.current;
    if (!stream) return;
    stream.controller.abort();
    finishStream(stream.controller);
  };

  const startStream = (messageId: string) => {
    const stream = { controller: new AbortController(), draft: createMessageDraft(messageId) };
    activeStreamRef.current = stream;
    setDraft(stream.draft);
    return stream;
  };

  const handleSend = async () => {
    const prompt = input.trim();
    const mutationSignal = conversationMutationRef.current?.signal;
    if (!ready || !mutationSignal || getAccessToken() !== token || !prompt || activeStreamRef.current
      || isAnalyzing || (mode === "agent" && agentRuns.blocksNewRun)) return;

    const syncBalance = (signal: AbortSignal) => {
      if (!signal.aborted && getAccessToken() === token) void refreshSession().catch(() => {});
    };
    const reportSendError = (error: unknown, context: string, signal: AbortSignal) => {
      if (signal.aborted || getAccessToken() !== token) return;
      if (isBillingAlertError(error)) { if (error.status === 402) syncBalance(signal); return; }
      setErrorMsg(`${context}: ${error instanceof Error ? error.message : String(error)}`);
    };

    setErrorMsg(null);
    setInput("");

    if (mode === "agent") { await agentRuns.start(prompt, selectedTier); return; }

    if (mode === "analysis") {
      analyzeAbortRef.current?.abort();
      const c = new AbortController();
      analyzeAbortRef.current = c;
      setIsAnalyzing(true);
      try {
        const report = await api.analyzeTechReport(prompt, { tier: selectedTier }, c.signal);
        if (!c.signal.aborted) setStructuredReport(report);
      } catch (err) {
        if (!c.signal.aborted) { reportSendError(err, "结构化分析失败", c.signal); setInput(prompt); }
      } finally {
        if (analyzeAbortRef.current === c) { analyzeAbortRef.current = null; setIsAnalyzing(false); }
      }
      return;
    }

    if (mode === "tools") {
      const convId = activeId ?? "agent-session";
      const history: AgentHistoryTurn[] = messages
        .filter((m): m is Message & { role: "user" | "assistant" } => (m.role === "user" || m.role === "assistant") && m.content.trim().length > 0)
        .slice(-20).map((m) => ({ role: m.role, content: m.content }));
      const [userMsgId, assistantMsgId] = [`temp-user-${Date.now()}`, `temp-assistant-${Date.now()}`];
      setMessages((prev) => [...prev, mkOptimisticMsg(convId, userMsgId, "user", prompt), mkOptimisticMsg(convId, assistantMsgId, "assistant", "", { tool_calls: [] })]);
      const { controller, draft } = startStream(assistantMsgId);
      let anyDelta = false, anyTool = false;
      try {
        await streamAgentChat(prompt, { tier: selectedTier, history, signal: controller.signal }, {
          onToolCall: (ev) => {
            if (controller.signal.aborted || activeIdRef.current !== activeId) return;
            anyTool = true;
            const call: ToolCallTraceItem = { step: ev.step, call_id: ev.call_id, tool_name: ev.tool_name, arguments_raw: ev.arguments_raw, status: "running" };
            setMessages((prev) => prev.map((m) => m.id === assistantMsgId ? { ...m, tool_calls: [...(m.tool_calls ?? []), call] } : m));
          },
          onToolResult: (ev) => {
            if (controller.signal.aborted || activeIdRef.current !== activeId) return;
            anyTool = true;
            setMessages((prev) => prev.map((m) => {
              if (m.id !== assistantMsgId) return m;
              const existing = m.tool_calls ?? [];
              const idx = existing.findIndex((x) => x.call_id === ev.call_id && x.step === ev.step);
              if (idx === -1) return { ...m, tool_calls: [...existing, { step: ev.step, call_id: ev.call_id, tool_name: ev.tool_name, arguments_raw: "{}", status: ev.status, output_preview: ev.output_preview, duration_ms: ev.duration_ms }] };
              return { ...m, tool_calls: existing.map((x, i) => i === idx ? { ...x, status: ev.status, output_preview: ev.output_preview, duration_ms: ev.duration_ms } : x) };
            }));
          },
          onDelta: (chunk) => { if (!controller.signal.aborted && activeIdRef.current === activeId) { anyDelta = true; draft.append(chunk); } },
          onDone: (done) => {
            syncBalance(controller.signal);
            if (controller.signal.aborted || activeIdRef.current !== activeId) return;
            const content = draft.finish();
            setMessages((prev) => prev.map((m) => m.id === assistantMsgId ? { ...m, content, agent_steps: done.steps, tool_calls: done.trace.length > 0 ? done.trace : m.tool_calls } : m));
          },
          onError: (err) => {
            if (controller.signal.aborted || activeIdRef.current !== activeId) return;
            reportSendError(err, "Agent 执行异常", controller.signal);
            if (!anyDelta && !anyTool) {
              setMessages((prev) => prev.filter((m) => m.id !== userMsgId && m.id !== assistantMsgId));
              setInput(prompt);
            } else {
              setMessages((prev) => prev.map((m) => m.id === assistantMsgId && m.tool_calls
                ? { ...m, tool_calls: m.tool_calls.map((t) => t.status === "running" ? { ...t, status: "failed" } : t) } : m));
            }
          },
        });
      } catch { /* reported in onError */ } finally { finishStream(controller); }
      return;
    }

    let currentConvId = activeId;
    if (!currentConvId) {
      try {
        const title = prompt.length > 20 ? `${prompt.slice(0, 20)}...` : prompt;
        const newConv = await api.createConversation(title, mutationSignal);
        if (mutationSignal.aborted || getAccessToken() !== token) return;
        skipNextLoadIdRef.current = newConv.id;
        activeIdRef.current = newConv.id;
        setConversations((prev) => [newConv, ...prev]);
        setActiveId(newConv.id);
        currentConvId = newConv.id;
      } catch (err) {
        if (mutationSignal.aborted || getAccessToken() !== token) return;
        reportSendError(err, "创建会话失败", mutationSignal);
        setInput(prompt);
        return;
      }
    }

    const [userMsgId, assistantMsgId] = [`temp-user-${Date.now()}`, `temp-assistant-${Date.now()}`];
    setMessages((prev) => [...prev, mkOptimisticMsg(currentConvId, userMsgId, "user", prompt), mkOptimisticMsg(currentConvId, assistantMsgId, "assistant", "")]);
    const { controller, draft } = startStream(assistantMsgId);
    let anyDelta = false;
    const ragMode = mode === "rag";
    try {
      await streamConversationChat(currentConvId, prompt, { tier: selectedTier, signal: controller.signal, useRag: ragMode, ...(ragMode ? { rag: { top_k: 6 } } : {}) }, {
        onCitations: ({ citations, ...retrievalMeta }) => {
          if (controller.signal.aborted || activeIdRef.current !== currentConvId) return;
          setMessages((prev) => prev.map((m) => m.id === assistantMsgId ? { ...m, citations, retrieval_meta: retrievalMeta } : m));
        },
        onDelta: (chunk) => { if (!controller.signal.aborted && activeIdRef.current === currentConvId) { anyDelta = true; draft.append(chunk); } },
        onDone: (done) => {
          syncBalance(controller.signal);
          if (controller.signal.aborted || activeIdRef.current !== currentConvId) return;
          const content = draft.finish();
          const resolvedId = done.message_id || assistantMsgId;
          setMessages((prev) => prev.map((m) => m.id === assistantMsgId
            ? { ...m, id: resolvedId, content, citations: done.citations ?? m.citations, referenced_citations: done.referenced_citations ?? m.referenced_citations } : m));
          onResolvedMessage(assistantMsgId, resolvedId, done.citations);
        },
        onError: (err) => {
          if (controller.signal.aborted || activeIdRef.current !== currentConvId) return;
          reportSendError(err, "流式输出异常", controller.signal);
          if (!anyDelta) { setMessages((prev) => prev.filter((m) => m.id !== userMsgId && m.id !== assistantMsgId)); setInput(prompt); }
        },
      });
    } catch { /* reported in onError */ } finally { finishStream(controller); }
  };

  return { input, setInput, draft, isAnalyzing, abortActiveRequests, handleSend, handleStopGeneration };
}
