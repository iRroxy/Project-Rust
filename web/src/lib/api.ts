import type {
  AgentApprovalDecision,
  AgentHistoryTurn,
  AgentRunEvent,
  AgentRunSnapshot,
  AgentStreamDonePayload,
  AgentToolCallEvent,
  AgentToolResultEvent,
  ApiErrorResponse,
  ChunkDocumentRequest,
  ChunkDocumentResponse,
  Conversation,
  Message,
  ModelsInfo,
  ModelTier,
  ParseBatchResponse,
  ParseDocumentResponse,
  RagOptions,
  StreamCitationsPayload,
  StreamDonePayload,
  TechReport,
} from "@/types/api";

const API_BASE =
  process.env.NEXT_PUBLIC_API_BASE?.replace(/\/$/, "") || "http://127.0.0.1:3000";

export type ModelRoutingOption =
  | { tier: ModelTier; model?: never }
  | { model: string; tier?: never }
  | { tier?: undefined; model?: undefined };

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers || {}),
    },
  });

  if (!res.ok) {
    let message = `Request failed: ${res.status}`;
    try {
      const err = (await res.json()) as Partial<ApiErrorResponse>;
      if (err?.error?.message) {
        message = err.error.message;
      }
    } catch {
      // fallback to status code message
    }
    throw new Error(message);
  }

  if (res.status === 204) {
    return undefined as unknown as T;
  }

  return res.json();
}

export const api = {
  getAgentRun: (id: string, signal?: AbortSignal) =>
    request<AgentRunSnapshot>(`/api/agent/runs/${encodeURIComponent(id)}`, { signal }),

  decideAgentRun: (
    id: string,
    approvalId: string,
    decision: AgentApprovalDecision,
    tier: ModelTier,
    signal?: AbortSignal,
  ) => request<AgentRunSnapshot>(`/api/agent/runs/${encodeURIComponent(id)}/${decision}`, {
    method: "POST",
    body: JSON.stringify({ approval_id: approvalId, ...(decision === "approve" ? { tier } : {}) }),
    signal,
  }),

  getModels: (signal?: AbortSignal) => request<ModelsInfo>("/api/models", { signal }),

  listConversations: (signal?: AbortSignal) =>
    request<Conversation[]>("/api/conversations", { signal }),

  createConversation: (title?: string) =>
    request<Conversation>("/api/conversations", {
      method: "POST",
      body: JSON.stringify({ title: title?.trim() || undefined }),
    }),

  deleteConversation: (id: string) =>
    request<void>(`/api/conversations/${id}`, {
      method: "DELETE",
    }),

  listMessages: (conversationId: string, limit = 50, signal?: AbortSignal) =>
    request<Message[]>(`/api/conversations/${conversationId}/messages?limit=${limit}`, {
      signal,
    }),

  analyzeTechReport: (
    prompt: string,
    routing?: ModelRoutingOption,
    signal?: AbortSignal
  ) =>
    request<TechReport>("/api/analyze", {
      method: "POST",
      body: JSON.stringify({
        prompt,
        ...(routing?.tier ? { tier: routing.tier } : {}),
        ...(routing?.model ? { model: routing.model } : {}),
      }),
      signal,
    }),

  parseDocument: (filename: string, content: string, signal?: AbortSignal) =>
    request<ParseDocumentResponse>("/api/documents/parse", {
      method: "POST",
      body: JSON.stringify({ filename, content }),
      signal,
    }),

  parseDocumentsBatch: (
    files: Array<{ filename: string; content: string }>,
    signal?: AbortSignal
  ) =>
    request<ParseBatchResponse>("/api/documents/parse-batch", {
      method: "POST",
      body: JSON.stringify({ files }),
      signal,
    }),

  chunkDocument: (payload: ChunkDocumentRequest, signal?: AbortSignal) =>
    request<ChunkDocumentResponse>("/api/documents/chunk", {
      method: "POST",
      body: JSON.stringify(payload),
      signal,
    }),
};

export interface StreamChatCallbacks {
  onCitations?: (payload: StreamCitationsPayload) => void;
  onDelta: (delta: string) => void;
  onDone: (payload: StreamDonePayload) => void;
  onError: (error: Error) => void;
}

export type StreamChatOptions = ModelRoutingOption & {
  signal?: AbortSignal;
  useRag?: boolean;
  rag?: RagOptions;
};

function parseSseBlock(eventBlock: string): { eventType: string; data: string } | null {
  if (!eventBlock.trim()) return null;

  let eventType = "message";
  const dataLines: string[] = [];

  for (const line of eventBlock.split("\n")) {
    if (line.startsWith(":")) {
      // SSE comment / keep-alive
      continue;
    }
    if (line.startsWith("event:")) {
      eventType = line.slice(6).trim();
    } else if (line.startsWith("data:")) {
      const value = line.startsWith("data: ") ? line.slice(6) : line.slice(5);
      dataLines.push(value);
    }
  }

  if (dataLines.length === 0) return null;
  return { eventType, data: dataLines.join("\n") };
}

export async function streamConversationChat(
  conversationId: string,
  prompt: string,
  options: StreamChatOptions,
  callbacks: StreamChatCallbacks
): Promise<void> {
  const url = `${API_BASE}/api/conversations/${conversationId}/chat/stream`;
  const body = {
    prompt,
    ...(options.tier ? { tier: options.tier } : {}),
    ...(options.model ? { model: options.model } : {}),
    ...(options.useRag ? { use_rag: true } : {}),
    ...(options.rag ? { rag: options.rag } : {}),
  };

  let receivedTerminalEvent = false;
  await postAndConsumeSse(
    url,
    body,
    options.signal,
    () => receivedTerminalEvent,
    callbacks.onError,
    (eventBlock) => {
      const parsed = parseSseBlock(eventBlock);
      if (!parsed) return false;

      const { eventType, data } = parsed;
      if (eventType === "citations") {
        try {
          const payload = JSON.parse(data) as StreamCitationsPayload;
          if (Array.isArray(payload.citations)) {
            callbacks.onCitations?.(payload);
          }
        } catch {
          // ignore malformed citations frame
        }
        return false;
      }

      if (eventType === "delta") {
        callbacks.onDelta(parseDeltaPayload(data));
        return false;
      }

      if (eventType === "done") {
        receivedTerminalEvent = true;
        try {
          const payload = JSON.parse(data) as Partial<StreamDonePayload>;
          callbacks.onDone({
            message_id: payload.message_id ?? "",
            citations: Array.isArray(payload.citations) ? payload.citations : undefined,
            referenced_citations: Array.isArray(payload.referenced_citations)
              ? payload.referenced_citations
              : undefined,
          });
        } catch {
          callbacks.onDone({ message_id: "" });
        }
        return true;
      }

      if (eventType === "error") {
        receivedTerminalEvent = true;
        callbacks.onError(new Error(parseSseErrorMessage(data)));
        return true;
      }

      return false;
    }
  );
}

export interface StreamAgentCallbacks {
  onToolCall?: (payload: AgentToolCallEvent) => void;
  onToolResult?: (payload: AgentToolResultEvent) => void;
  onDelta: (delta: string) => void;
  onDone: (payload: AgentStreamDonePayload) => void;
  onError: (error: Error) => void;
}

export type StreamAgentOptions = ModelRoutingOption & {
  signal?: AbortSignal;
  history?: AgentHistoryTurn[];
  systemPrompt?: string;
  maxSteps?: number;
  maxConsecutiveFailures?: number;
  toolTimeoutMs?: number;
};

export async function streamAgentChat(
  prompt: string,
  options: StreamAgentOptions,
  callbacks: StreamAgentCallbacks
): Promise<void> {
  const url = `${API_BASE}/api/agent/chat/stream`;
  const body = {
    prompt,
    ...(options.tier ? { tier: options.tier } : {}),
    ...(options.model ? { model: options.model } : {}),
    ...(options.systemPrompt?.trim() ? { system_prompt: options.systemPrompt.trim() } : {}),
    ...(options.history && options.history.length > 0 ? { history: options.history } : {}),
    ...(options.maxSteps != null ? { max_steps: options.maxSteps } : {}),
    ...(options.maxConsecutiveFailures != null
      ? { max_consecutive_failures: options.maxConsecutiveFailures }
      : {}),
    ...(options.toolTimeoutMs != null ? { tool_timeout_ms: options.toolTimeoutMs } : {}),
  };

  let receivedTerminalEvent = false;
  await postAndConsumeSse(
    url,
    body,
    options.signal,
    () => receivedTerminalEvent,
    callbacks.onError,
    (eventBlock) => {
      const parsed = parseSseBlock(eventBlock);
      if (!parsed) return false;

      const { eventType, data } = parsed;
      if (eventType === "tool_call") {
        try {
          const payload = JSON.parse(data) as AgentToolCallEvent;
          callbacks.onToolCall?.(payload);
        } catch {
          // ignore malformed tool_call frame
        }
        return false;
      }

      if (eventType === "tool_result") {
        try {
          const payload = JSON.parse(data) as AgentToolResultEvent;
          callbacks.onToolResult?.(payload);
        } catch {
          // ignore malformed tool_result frame
        }
        return false;
      }

      if (eventType === "delta") {
        callbacks.onDelta(parseDeltaPayload(data));
        return false;
      }

      if (eventType === "done") {
        receivedTerminalEvent = true;
        try {
          const payload = JSON.parse(data) as Partial<AgentStreamDonePayload>;
          callbacks.onDone({
            steps: typeof payload.steps === "number" ? payload.steps : 1,
            trace: Array.isArray(payload.trace) ? payload.trace : [],
          });
        } catch {
          callbacks.onDone({ steps: 1, trace: [] });
        }
        return true;
      }

      if (eventType === "error") {
        receivedTerminalEvent = true;
        callbacks.onError(new Error(parseSseErrorMessage(data)));
        return true;
      }

      return false;
    }
  );
}

export async function streamAgentRun(
  goal: string,
  tier: ModelTier,
  signal: AbortSignal,
  onEvent: (event: AgentRunEvent) => void,
  onError: (error: Error) => void,
): Promise<void> {
  let terminal = false;
  await postAndConsumeSse(
    `${API_BASE}/api/agent/runs/stream`,
    { goal, tier },
    signal,
    () => terminal,
    onError,
    (block) => {
      const frame = parseSseBlock(block);
      if (!frame) return false;
      const { eventType, data } = frame;
      switch (eventType) {
        case "run_started":
        case "plan":
        case "step_started":
        case "step_completed":
        case "approval_required":
        case "done":
          onEvent({ type: eventType, data: JSON.parse(data) } as AgentRunEvent);
          terminal = eventType === "approval_required" || eventType === "done";
          break;
        case "delta":
          onEvent({ type: "delta", data: parseDeltaPayload(data) });
          break;
        case "error":
          terminal = true;
          onError(new Error(parseSseErrorMessage(data)));
          break;
      }
      return terminal;
    },
  );
}

function parseDeltaPayload(data: string): string {
  try {
    const chunk = JSON.parse(data);
    return typeof chunk === "string" ? chunk : String(chunk);
  } catch {
    return data;
  }
}

function parseSseErrorMessage(data: string): string {
  let errorMsg = "Streaming error occurred";
  try {
    const payload = JSON.parse(data) as Partial<ApiErrorResponse>;
    if (payload?.error?.message) {
      errorMsg = payload.error.message;
    }
  } catch {
    // ignore malformed error JSON
  }
  return errorMsg;
}

async function postAndConsumeSse(
  url: string,
  payload: unknown,
  signal: AbortSignal | undefined,
  didTerminate: () => boolean,
  onError: (error: Error) => void,
  dispatchBlock: (eventBlock: string) => boolean
): Promise<void> {
  let response: Response;
  try {
    response = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal,
    });
  } catch (err: unknown) {
    if (signal?.aborted) return;
    const error = err instanceof Error ? err : new Error(String(err));
    onError(error);
    throw error;
  }

  if (!response.ok) {
    let message = `Stream request failed: ${response.status}`;
    try {
      const err = (await response.json()) as Partial<ApiErrorResponse>;
      if (err?.error?.message) message = err.error.message;
    } catch {
      // ignore
    }
    const error = new Error(message);
    onError(error);
    throw error;
  }

  const reader = response.body?.getReader();
  if (!reader) {
    const error = new Error("No readable stream in response");
    onError(error);
    throw error;
  }

  const decoder = new TextDecoder();
  let buffer = "";

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) {
        buffer += decoder.decode().replace(/\r\n?/g, "\n");
        if (buffer.trim()) {
          dispatchBlock(buffer);
        }
        break;
      }

      buffer += decoder.decode(value, { stream: true }).replace(/\r\n?/g, "\n");
      const events = buffer.split("\n\n");
      buffer = events.pop() ?? "";

      for (const eventBlock of events) {
        if (dispatchBlock(eventBlock)) {
          return;
        }
      }
    }

    if (!didTerminate() && !signal?.aborted) {
      onError(new Error("Stream ended unexpectedly before completion"));
    }
  } catch (err: unknown) {
    if (signal?.aborted) return;
    const error = err instanceof Error ? err : new Error(String(err));
    onError(error);
    throw error;
  } finally {
    reader.releaseLock();
  }
}
