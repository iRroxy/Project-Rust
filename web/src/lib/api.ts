import type {
  AgentApprovalDecision, AgentHistoryTurn, AgentRunEvent, AgentRunSnapshot, AgentStreamDonePayload,
  AgentToolCallEvent, AgentToolResultEvent, AnalyticsOverview, ApiErrorResponse, ApiKeyRecord,
  AuthResponse, BillingIntentRecord, BillingLedgerParams, BillingSummaryResponse, BillingWebhookPayload,
  BillingWebhookResponse, ChunkDocumentRequest, ChunkDocumentResponse, Conversation, CreateApiKeyResponse,
  CreateBillingIntentRequest, CreateBillingIntentResponse, DailyUsageBucket, LoginRequest, MeResponse,
  Message, ModelsInfo, ModelTier, ModelUsageBreakdown, ParseBatchResponse, ParseDocumentResponse,
  QuotaAlertState, RagOptions, RateLimitMeta, RegisterRequest, StreamCitationsPayload, StreamDonePayload,
  TechReport, TokenLedgerPage, ToolUsageBreakdown,
} from "@/types/api";
import { clearAccessToken, getAccessToken } from "@/lib/auth-storage";

export const API_BASE = process.env.NEXT_PUBLIC_API_BASE?.replace(/\/$/, "") || "http://127.0.0.1:3000";
const BILLING_WEBHOOK_PATH = "/api/webhooks/billing";

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
    readonly code?: string,
    readonly retryAfterSecs?: number,
    readonly rateLimit?: RateLimitMeta,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

export const isBillingAlertError = (error: unknown): error is ApiError =>
  error instanceof ApiError && (error.status === 402 || error.status === 429);

type BillingAlertListener = (alert: QuotaAlertState, sessionToken: string | null) => void;
const billingAlertListeners = new Set<BillingAlertListener>();
export function subscribeBillingAlerts(listener: BillingAlertListener): () => void {
  billingAlertListeners.add(listener);
  return () => { billingAlertListeners.delete(listener); };
}

const parseHeaderInt = (v: string | null) => {
  if (v === null || !/^\d+$/.test(v.trim())) return undefined;
  const n = Number(v);
  return Number.isSafeInteger(n) ? n : undefined;
};

function readRateLimitHeaders(headers: Headers, receivedAtMs: number) {
  const retryAfter = headers.get("Retry-After");
  const retryDateMs = retryAfter && /^[a-z]{3,9}[, ]/i.test(retryAfter) ? Date.parse(retryAfter) : NaN;
  const retryAfterSecs = parseHeaderInt(retryAfter)
    ?? (Number.isFinite(retryDateMs) ? Math.max(0, Math.ceil((retryDateMs - receivedAtMs) / 1000)) : undefined);
  const degraded = headers.get("X-RateLimit-Degraded")?.trim().toLowerCase();
  const rateLimit: RateLimitMeta = {
    limit: parseHeaderInt(headers.get("X-RateLimit-Limit")),
    remaining: parseHeaderInt(headers.get("X-RateLimit-Remaining")),
    resetAfterSecs: parseHeaderInt(headers.get("X-RateLimit-Reset")),
    degraded: degraded === "true" || degraded === "false" ? degraded === "true" : undefined,
  };
  return { retryAfterSecs, rateLimit: Object.values(rateLimit).some((v) => v !== undefined) ? rateLimit : undefined };
}

type UnauthorizedHandler = (info: { path: string; hadToken: boolean }) => void;
let unauthorizedHandler: UnauthorizedHandler | null = null;
export function setUnauthorizedHandler(handler: UnauthorizedHandler | null): void { unauthorizedHandler = handler; }

export function buildAuthHeaders(initHeaders?: HeadersInit): Headers {
  const headers = new Headers(initHeaders);
  if (!headers.has("Content-Type")) headers.set("Content-Type", "application/json");
  if (!headers.has("Authorization") && !headers.has("X-API-Key")) {
    const token = getAccessToken();
    if (token) headers.set("Authorization", `Bearer ${token}`);
  }
  return headers;
}

async function responseError(
  res: Response, path: string, sessionToken: string | null, signal?: AbortSignal | null, fallback = "Request failed",
): Promise<ApiError> {
  const now = Date.now();
  const { retryAfterSecs, rateLimit } = readRateLimitHeaders(res.headers, now);
  const err = (await res.json().catch(() => null)) as ApiErrorResponse | null;
  const message = err?.error?.message || `${fallback}: ${res.status}`;
  if (!signal?.aborted && getAccessToken() === sessionToken) {
    if (res.status === 401 && path !== "/api/auth/login" && path !== "/api/auth/register" && path !== BILLING_WEBHOOK_PATH) {
      clearAccessToken();
      unauthorizedHandler?.({ path, hadToken: Boolean(sessionToken) });
    } else if (res.status === 402 || res.status === 429) {
      const delaySecs = retryAfterSecs ?? rateLimit?.resetAfterSecs;
      const alert: QuotaAlertState = res.status === 402
        ? { status: 402, message }
        : { status: 429, message, rateLimit, retryAtMs: delaySecs === undefined ? undefined : now + delaySecs * 1000 };
      for (const listener of billingAlertListeners) listener(alert, sessionToken);
    }
  }
  return new ApiError(message, res.status, err?.error?.code, retryAfterSecs, rateLimit);
}

export type ModelRoutingOption =
  | { tier: ModelTier; model?: never }
  | { model: string; tier?: never }
  | { tier?: undefined; model?: undefined };

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const sessionToken = getAccessToken();
  const res = await fetch(`${API_BASE}${path}`, { ...init, headers: buildAuthHeaders(init?.headers) });
  if (!res.ok) throw await responseError(res, path, sessionToken, init?.signal);
  return res.status === 204 ? (undefined as unknown as T) : res.json();
}

const postJson = <T>(path: string, body: unknown, signal?: AbortSignal, headers?: HeadersInit) =>
  request<T>(path, { method: "POST", body: JSON.stringify(body), signal, headers });

export function isDevBillingWebhookAvailable(): boolean {
  try {
    const url = new URL(API_BASE);
    return ["http:", "https:"].includes(url.protocol) && ["localhost", "127.0.0.1", "[::1]"].includes(url.hostname);
  } catch { return false; }
}

async function simulateDevBillingWebhook(
  intent: Pick<BillingIntentRecord, "id" | "tenant_id" | "package_id">, signal?: AbortSignal,
): Promise<BillingWebhookResponse> {
  if (!isDevBillingWebhookAvailable() || !globalThis.crypto?.subtle) {
    throw new Error("Webhook 模拟需要本地 API 和支持 Web Crypto 的安全上下文。");
  }
  const sessionToken = getAccessToken();
  const payload: BillingWebhookPayload = {
    event_id: `demo_checkout_${intent.id}`, event_type: "checkout.completed", provider: "demo_checkout",
    tenant_id: intent.tenant_id, intent_id: intent.id, package_id: intent.package_id,
  };
  const body = JSON.stringify(payload);
  const ts = Math.floor(Date.now() / 1000);
  const enc = new TextEncoder();
  const secret = process.env.NEXT_PUBLIC_BILLING_WEBHOOK_DEV_SECRET || "dev-only-billing-webhook-secret-change-me-32b";
  const key = await crypto.subtle.importKey("raw", enc.encode(secret), { name: "HMAC", hash: "SHA-256" }, false, ["sign"]);
  const mac = await crypto.subtle.sign("HMAC", key, enc.encode(`${ts}.${body}`));
  const sig = Array.from(new Uint8Array(mac), (b) => b.toString(16).padStart(2, "0")).join("");
  const res = await fetch(`${API_BASE}${BILLING_WEBHOOK_PATH}`, {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-Billing-Signature": `t=${ts},v1=${sig}` },
    body, signal,
  });
  if (!res.ok) throw await responseError(res, BILLING_WEBHOOK_PATH, sessionToken, signal);
  return res.json();
}

export const api = {
  register: (payload: RegisterRequest) => postJson<AuthResponse>("/api/auth/register", payload),
  login: (payload: LoginRequest) => postJson<AuthResponse>("/api/auth/login", payload),
  me: (signal?: AbortSignal) => request<MeResponse>("/api/auth/me", { signal }),
  listApiKeys: (signal?: AbortSignal) => request<ApiKeyRecord[]>("/api/auth/api-keys", { signal }),
  createApiKey: (name: string, signal?: AbortSignal) => postJson<CreateApiKeyResponse>("/api/auth/api-keys", { name }, signal),
  revokeApiKey: (id: string, signal?: AbortSignal) => request<void>(`/api/auth/api-keys/${encodeURIComponent(id)}`, { method: "DELETE", signal }),
  getBillingSummary: (signal?: AbortSignal) => request<BillingSummaryResponse>("/api/billing/summary", { signal, cache: "no-store" }),
  getAnalyticsOverview: (days = 30, signal?: AbortSignal) => request<AnalyticsOverview>(`/api/analytics/overview?days=${encodeURIComponent(days)}`, { signal, cache: "no-store" }),
  getAnalyticsDaily: (days = 30, signal?: AbortSignal) => request<DailyUsageBucket[]>(`/api/analytics/daily?days=${encodeURIComponent(days)}`, { signal, cache: "no-store" }),
  getAnalyticsModels: (days = 30, limit = 20, signal?: AbortSignal) => request<ModelUsageBreakdown[]>(`/api/analytics/models?days=${encodeURIComponent(days)}&limit=${encodeURIComponent(limit)}`, { signal, cache: "no-store" }),
  getAnalyticsTools: (days = 30, limit = 20, signal?: AbortSignal) => request<ToolUsageBreakdown[]>(`/api/analytics/tools?days=${encodeURIComponent(days)}&limit=${encodeURIComponent(limit)}`, { signal, cache: "no-store" }),
  getBillingLedger: ({ limit = 10, offset = 0, entry_type }: BillingLedgerParams = {}, signal?: AbortSignal) => {
    const q = new URLSearchParams({ limit: String(limit), offset: String(offset) });
    if (entry_type) q.set("entry_type", entry_type);
    return request<TokenLedgerPage>(`/api/billing/ledger?${q}`, { signal, cache: "no-store" });
  },
  createBillingIntent: (packageId: string, idempotencyKey: string, signal?: AbortSignal) => {
    const payload: CreateBillingIntentRequest = { package_id: packageId, idempotency_key: idempotencyKey };
    return postJson<CreateBillingIntentResponse>("/api/billing/intents", payload, signal, { "Idempotency-Key": idempotencyKey });
  },
  listBillingIntents: (limit = 20, signal?: AbortSignal) => request<BillingIntentRecord[]>(`/api/billing/intents?limit=${encodeURIComponent(limit)}`, { signal, cache: "no-store" }),
  simulateDevBillingWebhook,
  getAgentRun: (id: string, signal?: AbortSignal) => request<AgentRunSnapshot>(`/api/agent/runs/${encodeURIComponent(id)}`, { signal }),
  decideAgentRun: (id: string, approvalId: string, decision: AgentApprovalDecision, tier: ModelTier, signal?: AbortSignal) =>
    postJson<AgentRunSnapshot>(`/api/agent/runs/${encodeURIComponent(id)}/${decision}`, { approval_id: approvalId, ...(decision === "approve" ? { tier } : {}) }, signal),
  getModels: (signal?: AbortSignal) => request<ModelsInfo>("/api/models", { signal }),
  listConversations: (signal?: AbortSignal) => request<Conversation[]>("/api/conversations", { signal }),
  createConversation: (title?: string, signal?: AbortSignal) => postJson<Conversation>("/api/conversations", { title: title?.trim() || undefined }, signal),
  deleteConversation: (id: string, signal?: AbortSignal) => request<void>(`/api/conversations/${id}`, { method: "DELETE", signal }),
  listMessages: (conversationId: string, limit = 50, signal?: AbortSignal) => request<Message[]>(`/api/conversations/${conversationId}/messages?limit=${limit}`, { signal }),
  analyzeTechReport: (prompt: string, routing?: ModelRoutingOption, signal?: AbortSignal) =>
    postJson<TechReport>("/api/analyze", { prompt, ...(routing?.tier ? { tier: routing.tier } : {}), ...(routing?.model ? { model: routing.model } : {}) }, signal),
  parseDocument: (filename: string, content: string, signal?: AbortSignal) => postJson<ParseDocumentResponse>("/api/documents/parse", { filename, content }, signal),
  parseDocumentsBatch: (files: Array<{ filename: string; content: string }>, signal?: AbortSignal) => postJson<ParseBatchResponse>("/api/documents/parse-batch", { files }, signal),
  chunkDocument: (payload: ChunkDocumentRequest, signal?: AbortSignal) => postJson<ChunkDocumentResponse>("/api/documents/chunk", payload, signal),
};

export interface StreamChatCallbacks {
  onCitations?: (payload: StreamCitationsPayload) => void;
  onDelta: (delta: string) => void;
  onDone: (payload: StreamDonePayload) => void;
  onError: (error: Error) => void;
}
export type StreamChatOptions = ModelRoutingOption & { signal?: AbortSignal; useRag?: boolean; rag?: RagOptions };

function parseSseBlock(eventBlock: string): { eventType: string; data: string } | null {
  if (!eventBlock.trim()) return null;
  let eventType = "message";
  const dataLines: string[] = [];
  for (const line of eventBlock.split("\n")) {
    if (line.startsWith(":")) continue;
    if (line.startsWith("event:")) eventType = line.slice(6).trim();
    else if (line.startsWith("data:")) dataLines.push(line.startsWith("data: ") ? line.slice(6) : line.slice(5));
  }
  return dataLines.length === 0 ? null : { eventType, data: dataLines.join("\n") };
}

function tryParseJson<T>(data: string): T | null {
  try { return JSON.parse(data) as T; } catch { return null; }
}

export async function streamConversationChat(
  conversationId: string, prompt: string, options: StreamChatOptions, callbacks: StreamChatCallbacks,
): Promise<void> {
  const body = {
    prompt,
    ...(options.tier ? { tier: options.tier } : {}),
    ...(options.model ? { model: options.model } : {}),
    ...(options.useRag ? { use_rag: true } : {}),
    ...(options.rag ? { rag: options.rag } : {}),
  };
  let terminal = false;
  await postAndConsumeSse(`/api/conversations/${conversationId}/chat/stream`, body, options.signal, () => terminal, callbacks.onError, (block) => {
    const frame = parseSseBlock(block);
    if (!frame) return false;
    const { eventType, data } = frame;
    if (eventType === "citations") {
      const p = tryParseJson<StreamCitationsPayload>(data);
      if (p && Array.isArray(p.citations)) callbacks.onCitations?.(p);
    } else if (eventType === "delta") {
      callbacks.onDelta(parseDeltaPayload(data));
    } else if (eventType === "done") {
      terminal = true;
      const p = tryParseJson<Partial<StreamDonePayload>>(data);
      callbacks.onDone({
        message_id: p?.message_id ?? "",
        citations: Array.isArray(p?.citations) ? p.citations : undefined,
        referenced_citations: Array.isArray(p?.referenced_citations) ? p.referenced_citations : undefined,
      });
    } else if (eventType === "error") {
      terminal = true;
      callbacks.onError(new Error(parseSseErrorMessage(data)));
    }
    return terminal;
  });
}

export interface StreamAgentCallbacks {
  onToolCall?: (payload: AgentToolCallEvent) => void;
  onToolResult?: (payload: AgentToolResultEvent) => void;
  onDelta: (delta: string) => void;
  onDone: (payload: AgentStreamDonePayload) => void;
  onError: (error: Error) => void;
}
export type StreamAgentOptions = ModelRoutingOption & {
  signal?: AbortSignal; history?: AgentHistoryTurn[]; systemPrompt?: string;
  maxSteps?: number; maxConsecutiveFailures?: number; toolTimeoutMs?: number;
};

export async function streamAgentChat(
  prompt: string, options: StreamAgentOptions, callbacks: StreamAgentCallbacks,
): Promise<void> {
  const body = {
    prompt,
    ...(options.tier ? { tier: options.tier } : {}),
    ...(options.model ? { model: options.model } : {}),
    ...(options.systemPrompt?.trim() ? { system_prompt: options.systemPrompt.trim() } : {}),
    ...(options.history?.length ? { history: options.history } : {}),
    ...(options.maxSteps != null ? { max_steps: options.maxSteps } : {}),
    ...(options.maxConsecutiveFailures != null ? { max_consecutive_failures: options.maxConsecutiveFailures } : {}),
    ...(options.toolTimeoutMs != null ? { tool_timeout_ms: options.toolTimeoutMs } : {}),
  };
  let terminal = false;
  await postAndConsumeSse("/api/agent/chat/stream", body, options.signal, () => terminal, callbacks.onError, (block) => {
    const frame = parseSseBlock(block);
    if (!frame) return false;
    const { eventType, data } = frame;
    if (eventType === "tool_call") {
      const p = tryParseJson<AgentToolCallEvent>(data);
      if (p) callbacks.onToolCall?.(p);
    } else if (eventType === "tool_result") {
      const p = tryParseJson<AgentToolResultEvent>(data);
      if (p) callbacks.onToolResult?.(p);
    } else if (eventType === "delta") {
      callbacks.onDelta(parseDeltaPayload(data));
    } else if (eventType === "done") {
      terminal = true;
      const p = tryParseJson<Partial<AgentStreamDonePayload>>(data);
      callbacks.onDone({ steps: typeof p?.steps === "number" ? p.steps : 1, trace: Array.isArray(p?.trace) ? p.trace : [] });
    } else if (eventType === "error") {
      terminal = true;
      callbacks.onError(new Error(parseSseErrorMessage(data)));
    }
    return terminal;
  });
}

export async function streamAgentRun(
  goal: string, tier: ModelTier, signal: AbortSignal,
  onEvent: (event: AgentRunEvent) => void, onError: (error: Error) => void,
): Promise<void> {
  let terminal = false;
  await postAndConsumeSse("/api/agent/runs/stream", { goal, tier }, signal, () => terminal, onError, (block) => {
    const frame = parseSseBlock(block);
    if (!frame) return false;
    const { eventType, data } = frame;
    if (eventType === "delta") onEvent({ type: "delta", data: parseDeltaPayload(data) });
    else if (eventType === "error") { terminal = true; onError(new Error(parseSseErrorMessage(data))); }
    else if (["run_started", "plan", "step_started", "step_completed", "approval_required", "done"].includes(eventType)) {
      onEvent({ type: eventType, data: JSON.parse(data) } as AgentRunEvent);
      terminal = eventType === "approval_required" || eventType === "done";
    }
    return terminal;
  });
}

function parseDeltaPayload(data: string): string {
  const chunk = tryParseJson<unknown>(data);
  return chunk === null ? data : typeof chunk === "string" ? chunk : String(chunk);
}

function parseSseErrorMessage(data: string): string {
  const payload = tryParseJson<Partial<ApiErrorResponse>>(data);
  return payload?.error?.message || "Streaming error occurred";
}

async function postAndConsumeSse(
  path: string, payload: unknown, signal: AbortSignal | undefined, didTerminate: () => boolean,
  onError: (error: Error) => void, dispatchBlock: (eventBlock: string) => boolean,
): Promise<void> {
  const sessionToken = getAccessToken();
  let response: Response;
  try {
    response = await fetch(`${API_BASE}${path}`, { method: "POST", headers: buildAuthHeaders(), body: JSON.stringify(payload), signal });
  } catch (err: unknown) {
    if (signal?.aborted) return;
    const error = err instanceof Error ? err : new Error(String(err));
    onError(error);
    throw error;
  }
  if (!response.ok) {
    const error = await responseError(response, path, sessionToken, signal, "Stream request failed");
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
  let reachedEof = false;
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) {
        reachedEof = true;
        buffer += decoder.decode().replace(/\r\n?/g, "\n");
        if (buffer.trim()) dispatchBlock(buffer);
        break;
      }
      buffer += decoder.decode(value, { stream: true }).replace(/\r\n?/g, "\n");
      const events = buffer.split("\n\n");
      buffer = events.pop() ?? "";
      for (const block of events) if (dispatchBlock(block)) return;
    }
    if (!didTerminate() && !signal?.aborted) onError(new Error("Stream ended unexpectedly before completion"));
  } catch (err: unknown) {
    if (signal?.aborted) return;
    const error = err instanceof Error ? err : new Error(String(err));
    onError(error);
    throw error;
  } finally {
    if (!reachedEof) void reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}
