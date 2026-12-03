const origin = "http://127.0.0.1:3000";
export type BackendStatus = "checking" | "online" | "offline";
export type AuthSession = { kind: "JWT"; token: string } | { kind: "API Key"; key: string };

export class BackendError extends Error {
  constructor(
    readonly kind: "http" | "network" | "timeout" | "response" | "cancelled",
    message: string,
    readonly status?: number,
    readonly code?: string,
  ) {
    super(message);
    this.name = "BackendError";
  }
}

type Json = null | boolean | number | string | Json[] | { [key: string]: Json };
type Dated = { created_at: string; updated_at: string };
type Tenant = Dated & {
  id: string; slug: string; name: string; plan_tier: string;
  token_balance: number; rpm_limit: number; kb_epoch: number;
};
type User = Dated & { id: string; tenant_id: string; email: string; role: "owner" | "admin" | "member" };
type AuthResponse = { access_token: string; token_type: string; expires_in: number; user: User; tenant: Tenant };
export type Identity = { auth_method: "jwt" | "api_key" | "dev_default"; tenant: Tenant; user?: User };
export type ConversationRecord = { id: string; tenant_id: string; title: string | null; created_at: string };
type Citation = {
  index: number; chunk_id: string; document_id: string; title: string; file_path: string; chunk_index: number;
  content: string; line_start?: number; line_end?: number; language?: string;
  rrf_score: number; vector_score?: number; keyword_score?: number; rerank_score?: number; truncated: boolean;
};
export type MessageRecord = {
  id: string; conversation_id: string; role: string; content: string; token_count: number | null; created_at: string;
  client_message_id?: string; citations?: Citation[]; referenced_citations?: number[]; retrieval_meta?: Json;
};
type Run = Dated & {
  id: string; tenant_id: string; goal: string; status: string; state_json: Json; plan_json: Json;
  final_answer: string | null; error_message: string | null;
};
type Step = Dated & {
  id: string; run_id: string; step_id: string; step_index: number; title: string; tool_name: string | null;
  arguments_json: Json; status: string; output: string | null; duration_ms: number;
};
type Approval = {
  id: string; run_id: string; step_id: string; tool_name: string; arguments_json: Json; reason: string;
  status: string; decision_note: string | null; decided_at: string | null; created_at: string;
};
export type AgentRunResponse = { run: Run; steps: Step[]; pending_approval: Approval | null };
export type IngestPayload = {
  filename: string; content: string; document_id?: string; max_tokens?: number; overlap_tokens?: number;
  min_chunk_tokens?: number; encoding?: "cl100k_base" | "o200k_base"; include_context_headers?: boolean;
};
type StoredChunk = Dated & {
  id: string; document_id: string; chunk_index: number; content: string; metadata: Json;
  content_hash: string; token_count: number;
};
type IngestResponse = {
  kb_epoch?: number; document_id: string; filename: string; provider: string; model: string; dimensions: number;
  total_chunks: number; deduplicated_count: number; upserted_rows: number; embedded_chunks: number;
  skipped_unchanged_chunks: number; stale_chunks_deleted: number; total_tokens: number;
  chunk_time_ms: number; embed_time_ms: number; upsert_time_ms: number; total_time_ms: number; chunks: StoredChunk[];
};
type LedgerSummary = {
  total_granted: number; total_purchased: number; total_spent: number; ledger_balance_sum: number;
  total_entries: number; last_activity_at: string | null;
};
type Package = {
  package_id: string; name: string; description: string; target_plan: string;
  rpm_limit: number; tokens_to_grant: number; amount_cents: number; currency: string;
};
export type BillingSummary = {
  tenant_id: string; slug: string; name: string; plan_tier: string; token_balance: number;
  rpm_limit: number; rate_limit_window_secs: number; ledger_summary: LedgerSummary; reconciled: boolean; plans: Package[];
};
type LedgerEntry = {
  id: string; tenant_id: string; user_id: string | null; entry_type: string; delta: number;
  balance_after: number; reference_id: string | null; metadata: Json; created_at: string;
};
export type BillingLedger = { items: LedgerEntry[]; total: number; limit: number; offset: number; has_more: boolean };
export type BillingPackageId = "topup_100k" | "pro_monthly";
export type BillingIntent = Dated & {
  id: string; tenant_id: string; user_id: string | null; idempotency_key: string; package_id: string;
  target_plan: string; tokens_to_grant: number; amount_cents: number; currency: string;
  status: string; completed_at: string | null;
};
type BillingIntentResponse = { intent: BillingIntent; replayed: boolean; package: Package };
type HealthResponse = {
  status: string;
  environment: string;
  system: { app_name: string; version: string; engine: string };
  rate_limiter: { backend: string; healthy: boolean; degraded: boolean; detail?: string };
};

const httpErrors: Record<number, string> = {
  400: "请求无效",
  401: "身份验证失败，请重新连接",
  402: "Token 余额不足",
  403: "当前身份没有权限",
  409: "请求已提交或发生冲突",
  429: "请求过于频繁，请稍后重试",
};

async function request<T>(
  path: string,
  options: { auth?: AuthSession; body?: object; signal?: AbortSignal; timeout?: number } = {},
): Promise<T> {
  const controller = new AbortController();
  const cancel = () => controller.abort();
  const { auth, body, signal, timeout = 15_000 } = options;
  const headers: Record<string, string> = { Accept: "application/json" };
  if (auth?.kind === "JWT") headers.Authorization = `Bearer ${auth.token}`;
  if (auth?.kind === "API Key") headers["X-API-Key"] = auth.key;
  if (body) headers["Content-Type"] = "application/json";

  if (signal?.aborted) cancel();
  else signal?.addEventListener("abort", cancel, { once: true });
  const timer = setTimeout(cancel, timeout);
  try {
    const response = await fetch(origin + path, {
      method: body ? "POST" : "GET",
      headers,
      body: body ? JSON.stringify(body) : undefined,
      signal: controller.signal,
      redirect: "error",
    });

    if (!response.ok) {
      const payload = await response.json().catch(() => null);
      const message = payload?.error?.message ?? payload?.message;
      const detail = typeof message === "string" && message ? ` · ${message}` : "";
      const label = httpErrors[response.status] ?? (response.status >= 500 ? "后端服务错误" : "请求失败");
      throw new BackendError("http", `HTTP ${response.status} · ${label}${detail}`, response.status, payload?.error?.code);
    }

    try {
      return await response.json() as T;
    } catch (error) {
      if (controller.signal.aborted) throw error;
      throw new BackendError("response", "后端响应不是有效 JSON", response.status);
    }
  } catch (error) {
    if (signal?.aborted) throw new BackendError("cancelled", "请求已取消");
    if (controller.signal.aborted) throw new BackendError("timeout", "后端请求超时");
    if (error instanceof BackendError) throw error;
    throw new BackendError("network", "无法连接本地后端（127.0.0.1:3000）");
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener("abort", cancel);
  }
}

const conversationPath = (id: string) => `/api/conversations/${encodeURIComponent(id)}`;

export function probeBackend(signal?: AbortSignal) {
  return request<HealthResponse>("/api/health", { signal, timeout: 2000 });
}
export function login(email: string, password: string) {
  return request<AuthResponse>("/api/auth/login", { body: { email, password } });
}
export function register(email: string, password: string, tenantName: string) {
  return request<AuthResponse>("/api/auth/register", { body: { email, password, workspace_name: tenantName } });
}
export function fetchMe(auth: AuthSession) {
  return request<Identity>("/api/auth/me", { auth });
}
export function listConversations(auth: AuthSession) {
  return request<ConversationRecord[]>("/api/conversations", { auth });
}
export function createConversation(auth: AuthSession, title?: string) {
  return request<ConversationRecord>("/api/conversations", { auth, body: { title } });
}
export function listMessages(auth: AuthSession, id: string) {
  return request<MessageRecord[]>(`${conversationPath(id)}/messages`, { auth });
}
export function sendConversationChat(auth: AuthSession, id: string, prompt: string, messageId: string) {
  return request<MessageRecord>(`${conversationPath(id)}/chat`, {
    auth, body: { prompt, client_message_id: messageId, use_rag: true }, timeout: 120_000,
  });
}
export function startAgentRun(auth: AuthSession, goal: string) {
  return request<AgentRunResponse>("/api/agent/runs", { auth, body: { goal }, timeout: 180_000 });
}
export function ingestDocument(auth: AuthSession, payload: IngestPayload) {
  return request<IngestResponse>("/api/documents/ingest", { auth, body: payload, timeout: 120_000 });
}
export function fetchBillingSummary(auth: AuthSession) {
  return request<BillingSummary>("/api/billing/summary", { auth });
}
export function fetchBillingLedger(auth: AuthSession, filter: string, offset: number) {
  const params = [];
  if (filter !== "all") params.push(`entry_type=${encodeURIComponent(filter)}`);
  if (offset > 0) params.push(`offset=${encodeURIComponent(offset)}`);
  return request<BillingLedger>(`/api/billing/ledger${params.length ? "?" + params.join("&") : ""}`, { auth });
}
export function fetchBillingIntent(auth: AuthSession, id: string) {
  return request<BillingIntent>(`/api/billing/intents/${encodeURIComponent(id)}`, { auth });
}
export function createBillingIntent(auth: AuthSession, packageId: BillingPackageId, idempotencyKey: string = crypto.randomUUID()) {
  return request<BillingIntentResponse>("/api/billing/intents", {
    auth, body: { package_id: packageId, idempotency_key: idempotencyKey },
  });
}

export async function requestReply(prompt: string, signal: AbortSignal): Promise<string | null> {
  try {
    const body = await request<{ reply: string }>("/api/chat", { body: { prompt }, signal, timeout: 8000 });
    return body?.reply?.trim() || null;
  } catch {
    return null;
  }
}
