export type ModelTier = "fast" | "reasoning";

export interface Conversation {
  id: string;
  tenant_id?: string;
  title: string | null;
  created_at: string;
}

export type TenantRole = "owner" | "admin" | "member";
export type AuthMethod = "jwt" | "api_key" | "dev_default";

export interface TenantRecord {
  id: string;
  slug: string;
  name: string;
  plan_tier: string;
  token_balance: number;
  rpm_limit: number;
  created_at: string;
  updated_at: string;
}

export interface UserRecord {
  id: string;
  tenant_id: string;
  email: string;
  role: TenantRole;
  created_at: string;
  updated_at: string;
}

export interface AuthResponse {
  access_token: string;
  token_type: string;
  expires_in: number;
  user: UserRecord;
  tenant: TenantRecord;
}

export interface MeResponse {
  auth_method: AuthMethod;
  tenant: TenantRecord;
  user?: UserRecord;
}

export interface ApiKeyRecord {
  id: string;
  tenant_id: string;
  user_id: string;
  name: string;
  key_prefix: string;
  revoked_at: string | null;
  last_used_at: string | null;
  created_at: string;
}

export interface CreateApiKeyResponse {
  api_key: string;
  key: ApiKeyRecord;
}

export interface BillingPackageInfo {
  package_id: string;
  name: string;
  description: string;
  target_plan: string;
  rpm_limit: number;
  tokens_to_grant: number;
  amount_cents: number;
  currency: string;
}

export interface TokenLedgerSummary {
  total_granted: number;
  total_purchased: number;
  total_spent: number;
  ledger_balance_sum: number;
  total_entries: number;
  last_activity_at: string | null;
}

export interface BillingSummaryResponse {
  tenant_id: string;
  slug: string;
  name: string;
  plan_tier: string;
  token_balance: number;
  rpm_limit: number;
  rate_limit_window_secs: number;
  ledger_summary: TokenLedgerSummary;
  reconciled: boolean;
  plans: BillingPackageInfo[];
}

export type TokenLedgerEntryType = "grant" | "reserve" | "commit" | "refund" | "purchase" | "adjustment";

export interface TokenLedgerEntry {
  id: string;
  tenant_id: string;
  user_id: string | null;
  entry_type: TokenLedgerEntryType;
  delta: number;
  balance_after: number;
  reference_id: string | null;
  metadata: unknown;
  created_at: string;
}

export interface BillingLedgerParams {
  limit?: number;
  offset?: number;
  entry_type?: TokenLedgerEntryType;
}

export interface TokenLedgerPage {
  items: TokenLedgerEntry[];
  total: number;
  limit: number;
  offset: number;
  has_more: boolean;
}

export interface BillingIntentRecord {
  id: string;
  tenant_id: string;
  user_id: string | null;
  idempotency_key: string;
  package_id: string;
  target_plan: string;
  tokens_to_grant: number;
  amount_cents: number;
  currency: string;
  status: string;
  completed_at: string | null;
  created_at: string;
  updated_at: string;
}

export interface CreateBillingIntentRequest {
  package_id: string;
  idempotency_key: string;
}

export interface CreateBillingIntentResponse {
  intent: BillingIntentRecord;
  replayed: boolean;
  package: BillingPackageInfo;
}

export interface BillingWebhookPayload {
  event_id: string;
  event_type: "checkout.completed";
  provider: "demo_checkout";
  tenant_id: string;
  intent_id: string;
  package_id: string;
}

export interface BillingWebhookResponse {
  status: "processed" | "duplicate";
  duplicate: boolean;
  event_id: string;
  tenant_id: string;
  plan_tier: string;
  rpm_limit: number;
  token_balance: number;
  tokens_granted: number;
  intent_status: string | null;
}

export interface RateLimitMeta {
  limit?: number;
  remaining?: number;
  resetAfterSecs?: number;
  degraded?: boolean;
}

export type QuotaAlertState =
  | { status: 402; message: string }
  | { status: 429; message: string; retryAtMs?: number; rateLimit?: RateLimitMeta };

export interface RegisterRequest {
  email: string;
  password: string;
  workspace_name?: string;
  slug?: string;
}

export interface LoginRequest {
  email: string;
  password: string;
}

export interface CitationMeta {
  index: number;
  chunk_id: string;
  document_id: string;
  title: string;
  file_path: string;
  chunk_index: number;
  content: string;
  line_start?: number;
  line_end?: number;
  language?: string;
  rrf_score: number;
  vector_score?: number;
  keyword_score?: number;
  rerank_score?: number;
  truncated: boolean;
}

export interface RagRetrievalMeta {
  total_context_tokens: number;
  available_context_budget: number;
  dropped_chunks: number;
  truncated_chunks: number;
  vector_candidates: number;
  keyword_candidates: number;
  retrieval_time_ms: number;
  rerank_time_ms?: number;
  rewritten_query?: string;
  retrieval_skipped?: boolean;
}

export interface StreamCitationsPayload extends RagRetrievalMeta {
  citations: CitationMeta[];
}

export interface RagOptions {
  top_k?: number;
  min_similarity?: number;
  document_id?: string;
  max_context_tokens?: number;
  rrf_k?: number;
  rewrite_query?: boolean;
  auto_route?: boolean;
  rerank?: boolean;
}

export interface Message {
  id: string;
  conversation_id: string;
  role: "system" | "user" | "assistant";
  content: string;
  token_count: number | null;
  created_at: string;
  citations?: CitationMeta[];
  referenced_citations?: number[];
  retrieval_meta?: RagRetrievalMeta;
  tool_calls?: ToolCallTraceItem[];
  agent_steps?: number;
}

export interface ModelTiersInfo {
  fast: string;
  reasoning?: string;
}

export interface ModelsInfo {
  default_tier: ModelTier;
  tiers: ModelTiersInfo;
  models: string[];
}

export interface TechReport {
  summary: string;
  pros: string[];
  cons: string[];
  score: number;
}

export interface StreamDonePayload {
  message_id: string;
  citations?: CitationMeta[];
  referenced_citations?: number[];
}

export interface ApiErrorResponse {
  error: {
    code: string;
    message: string;
  };
}

// --- Month 2: Rust Document & AST Parser Types ---

export interface CodeBlock {
  language: string | null;
  code: string;
}

export interface MarkdownSection {
  level: number;
  title: string;
  breadcrumbs: string[];
  content: string;
  code_blocks: CodeBlock[];
}

export interface ParsedMarkdown {
  title: string | null;
  sections: MarkdownSection[];
  total_chars: number;
}

export type SupportedLanguage = "rust" | "typescript" | "tsx" | "python";

export type SymbolKind =
  | "function"
  | "method"
  | "struct"
  | "enum"
  | "trait"
  | "impl"
  | "class"
  | "interface"
  | "type_alias";

export interface CodeSymbol {
  name: string;
  kind: SymbolKind;
  start_line: number;
  end_line: number;
  start_byte: number;
  end_byte: number;
  docstring: string | null;
  signature: string;
  source: string;
}

export interface ParsedCode {
  language: SupportedLanguage;
  symbols: CodeSymbol[];
  total_lines: number;
  total_chars: number;
}

export type DocumentContent =
  | ({ kind: "markdown" } & ParsedMarkdown)
  | ({ kind: "code" } & ParsedCode)
  | { kind: "plain_text"; content: string; total_chars: number };

export interface ParsedDocument {
  path: string;
  size_bytes: number;
  content_hash: string;
  content: DocumentContent;
}

export interface UnitFingerprint {
  unit_key: string;
  hash: string;
}

export interface DocumentFingerprint {
  path: string;
  content_hash: string;
  unit_hashes: UnitFingerprint[];
}

export interface ParseDocumentResponse {
  document: ParsedDocument;
  fingerprint: DocumentFingerprint;
  parse_time_ms: number;
}

export interface ParseBatchItem {
  document: ParsedDocument;
  fingerprint: DocumentFingerprint;
}

export interface ParseBatchFailure {
  filename: string;
  error: string;
}

export interface ParseBatchResponse {
  parsed: ParseBatchItem[];
  failed: ParseBatchFailure[];
  total_bytes: number;
  elapsed_ms: number;
}

// --- Month 2 (Week 6): Semantic & AST Chunker Types ---

export type TokenizerEncoding = "cl100k_base" | "o200k_base";

export type ChunkKind = "markdown" | "code" | "plain_text";

export interface ByteRange {
  start: number;
  end: number;
}

export interface LineRange {
  start: number;
  end: number;
}

export interface ChunkMetadata {
  file_path: string;
  kind: ChunkKind;
  language: SupportedLanguage | null;
  module_path: string | null;
  breadcrumbs: string[];
  heading_level: number | null;
  symbol_name: string | null;
  parent_symbol: string | null;
  symbol_kind: SymbolKind | null;
  byte_range: ByteRange;
  line_range: LineRange | null;
  encoding: TokenizerEncoding;
}

export interface DocumentChunk {
  chunk_id: string;
  file_id: string;
  chunk_index: number;
  content: string;
  raw_content: string;
  token_count: number;
  content_hash: string;
  metadata: ChunkMetadata;
}

export interface ChunkDocumentRequest {
  filename: string;
  content: string;
  max_tokens?: number;
  overlap_tokens?: number;
  min_chunk_tokens?: number;
  encoding?: TokenizerEncoding;
  include_context_headers?: boolean;
}

export interface ChunkDocumentResponse {
  chunks: DocumentChunk[];
  total_chunks: number;
  total_tokens: number;
  avg_tokens: number;
  chunk_time_ms: number;
}

// --- Month 3 (Week 10): Streaming Agent Tool-Calling Types ---

export type ToolCallStatus = "running" | "succeeded" | "retrying" | "failed";

export interface AgentToolCallEvent {
  step: number;
  call_id: string;
  tool_name: string;
  arguments_raw: string;
}

export interface AgentToolResultEvent {
  step: number;
  call_id: string;
  tool_name: string;
  status: "succeeded" | "retrying" | "failed";
  output_preview: string;
  duration_ms: number;
}

export interface ToolCallTraceItem {
  step: number;
  call_id: string;
  tool_name: string;
  arguments_raw: string;
  status: ToolCallStatus;
  output_preview?: string;
  duration_ms?: number;
  consecutive_failures?: number;
}

export interface AgentStreamDonePayload {
  steps: number;
  trace: ToolCallTraceItem[];
}

export interface AgentHistoryTurn {
  role: "user" | "assistant";
  content: string;
}

export interface AgentPlan {
  plan_id: string;
  steps: { id: string; title: string; tool_name?: string | null; depends_on: string[] }[];
}

export type AgentRunStatus = "idle" | "planning" | "executing" | "reflecting" |
  "awaiting_approval" | "completed" | "failed" | "cancelled";

export interface AgentRunStep {
  step_id: string;
  status: "running" | "awaiting_approval" | "completed" | "failed" | "rejected";
  output?: string | null;
  duration_ms?: number;
  parallel?: boolean;
}

export interface AgentApproval {
  run_id: string;
  approval_id: string;
  step_id: string;
  tool_name: string;
  arguments: unknown;
  reason: string;
}

export interface AgentRunSnapshot {
  run: {
    id: string;
    goal: string;
    status: AgentRunStatus;
    plan_json: AgentPlan | null;
    final_answer: string | null;
    error_message: string | null;
  };
  steps: AgentRunStep[];
  pending_approval: (Omit<AgentApproval, "approval_id" | "arguments"> & {
    id: string;
    arguments_json: unknown;
  }) | null;
}

export type AgentApprovalDecision = "approve" | "reject";

export type AgentRunEvent =
  | { type: "run_started"; data: { run_id: string } }
  | { type: "plan"; data: AgentPlan }
  | { type: "step_started"; data: { step_id: string; parallel: boolean } }
  | { type: "step_completed"; data: AgentRunStep }
  | { type: "approval_required"; data: AgentApproval }
  | { type: "delta"; data: string }
  | { type: "done"; data: { run_id: string; status: AgentRunStatus; reason?: string } };

export interface AnalyticsOverview {
  window_days: number;
  total_requests: number;
  successful_requests: number;
  error_requests: number;
  total_input_tokens: number;
  total_output_tokens: number;
  total_tokens: number;
  cache_eligible_requests: number;
  cache_hits: number;
  cache_misses: number;
  cache_bypasses: number;
  cache_hit_rate: number;
  saved_tokens: number;
  p50_latency_ms: number;
  p95_latency_ms: number;
  avg_latency_ms: number;
  estimated_cost_micros: number;
  estimated_saved_cost_micros: number;
  estimated_cost_usd: number;
  estimated_saved_cost_usd: number;
  current_token_balance: number;
  plan_tier: string;
}

export interface DailyUsageBucket {
  day: string;
  requests: number;
  input_tokens: number;
  output_tokens: number;
  total_tokens: number;
  cache_hits: number;
  cache_misses: number;
  saved_tokens: number;
  p95_latency_ms: number;
  estimated_cost_micros: number;
  estimated_saved_cost_micros: number;
  estimated_cost_usd: number;
  estimated_saved_cost_usd: number;
}

export interface ModelUsageBreakdown {
  model: string;
  tier: string;
  total_requests: number;
  input_tokens: number;
  output_tokens: number;
  total_tokens: number;
  cache_hits: number;
  cache_misses: number;
  cache_hit_rate: number;
  saved_tokens: number;
  p50_latency_ms: number;
  p95_latency_ms: number;
  estimated_cost_micros: number;
  estimated_saved_cost_micros: number;
  estimated_cost_usd: number;
  estimated_saved_cost_usd: number;
}

export interface ToolUsageBreakdown {
  tool_name: string;
  total_calls: number;
  completed_calls: number;
  failed_calls: number;
  rejected_calls: number;
  awaiting_approval_calls: number;
  success_rate: number;
  avg_duration_ms: number;
  p95_duration_ms: number;
}
