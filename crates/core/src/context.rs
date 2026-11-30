use crate::llm::ChatMessage;
use crate::rrf::FusedChunk;
use ai_parser::{TokenCounter, TokenizerEncoding};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Default model context window assumed when no explicit limit is supplied.
pub const DEFAULT_CONTEXT_WINDOW_TOKENS: usize = 8192;
/// Default token headroom reserved for the assistant's completion output.
pub const DEFAULT_RESERVED_RESPONSE_TOKENS: usize = 1024;
/// Default per-message chat framing overhead (role + delimiters).
pub const CHAT_MESSAGE_FRAMING_TOKENS: usize = 6;
/// Minimum remaining budget required before attempting to include a truncated trailing chunk.
pub const DEFAULT_MIN_PARTIAL_CHUNK_TOKENS: usize = 32;

const DEFAULT_RAG_PREAMBLE: &str = "You are a precise technical AI assistant. \
Answer the user's question using the retrieved reference documents below whenever relevant. \
Cite specific supporting documents inline using footnote markers like [^1], [^2] matching the [Doc N: ...] labels. \
If the provided documents do not contain enough evidence, state clearly what is missing rather than fabricating details.\n\n\
### Retrieved Reference Context\n";

const EMPTY_CONTEXT_PREAMBLE: &str = "You are a helpful technical AI assistant. \
No relevant knowledge-base documents matched the query within the current context budget; \
answer carefully from general knowledge and note when verification against source documents is recommended.";

/// Structured citation metadata for each chunk injected into the RAG prompt.
///
/// Designed to flow directly into SSE citation events (Day 56) and frontend
/// source-preview drawers (Day 57).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CitationMeta {
    /// 1-based citation index matching `[Doc N: ...]` and inline `[^N]` markers.
    pub index: usize,
    pub chunk_id: String,
    pub document_id: String,
    /// Human-readable title derived from file path, Markdown breadcrumbs, or AST symbol.
    pub title: String,
    pub file_path: String,
    pub chunk_index: i32,
    /// Exact text snippet injected into the prompt context.
    pub content: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub line_start: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub line_end: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    pub rrf_score: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vector_score: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub keyword_score: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rerank_score: Option<f64>,
    /// True if this chunk was clipped at a UTF-8 safe BPE boundary to fit the remaining budget.
    pub truncated: bool,
}

/// Token budget policy for [`ContextAssembler`].
#[derive(Debug, Clone)]
pub struct ContextBudgetConfig {
    /// Total model context window (prompt + completion) in BPE tokens.
    pub context_window_tokens: usize,
    /// Tokens reserved for the LLM's generated response.
    pub reserved_response_tokens: usize,
    /// Optional explicit upper bound on the retrieved RAG context block itself.
    pub max_context_tokens: Option<usize>,
    /// Minimum remaining tokens required to include a truncated final chunk.
    pub min_partial_chunk_tokens: usize,
    /// Whether the last chunk that overflows the remaining budget may be truncated to fit.
    pub allow_partial_last_chunk: bool,
    /// BPE tokenizer vocabulary used to enforce exact token counts.
    pub encoding: TokenizerEncoding,
}

impl Default for ContextBudgetConfig {
    fn default() -> Self {
        Self {
            context_window_tokens: DEFAULT_CONTEXT_WINDOW_TOKENS,
            reserved_response_tokens: DEFAULT_RESERVED_RESPONSE_TOKENS,
            max_context_tokens: None,
            min_partial_chunk_tokens: DEFAULT_MIN_PARTIAL_CHUNK_TOKENS,
            allow_partial_last_chunk: true,
            encoding: TokenizerEncoding::Cl100kBase,
        }
    }
}

impl ContextBudgetConfig {
    pub fn with_context_window(mut self, tokens: usize) -> Self {
        self.context_window_tokens = tokens;
        self
    }

    pub fn with_reserved_response(mut self, tokens: usize) -> Self {
        self.reserved_response_tokens = tokens;
        self
    }

    pub fn with_max_context_tokens(mut self, tokens: usize) -> Self {
        self.max_context_tokens = Some(tokens);
        self
    }

    pub fn with_encoding(mut self, encoding: TokenizerEncoding) -> Self {
        self.encoding = encoding;
        self
    }

    pub fn with_partial_last_chunk(mut self, enabled: bool) -> Self {
        self.allow_partial_last_chunk = enabled;
        self
    }

    pub fn with_min_partial_chunk_tokens(mut self, tokens: usize) -> Self {
        self.min_partial_chunk_tokens = tokens;
        self
    }
}

/// Assembled RAG prompt context with exact BPE accounting and 1-based citation metadata.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AssembledContext {
    /// Complete system prompt ready to prepend to LLM chat messages.
    pub system_prompt: String,
    /// Formatted `[Doc N: Title]` context block alone (empty if no chunks fit).
    pub context_block: String,
    /// Ordered 1-based citations corresponding strictly to the injected `[Doc N: ...]` blocks.
    pub citations: Vec<CitationMeta>,
    /// Available token budget computed for `context_block` after accounting for preamble, query, history, and response reserve.
    pub available_context_budget: usize,
    /// Exact BPE token count of `context_block`.
    pub total_context_tokens: usize,
    /// Exact BPE token count of `system_prompt`.
    pub total_system_prompt_tokens: usize,
    /// Number of lower-priority candidates omitted because budget was exhausted.
    pub dropped_chunks: usize,
    /// Number of included chunks whose body was truncated to fit remaining budget.
    pub truncated_chunks: usize,
}

/// Token-budget aware RAG prompt context assembler.
///
/// Consumes RRF-ranked [`FusedChunk`] candidates in priority order, formats each chunk
/// with traceable `[Doc N: Title]` provenance headers, and guarantees via [`TokenCounter`]
/// (Day 38) that injected context never overflows the model's context window.
#[derive(Debug, Clone)]
pub struct ContextAssembler {
    config: ContextBudgetConfig,
    counter: TokenCounter,
}

impl ContextAssembler {
    pub fn new(config: ContextBudgetConfig) -> Self {
        let counter = TokenCounter::new(config.encoding);
        Self { config, counter }
    }

    pub fn with_defaults() -> Self {
        Self::new(ContextBudgetConfig::default())
    }

    pub fn config(&self) -> &ContextBudgetConfig {
        &self.config
    }

    pub fn token_counter(&self) -> TokenCounter {
        self.counter
    }

    /// Count BPE tokens across a conversation history slice (including per-message framing overhead).
    pub fn count_messages_tokens(&self, messages: &[ChatMessage<'_>]) -> usize {
        messages
            .iter()
            .map(|msg| {
                self.counter
                    .count(msg.content)
                    .saturating_add(CHAT_MESSAGE_FRAMING_TOKENS)
            })
            .sum()
    }

    fn fit_history_within<'history, 'text>(
        &self,
        history: &'history [ChatMessage<'text>],
        max_history_tokens: usize,
    ) -> &'history [ChatMessage<'text>] {
        let mut remaining = max_history_tokens;
        let mut start = history.len();
        for message in history.iter().rev() {
            let tokens = self
                .counter
                .count(message.content)
                .saturating_add(CHAT_MESSAGE_FRAMING_TOKENS);
            let Some(next_remaining) = remaining.checked_sub(tokens) else {
                break;
            };
            remaining = next_remaining;
            start -= 1;
        }
        if start > 0 {
            while history
                .get(start)
                .is_some_and(|message| message.role == "assistant")
            {
                start += 1;
            }
        }
        &history[start..]
    }

    fn available_after_query(&self, user_query: &str) -> Option<(usize, usize)> {
        let available = self
            .config
            .context_window_tokens
            .checked_sub(self.reserved_prompt_tokens(user_query))?;
        let empty_preamble_tokens = self.counter.count(EMPTY_CONTEXT_PREAMBLE);
        (available >= empty_preamble_tokens).then_some((available, empty_preamble_tokens))
    }

    fn cap_context_budget(&self, window_remaining: usize) -> usize {
        self.config
            .max_context_tokens
            .map_or(window_remaining, |cap| window_remaining.min(cap))
    }

    /// Keep the newest history that fits alongside the current prompt and response reserve.
    /// Returns `None` when the current prompt cannot fit even without history or retrieved text.
    pub fn fit_history<'history, 'text>(
        &self,
        user_query: &str,
        history: &'history [ChatMessage<'text>],
    ) -> Option<&'history [ChatMessage<'text>]> {
        let (available, _) = self.available_after_query(user_query)?;
        let max_history_tokens = available.saturating_sub(self.counter.count(DEFAULT_RAG_PREAMBLE));
        Some(self.fit_history_within(history, max_history_tokens))
    }

    /// Budget both conversation history and retrieved context within the model context window.
    /// Reserves space for retrieved chunks first so long histories cannot starve RAG sources,
    /// while still expanding RAG into unused history headroom when `max_context_tokens` allows.
    pub fn assemble_with_history<'history, 'text>(
        &self,
        user_query: &str,
        history: &'history [ChatMessage<'text>],
        candidates: &[FusedChunk],
    ) -> Option<(&'history [ChatMessage<'text>], AssembledContext)> {
        let (available, empty_preamble_tokens) = self.available_after_query(user_query)?;
        let rag_preamble_tokens = self.counter.count(DEFAULT_RAG_PREAMBLE);
        let shared_budget = available.saturating_sub(rag_preamble_tokens);
        if candidates.is_empty() || shared_budget == 0 {
            let max_history = if candidates.is_empty() {
                available.saturating_sub(empty_preamble_tokens)
            } else {
                0
            };
            let kept_history = self.fit_history_within(history, max_history);
            let history_tokens = self.count_messages_tokens(kept_history);
            return Some((
                kept_history,
                self.assemble(user_query, history_tokens, candidates),
            ));
        }

        let protected_cap = self.cap_context_budget(shared_budget / 2).max(
            self.config
                .max_context_tokens
                .map_or(0, |cap| cap.min(shared_budget)),
        );
        let pass1 = self.assemble_with_cap(user_query, 0, candidates, Some(protected_cap));
        let kept_history = self.fit_history_within(
            history,
            available.saturating_sub(pass1.total_system_prompt_tokens),
        );
        let history_tokens = self.count_messages_tokens(kept_history);
        let expanded_cap = self.cap_context_budget(
            available
                .saturating_sub(history_tokens)
                .saturating_sub(rag_preamble_tokens),
        );

        let assembled = if (pass1.dropped_chunks > 0 || pass1.truncated_chunks > 0)
            && expanded_cap > pass1.available_context_budget
        {
            self.assemble(user_query, history_tokens, candidates)
        } else {
            pass1
        };

        Some((kept_history, assembled))
    }

    fn reserved_prompt_tokens(&self, user_query: &str) -> usize {
        self.config
            .reserved_response_tokens
            .saturating_add(self.counter.count(user_query))
            .saturating_add(2 * CHAT_MESSAGE_FRAMING_TOKENS)
    }

    /// Assemble a grounded RAG system prompt and aligned citation list within strict BPE token budget.
    ///
    /// - `user_query`: The current user question (its exact BPE tokens are subtracted from the window).
    /// - `history_tokens`: Token count already consumed by prior conversation turns.
    /// - `candidates`: RRF-ranked chunks ordered from highest priority to lowest.
    pub fn assemble(
        &self,
        user_query: &str,
        history_tokens: usize,
        candidates: &[FusedChunk],
    ) -> AssembledContext {
        self.assemble_with_cap(user_query, history_tokens, candidates, None)
    }

    fn assemble_with_cap(
        &self,
        user_query: &str,
        history_tokens: usize,
        candidates: &[FusedChunk],
        cap_override: Option<usize>,
    ) -> AssembledContext {
        let system_prompt_budget = self.config.context_window_tokens.saturating_sub(
            self.reserved_prompt_tokens(user_query)
                .saturating_add(history_tokens),
        );
        let window_remaining =
            system_prompt_budget.saturating_sub(self.counter.count(DEFAULT_RAG_PREAMBLE));

        let available_context_budget = cap_override.map_or_else(
            || self.cap_context_budget(window_remaining),
            |cap| window_remaining.min(cap),
        );

        if candidates.is_empty() || available_context_budget == 0 {
            let system_prompt = EMPTY_CONTEXT_PREAMBLE.to_string();
            let total_system_prompt_tokens = self.counter.count(&system_prompt);
            return AssembledContext {
                system_prompt,
                context_block: String::new(),
                citations: Vec::new(),
                available_context_budget,
                total_context_tokens: 0,
                total_system_prompt_tokens,
                dropped_chunks: candidates.len(),
                truncated_chunks: 0,
            };
        }

        let fits_context = |block: &str| {
            self.counter.count(block) <= available_context_budget
                && self
                    .counter
                    .count(&format!("{DEFAULT_RAG_PREAMBLE}{block}"))
                    <= system_prompt_budget
        };

        let mut context_block = String::new();
        let mut citations = Vec::new();
        let mut truncated_chunks = 0_usize;

        for candidate in candidates {
            let doc_index = citations.len() + 1;
            let meta = extract_provenance(&candidate.chunk.document_id, &candidate.chunk.metadata);
            let header = format_doc_header(doc_index, &meta);
            let body = candidate.chunk.content.trim();
            if body.is_empty() {
                continue;
            }

            let separator = if context_block.is_empty() { "" } else { "\n\n" };
            let full_segment = format!("{separator}{header}\n{body}");
            let candidate_block = format!("{context_block}{full_segment}");
            if fits_context(&candidate_block) {
                context_block = candidate_block;
                citations.push(build_citation(
                    doc_index,
                    candidate,
                    meta,
                    body.to_string(),
                    false,
                ));
                continue;
            }

            // Full chunk overflows remaining budget. Optionally clip it cleanly if meaningful space remains.
            if self.config.allow_partial_last_chunk {
                let current_tokens = self.counter.count(&context_block);
                let remaining = available_context_budget.saturating_sub(current_tokens);
                if remaining >= self.config.min_partial_chunk_tokens {
                    let prefix = format!("{context_block}{separator}{header}\n");
                    let suffix = "\n...[truncated]";
                    let fixed_with_prefix = self.counter.count(&format!("{prefix}{suffix}"));
                    let body_budget = available_context_budget.saturating_sub(fixed_with_prefix);

                    if body_budget >= 8 {
                        let clipped_body = self.counter.truncate(body, body_budget);
                        if !clipped_body.trim().is_empty() {
                            // Re-verify merged BPE count (boundary tokens can merge or split by 1-2 tokens).
                            let mut trimmed_body = clipped_body;
                            let mut merged = format!("{prefix}{trimmed_body}{suffix}");
                            let mut step_budget = body_budget;
                            while !fits_context(&merged) && step_budget > 1 {
                                step_budget = step_budget.saturating_sub(2);
                                trimmed_body = self.counter.truncate(body, step_budget);
                                merged = format!("{prefix}{trimmed_body}{suffix}");
                            }

                            if !trimmed_body.trim().is_empty() && fits_context(&merged) {
                                context_block = merged;
                                truncated_chunks += 1;
                                citations.push(build_citation(
                                    doc_index,
                                    candidate,
                                    meta,
                                    format!("{trimmed_body}..."),
                                    true,
                                ));
                            }
                        }
                    }
                }
            }

            // Preserve RRF priority order: stop once the first overflowing chunk is handled.
            break;
        }

        let dropped_chunks = candidates.len().saturating_sub(citations.len());
        let total_context_tokens = self.counter.count(&context_block);

        let system_prompt = if citations.is_empty() {
            EMPTY_CONTEXT_PREAMBLE.to_string()
        } else {
            format!("{DEFAULT_RAG_PREAMBLE}{context_block}")
        };
        let total_system_prompt_tokens = self.counter.count(&system_prompt);

        AssembledContext {
            system_prompt,
            context_block,
            citations,
            available_context_budget,
            total_context_tokens,
            total_system_prompt_tokens,
            dropped_chunks,
            truncated_chunks,
        }
    }
}

struct ExtractedProvenance {
    file_path: String,
    title: String,
    line_start: Option<usize>,
    line_end: Option<usize>,
    language: Option<String>,
}

fn extract_provenance(document_id: &str, metadata: &Value) -> ExtractedProvenance {
    let file_path = metadata
        .get("file_path")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(document_id)
        .to_string();

    let breadcrumbs: Vec<&str> = metadata
        .get("breadcrumbs")
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();

    let symbol_name = metadata
        .get("symbol_name")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty());
    let parent_symbol = metadata
        .get("parent_symbol")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty());

    let line_start = metadata
        .get("line_range")
        .and_then(|lr| lr.get("start"))
        .and_then(Value::as_u64)
        .map(|n| n as usize);
    let line_end = metadata
        .get("line_range")
        .and_then(|lr| lr.get("end"))
        .and_then(Value::as_u64)
        .map(|n| n as usize);

    let language = metadata
        .get("language")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(str::to_string);

    let mut title = file_path.clone();
    if !breadcrumbs.is_empty() {
        title.push_str(" > ");
        title.push_str(&breadcrumbs.join(" > "));
    } else if let Some(sym) = symbol_name {
        title.push_str(" :: ");
        if let Some(parent) = parent_symbol {
            title.push_str(parent);
            title.push_str("::");
        }
        title.push_str(sym);
    }

    ExtractedProvenance {
        file_path,
        title,
        line_start,
        line_end,
        language,
    }
}

fn format_doc_header(doc_index: usize, meta: &ExtractedProvenance) -> String {
    match (meta.line_start, meta.line_end) {
        (Some(start), Some(end)) => format!("[Doc {doc_index}: {} (L{start}-L{end})]", meta.title),
        _ => format!("[Doc {doc_index}: {}]", meta.title),
    }
}

fn build_citation(
    index: usize,
    candidate: &FusedChunk,
    meta: ExtractedProvenance,
    content: String,
    truncated: bool,
) -> CitationMeta {
    CitationMeta {
        index,
        chunk_id: candidate.chunk.id.clone(),
        document_id: candidate.chunk.document_id.clone(),
        title: meta.title,
        file_path: meta.file_path,
        chunk_index: candidate.chunk.chunk_index,
        content,
        line_start: meta.line_start,
        line_end: meta.line_end,
        language: meta.language,
        rrf_score: candidate.rrf_score,
        vector_score: candidate.vector_score,
        keyword_score: candidate.keyword_score,
        rerank_score: candidate.rerank_score,
        truncated,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hybrid_search::RetrievedChunk;
    use serde_json::json;

    fn make_fused(
        id: &str,
        doc: &str,
        content: &str,
        metadata: Value,
        rrf_score: f64,
    ) -> FusedChunk {
        FusedChunk {
            chunk: RetrievedChunk {
                id: id.to_string(),
                document_id: doc.to_string(),
                chunk_index: 0,
                content: content.to_string(),
                metadata,
                content_hash: format!("hash-{id}"),
                token_count: 0,
                score: rrf_score,
            },
            rrf_score,
            vector_rank: Some(1),
            keyword_rank: Some(1),
            vector_score: Some(0.91),
            keyword_score: Some(0.82),
            rerank_score: None,
        }
    }

    #[test]
    fn formats_doc_tags_and_extracts_breadcrumbs_and_ast_line_ranges() {
        let assembler = ContextAssembler::with_defaults();
        let candidates = vec![
            make_fused(
                "c1",
                "docs/rag.md",
                "pgvector HNSW index uses m=16 and ef_construction=64.",
                json!({
                    "file_path": "docs/rag.md",
                    "breadcrumbs": ["RAG Engine", "Vector Index"],
                    "line_range": { "start": 12, "end": 18 }
                }),
                0.032,
            ),
            make_fused(
                "c2",
                "crates/core/src/rrf.rs",
                "pub fn rrf_merge(v: &[Chunk], k: usize) -> Vec<FusedChunk>",
                json!({
                    "file_path": "crates/core/src/rrf.rs",
                    "language": "rust",
                    "symbol_name": "rrf_merge",
                    "line_range": { "start": 48, "end": 85 }
                }),
                0.025,
            ),
        ];

        let assembled = assembler.assemble("How does HNSW + RRF work?", 0, &candidates);
        assert_eq!(assembled.citations.len(), 2);
        assert_eq!(assembled.dropped_chunks, 0);
        assert_eq!(assembled.truncated_chunks, 0);

        assert!(
            assembled
                .context_block
                .contains("[Doc 1: docs/rag.md > RAG Engine > Vector Index (L12-L18)]")
        );
        assert!(
            assembled
                .context_block
                .contains("[Doc 2: crates/core/src/rrf.rs :: rrf_merge (L48-L85)]")
        );
        assert!(assembled.system_prompt.contains("[^1]"));
        assert_eq!(assembled.citations[0].index, 1);
        assert_eq!(assembled.citations[0].line_start, Some(12));
        assert_eq!(assembled.citations[0].line_end, Some(18));
        assert_eq!(assembled.citations[1].index, 2);
        assert_eq!(assembled.citations[1].language.as_deref(), Some("rust"));
    }

    #[test]
    fn enforces_strict_token_budget_and_truncates_or_drops_low_rank_chunks() {
        let long_body =
            "PostgreSQL pgvector cosine similarity search with HNSW graph traversal. ".repeat(40);
        let candidates = vec![
            make_fused(
                "top1",
                "docs/top1.md",
                "Top priority fact: RRF smoothing constant k defaults to 60.",
                json!({ "file_path": "docs/top1.md" }),
                0.033,
            ),
            make_fused(
                "top2",
                "docs/top2.md",
                &long_body,
                json!({ "file_path": "docs/top2.md" }),
                0.020,
            ),
            make_fused(
                "top3",
                "docs/top3.md",
                "Lowest priority chunk that must be dropped once budget is exhausted.",
                json!({ "file_path": "docs/top3.md" }),
                0.010,
            ),
        ];

        // Cap context block tightly at 90 tokens: top1 fits completely, top2 truncates cleanly, top3 drops.
        let assembler = ContextAssembler::new(
            ContextBudgetConfig::default()
                .with_context_window(4096)
                .with_reserved_response(512)
                .with_max_context_tokens(90)
                .with_min_partial_chunk_tokens(24),
        );

        let assembled = assembler.assemble("Explain RRF and pgvector", 120, &candidates);
        assert!(
            assembled.total_context_tokens <= 90,
            "context tokens {} exceeded cap 90",
            assembled.total_context_tokens
        );
        assert_eq!(assembled.citations.len(), 2);
        assert_eq!(assembled.citations[0].chunk_id, "top1");
        assert!(!assembled.citations[0].truncated);
        assert_eq!(assembled.citations[1].chunk_id, "top2");
        assert!(assembled.citations[1].truncated);
        assert_eq!(assembled.truncated_chunks, 1);
        assert_eq!(assembled.dropped_chunks, 1);
        assert!(assembled.context_block.contains("...[truncated]"));

        // With partial truncation disabled, only top1 fits and both top2/top3 are dropped.
        let strict_assembler = ContextAssembler::new(
            ContextBudgetConfig::default()
                .with_context_window(4096)
                .with_reserved_response(512)
                .with_max_context_tokens(90)
                .with_partial_last_chunk(false),
        );
        let strict_res = strict_assembler.assemble("Explain RRF and pgvector", 120, &candidates);
        assert_eq!(strict_res.citations.len(), 1);
        assert_eq!(strict_res.citations[0].chunk_id, "top1");
        assert_eq!(strict_res.dropped_chunks, 2);
        assert_eq!(strict_res.truncated_chunks, 0);
        assert!(strict_res.total_context_tokens <= 90);
    }

    #[test]
    fn guarantees_total_prompt_never_exceeds_context_window_with_cjk_and_history() {
        let chinese_chunk = "Rust 混合检索引擎结合 pgvector 向量检索与 PostgreSQL 全文倒排索引，通过 RRF 重排实现高精度溯源引用。".repeat(30);
        let candidates = vec![make_fused(
            "cn-1",
            "docs/zh_guide.md",
            &chinese_chunk,
            json!({ "file_path": "docs/zh_guide.md" }),
            0.032,
        )];

        let window = 512;
        let reserved = 128;
        let history = [
            ChatMessage {
                role: "user",
                content: "之前的对话历史消息一：介绍一下系统架构。",
            },
            ChatMessage {
                role: "assistant",
                content: "系统采用 Axum + SQLx + pgvector 架构。",
            },
        ];

        let assembler = ContextAssembler::new(
            ContextBudgetConfig::default()
                .with_context_window(window)
                .with_reserved_response(reserved)
                .with_encoding(TokenizerEncoding::O200kBase),
        );
        let history_tokens = assembler.count_messages_tokens(&history);
        let query = "请详细说明混合检索与 RRF 重排流程。";
        let query_tokens = assembler.token_counter().count(query) + CHAT_MESSAGE_FRAMING_TOKENS;

        let assembled = assembler.assemble(query, history_tokens, &candidates);
        assert_eq!(assembled.citations.len(), 1);
        assert!(assembled.citations[0].truncated);

        let total_used = assembled.total_system_prompt_tokens
            + CHAT_MESSAGE_FRAMING_TOKENS
            + history_tokens
            + query_tokens
            + reserved;
        assert!(
            total_used <= window,
            "total prompt + reserve ({total_used}) exceeded context window ({window})"
        );
    }

    #[test]
    fn handles_exhausted_window_and_empty_candidates_gracefully() {
        let assembler = ContextAssembler::new(
            ContextBudgetConfig::default()
                .with_context_window(256)
                .with_reserved_response(256),
        );
        let candidates = vec![make_fused(
            "c1",
            "docs/a.md",
            "Some content",
            json!({}),
            0.03,
        )];

        let exhausted = assembler.assemble("hi", 50, &candidates);
        assert_eq!(exhausted.available_context_budget, 0);
        assert!(exhausted.citations.is_empty());
        assert_eq!(exhausted.dropped_chunks, 1);
        assert!(exhausted.context_block.is_empty());

        let empty = ContextAssembler::with_defaults().assemble("hi", 0, &[]);
        assert!(empty.citations.is_empty());
        assert_eq!(empty.dropped_chunks, 0);
    }

    fn msg<'a>(role: &'a str, content: &'a str) -> ChatMessage<'a> {
        ChatMessage { role, content }
    }

    #[test]
    fn fit_history_enforces_query_budget_and_trims_orphaned_assistants() {
        let assembler = ContextAssembler::new(
            ContextBudgetConfig::default()
                .with_context_window(256)
                .with_reserved_response(64),
        );
        assert!(assembler.fit_history(&"token ".repeat(260), &[]).is_none());

        // Window between EMPTY_CONTEXT_PREAMBLE and DEFAULT_RAG_PREAMBLE still fits prompt, with 0 history.
        let counter = assembler.token_counter();
        let empty_len = counter.count(EMPTY_CONTEXT_PREAMBLE);
        assert!(empty_len < counter.count(DEFAULT_RAG_PREAMBLE));
        let tight = ContextAssembler::new(
            ContextBudgetConfig::default()
                .with_context_window(empty_len + 2 * CHAT_MESSAGE_FRAMING_TOKENS + 8)
                .with_reserved_response(0),
        );
        assert!(
            tight
                .fit_history("hi", &[msg("user", "short question")])
                .expect("query should still fit when empty preamble fits")
                .is_empty()
        );

        let long_earlier = "very long earlier question ".repeat(30);
        let multi_history = [
            msg("user", &long_earlier),
            msg("assistant", "orphaned reply 1"),
            msg("assistant", "orphaned reply 2"),
            msg("user", "recent question"),
            msg("assistant", "recent reply"),
        ];
        let trimmed = assembler
            .fit_history("follow up", &multi_history)
            .expect("recent turns should fit");
        let roles_and_contents: Vec<_> = trimmed.iter().map(|m| (m.role, m.content)).collect();
        assert_eq!(
            roles_and_contents,
            [("user", "recent question"), ("assistant", "recent reply")]
        );

        let small_history = [msg("user", "hello"), msg("assistant", "world")];
        assert_eq!(
            ContextAssembler::with_defaults()
                .fit_history("next?", &small_history)
                .unwrap()
                .len(),
            2
        );
    }

    #[test]
    fn assemble_with_history_prevents_long_history_from_starving_rag_context() {
        let assembler = ContextAssembler::new(
            ContextBudgetConfig::default()
                .with_context_window(1024)
                .with_reserved_response(128),
        );
        let chunk_text =
            "Rust RRF merges pgvector cosine similarity and tsvector GIN keyword rankings. "
                .repeat(6);
        let candidates = vec![
            make_fused(
                "c1",
                "docs/rag.md",
                &chunk_text,
                json!({ "file_path": "docs/rag.md" }),
                0.032,
            ),
            make_fused(
                "c2",
                "docs/hnsw.md",
                &chunk_text,
                json!({ "file_path": "docs/hnsw.md" }),
                0.028,
            ),
        ];

        let long_turns: Vec<String> = (0..10)
            .map(|i| format!("Turn {i}: {}", "detailed history context ".repeat(14)))
            .collect();
        let long_history: Vec<_> = long_turns
            .iter()
            .enumerate()
            .map(|(i, content)| msg(if i % 2 == 0 { "user" } else { "assistant" }, content))
            .collect();

        let (kept, assembled) = assembler
            .assemble_with_history("How does RRF work?", &long_history, &candidates)
            .expect("query should fit");
        assert!(
            !assembled.citations.is_empty(),
            "long history must not starve RAG citations"
        );
        assert!(assembled.system_prompt.contains("[Doc 1:"));

        let total_used = assembled.total_system_prompt_tokens
            + CHAT_MESSAGE_FRAMING_TOKENS
            + assembler.count_messages_tokens(kept)
            + assembler.token_counter().count("How does RRF work?")
            + CHAT_MESSAGE_FRAMING_TOKENS
            + 128;
        assert!(total_used <= 1024);

        let capped_assembler = ContextAssembler::new(
            ContextBudgetConfig::default()
                .with_context_window(1024)
                .with_reserved_response(128)
                .with_max_context_tokens(100),
        );
        let (_, assembled_capped) = capped_assembler
            .assemble_with_history("How does RRF work?", &long_history, &candidates)
            .unwrap();
        assert!(!assembled_capped.citations.is_empty());
        assert!(assembled_capped.total_context_tokens <= 100);

        let large_body =
            "PostgreSQL pgvector HNSW vector search index tuning parameters. ".repeat(20);
        let large_candidates = vec![
            make_fused("l1", "docs/l1.md", &large_body, json!({}), 0.03),
            make_fused("l2", "docs/l2.md", &large_body, json!({}), 0.02),
            make_fused("l3", "docs/l3.md", &large_body, json!({}), 0.01),
        ];
        let (_, expanded) = assembler
            .assemble_with_history(
                "Explain HNSW",
                &[msg("user", "short prior question")],
                &large_candidates,
            )
            .unwrap();
        let available = 1024 - assembler.reserved_prompt_tokens("Explain HNSW");
        let shared_budget = available - assembler.token_counter().count(DEFAULT_RAG_PREAMBLE);
        assert!(expanded.total_context_tokens > shared_budget / 2);

        let (kept_no_rag, empty_rag) = assembler
            .assemble_with_history("No docs query", &long_history, &[])
            .unwrap();
        assert!(empty_rag.citations.is_empty());
        assert!(kept_no_rag.len() >= kept.len());
    }
}
