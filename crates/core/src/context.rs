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
    rag_preamble_tokens: usize,
    empty_preamble_tokens: usize,
}

impl ContextAssembler {
    pub fn new(config: ContextBudgetConfig) -> Self {
        let counter = TokenCounter::new(config.encoding);
        let rag_preamble_tokens = counter.count(DEFAULT_RAG_PREAMBLE);
        let empty_preamble_tokens = counter.count(EMPTY_CONTEXT_PREAMBLE);
        Self {
            config,
            counter,
            rag_preamble_tokens,
            empty_preamble_tokens,
        }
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
        let empty_preamble_tokens = self.empty_preamble_tokens;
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
        let max_history_tokens = available.saturating_sub(self.rag_preamble_tokens);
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
        let rag_preamble_tokens = self.rag_preamble_tokens;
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
        let window_remaining = system_prompt_budget.saturating_sub(self.rag_preamble_tokens);

        let available_context_budget = cap_override.map_or_else(
            || self.cap_context_budget(window_remaining),
            |cap| window_remaining.min(cap),
        );

        self.assemble_context(
            candidates,
            available_context_budget,
            system_prompt_budget,
            true,
        )
    }

    fn assemble_context(
        &self,
        candidates: &[FusedChunk],
        available_context_budget: usize,
        system_prompt_budget: usize,
        incremental: bool,
    ) -> AssembledContext {
        let preamble_end = DEFAULT_RAG_PREAMBLE.len();
        let mut system_prompt = DEFAULT_RAG_PREAMBLE.to_owned();
        let mut citations = Vec::new();
        let mut truncated_chunks = 0;
        let mut prefix_end = preamble_end;
        let mut prefix_context_tokens = 0;
        let mut prefix_system_tokens = 0;
        let mut last_counts = (0, 0);
        let fits = |(context, system)| {
            context <= available_context_budget && system <= system_prompt_budget
        };

        for candidate in candidates.iter().filter(|_| available_context_budget > 0) {
            let body = candidate.chunk.content.trim();
            if body.is_empty() {
                continue;
            }

            let accepted_end = system_prompt.len();
            if !citations.is_empty() {
                system_prompt.push_str("\n\n");
            }
            let doc_index = citations.len() + 1;
            let meta = extract_provenance(&candidate.chunk.document_id, &candidate.chunk.metadata);
            let header = format_doc_header(doc_index, &meta);
            let number_end = header.find(':').expect("document header contains a colon");
            system_prompt.push_str(&header[..number_end]);

            // Both supported encodings split ASCII digit runs from the following
            // colon. The formatted header gives us a stable BPE boundary, so
            // successive candidates only re-encode the previous and current tails.
            let next_prefix_end = system_prompt.len();
            let (next_context, next_system) = if incremental {
                let added = self.counter.count(&system_prompt[prefix_end..]);
                let system = if citations.is_empty() {
                    self.counter.count(&system_prompt)
                } else {
                    prefix_system_tokens + added
                };
                (prefix_context_tokens + added, system)
            } else {
                (0, 0)
            };
            let count = |prompt: &str| {
                if incremental {
                    let tail = self.counter.count(&prompt[next_prefix_end..]);
                    (next_context + tail, next_system + tail)
                } else {
                    (
                        self.counter.count(&prompt[preamble_end..]),
                        self.counter.count(prompt),
                    )
                }
            };

            system_prompt.push_str(&header[number_end..]);
            system_prompt.push('\n');
            let body_start = system_prompt.len();
            system_prompt.push_str(body);
            let full_counts = count(&system_prompt);
            if fits(full_counts) {
                prefix_end = next_prefix_end;
                prefix_context_tokens = next_context;
                prefix_system_tokens = next_system;
                last_counts = full_counts;
                citations.push(build_citation(
                    doc_index,
                    candidate,
                    meta,
                    body.to_owned(),
                    false,
                ));
                continue;
            }

            let remaining = available_context_budget.saturating_sub(last_counts.0);
            if self.config.allow_partial_last_chunk
                && remaining >= self.config.min_partial_chunk_tokens
            {
                let suffix = "\n...[truncated]";
                system_prompt.truncate(body_start);
                system_prompt.push_str(suffix);
                let mut body_budget =
                    available_context_budget.saturating_sub(count(&system_prompt).0);

                if body_budget >= 8 {
                    loop {
                        let trimmed_body = self.counter.truncate(body, body_budget);
                        if trimmed_body.trim().is_empty() {
                            break;
                        }
                        system_prompt.truncate(body_start);
                        system_prompt.push_str(&trimmed_body);
                        system_prompt.push_str(suffix);
                        let partial_counts = count(&system_prompt);
                        if fits(partial_counts) {
                            last_counts = partial_counts;
                            truncated_chunks += 1;
                            citations.push(build_citation(
                                doc_index,
                                candidate,
                                meta,
                                format!("{trimmed_body}..."),
                                true,
                            ));
                            break;
                        }
                        if body_budget <= 1 {
                            break;
                        }
                        body_budget = body_budget.saturating_sub(2);
                    }
                }
            }

            if truncated_chunks == 0 {
                system_prompt.truncate(accepted_end);
            }
            // Preserve the ranking cutoff at the first overflowing chunk.
            break;
        }

        let dropped_chunks = candidates.len().saturating_sub(citations.len());
        let (context_block, total_context_tokens, total_system_prompt_tokens) =
            if citations.is_empty() {
                system_prompt = EMPTY_CONTEXT_PREAMBLE.to_owned();
                (String::new(), 0, self.empty_preamble_tokens)
            } else {
                let context_block = system_prompt[preamble_end..].to_owned();
                let exact = (
                    self.counter.count(&context_block),
                    self.counter.count(&system_prompt),
                );
                if incremental && exact != last_counts {
                    return self.assemble_context(
                        candidates,
                        available_context_budget,
                        system_prompt_budget,
                        false,
                    );
                }
                (context_block, exact.0, exact.1)
            };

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
    use crate::RetrievedChunk;
    use serde_json::json;

    #[test]
    fn context_assembler_formats_tags_and_enforces_budget() {
        let asm = ContextAssembler::with_defaults();
        let hit = FusedChunk {
            chunk: RetrievedChunk {
                id: "1".into(),
                document_id: "docs/rag.md".into(),
                chunk_index: 0,
                content: "HNSW cosine index".into(),
                metadata: json!({}),
                content_hash: "h".into(),
                token_count: 4,
                score: 0.9,
            },
            vector_rank: Some(1),
            keyword_rank: None,
            vector_score: Some(0.9),
            keyword_score: None,
            rrf_score: 0.016,
            rerank_score: None,
        };
        let res = asm.assemble("How does HNSW work?", 0, &[hit]);
        assert!(res.system_prompt.contains("[Doc 1:"));
        assert!(res.system_prompt.contains("HNSW cosine index"));
        assert_eq!(res.citations.len(), 1);
    }
}
