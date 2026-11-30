use crate::llm::ChatMessage;
use crate::provider::{ModelProvider, ModelProviderExt, ModelSelection};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tracing::{debug, warn};

/// Default number of recent conversation turns passed to the query rewriter.
pub const DEFAULT_REWRITE_HISTORY_TURNS: usize = 6;
/// Default maximum characters retained per history message when building the rewrite prompt.
pub const DEFAULT_REWRITE_MAX_TURN_CHARS: usize = 400;
/// Default timeout for query rewriting before falling back to the original user query.
pub const DEFAULT_REWRITE_TIMEOUT: Duration = Duration::from_secs(5);

const QUERY_REWRITE_INSTRUCTIONS: &str = "You are a search query rewriter and retrieval router for a technical RAG knowledge base.\n\
Given recent conversation history (if any) and the user's latest message, produce:\n\
1. `intent`: `retrieve` if answering benefits from searching documentation or code (technical questions, follow-ups about prior topics, lookups), \
or `direct_answer` if it is purely conversational (greetings, thanks, acknowledgements, or text reformatting/summarization of the chat itself that needs no external sources).\n\
2. `standalone_query`: When `intent` is `retrieve`, rewrite the latest user message into a concise, self-contained search query by resolving pronouns and implicit references from history, \
preserving exact identifiers, filenames, error codes, and technical terms without inventing facts. If already self-contained or `direct_answer`, keep it concise and faithful to the user's message.\n\
3. `reason`: Optional brief rationale (under 20 words).";

/// Routing decision indicating whether knowledge-base retrieval should run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RetrievalIntent {
    /// Query the hybrid knowledge base before generating the response.
    Retrieve,
    /// Skip knowledge-base retrieval and let the LLM answer directly.
    DirectAnswer,
}

/// Structured LLM output schema for multi-turn query rewriting and intent routing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct QueryRewriteDecision {
    pub intent: RetrievalIntent,
    pub standalone_query: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// Outcome returned by [`QueryRewriter::rewrite`] with safe fallback telemetry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QueryRewriteOutcome {
    pub original_query: String,
    /// Query to pass to hybrid retrieval (falls back to `original_query` on error/timeout/blank output).
    pub effective_query: String,
    pub intent: RetrievalIntent,
    /// True when `effective_query` differs from `original_query`.
    pub rewritten: bool,
    /// True when the rewriter timed out or errored and fell back to `original_query` with `Retrieve`.
    pub fallback_used: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    pub elapsed_ms: f64,
}

/// Tuning parameters for [`QueryRewriter`].
#[derive(Debug, Clone)]
pub struct QueryRewriterConfig {
    /// Maximum number of recent history turns forwarded to the rewriter.
    pub max_history_turns: usize,
    /// Maximum characters retained per history turn (truncated on UTF-8 char boundaries).
    pub max_turn_chars: usize,
    /// Hard wall-clock deadline before degrading gracefully to the original query.
    pub timeout: Duration,
    /// When true, bypasses the LLM call if conversation history is empty (useful for rewrite-only mode).
    pub skip_when_no_history: bool,
}

impl Default for QueryRewriterConfig {
    fn default() -> Self {
        Self {
            max_history_turns: DEFAULT_REWRITE_HISTORY_TURNS,
            max_turn_chars: DEFAULT_REWRITE_MAX_TURN_CHARS,
            timeout: DEFAULT_REWRITE_TIMEOUT,
            skip_when_no_history: false,
        }
    }
}

impl QueryRewriterConfig {
    pub fn with_max_history_turns(mut self, turns: usize) -> Self {
        self.max_history_turns = turns;
        self
    }

    pub fn with_max_turn_chars(mut self, max_chars: usize) -> Self {
        self.max_turn_chars = max_chars;
        self
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    pub fn with_skip_when_no_history(mut self, skip: bool) -> Self {
        self.skip_when_no_history = skip;
        self
    }
}

/// Multi-turn RAG query rewriter and retrieval intent router backed by structured LLM output.
#[derive(Clone)]
pub struct QueryRewriter {
    llm: Arc<dyn ModelProvider>,
    config: QueryRewriterConfig,
}

impl QueryRewriter {
    pub fn new(llm: Arc<dyn ModelProvider>, config: QueryRewriterConfig) -> Self {
        Self { llm, config }
    }

    pub fn with_defaults(llm: Arc<dyn ModelProvider>) -> Self {
        Self::new(llm, QueryRewriterConfig::default())
    }

    /// Rewrite `query` into a self-contained retrieval query and classify [`RetrievalIntent`].
    ///
    /// Never fails the caller: on timeout, upstream failure, or empty output it logs a warning
    /// and safely falls back to `RetrievalIntent::Retrieve` with the original trimmed query.
    pub async fn rewrite(
        &self,
        query: &str,
        history: &[ChatMessage<'_>],
        selection: ModelSelection<'_>,
    ) -> QueryRewriteOutcome {
        let started = Instant::now();
        let trimmed = query.trim();
        if trimmed.is_empty() || (self.config.skip_when_no_history && history.is_empty()) {
            return QueryRewriteOutcome {
                original_query: trimmed.to_string(),
                effective_query: trimmed.to_string(),
                intent: RetrievalIntent::Retrieve,
                rewritten: false,
                fallback_used: false,
                reason: None,
                elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
            };
        }

        let prompt = build_rewrite_prompt(
            trimmed,
            history,
            self.config.max_history_turns,
            self.config.max_turn_chars,
        );

        let outcome = tokio::time::timeout(
            self.config.timeout,
            self.llm
                .generate_structured::<QueryRewriteDecision>(&prompt, selection),
        )
        .await;

        let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;

        match outcome {
            Ok(Ok(decision)) => {
                let candidate = decision.standalone_query.trim();
                let effective = if candidate.is_empty() {
                    trimmed.to_string()
                } else {
                    candidate.to_string()
                };
                let rewritten = effective != trimmed;
                let reason = decision
                    .reason
                    .map(|r| r.trim().to_string())
                    .filter(|r| !r.is_empty());

                debug!(
                    intent = ?decision.intent,
                    rewritten,
                    elapsed_ms,
                    "Completed RAG query rewrite and intent routing"
                );

                QueryRewriteOutcome {
                    original_query: trimmed.to_string(),
                    effective_query: effective,
                    intent: decision.intent,
                    rewritten,
                    fallback_used: false,
                    reason,
                    elapsed_ms,
                }
            }
            Ok(Err(error)) => {
                warn!(
                    error = %error,
                    elapsed_ms,
                    "Query rewrite failed; falling back to original query"
                );
                fallback_outcome(trimmed, elapsed_ms)
            }
            Err(_) => {
                warn!(
                    timeout_ms = self.config.timeout.as_millis() as u64,
                    elapsed_ms, "Query rewrite timed out; falling back to original query"
                );
                fallback_outcome(trimmed, elapsed_ms)
            }
        }
    }
}

fn fallback_outcome(trimmed_query: &str, elapsed_ms: f64) -> QueryRewriteOutcome {
    QueryRewriteOutcome {
        original_query: trimmed_query.to_string(),
        effective_query: trimmed_query.to_string(),
        intent: RetrievalIntent::Retrieve,
        rewritten: false,
        fallback_used: true,
        reason: None,
        elapsed_ms,
    }
}

fn build_rewrite_prompt(
    query: &str,
    history: &[ChatMessage<'_>],
    max_history_turns: usize,
    max_turn_chars: usize,
) -> String {
    let recent_start = history.len().saturating_sub(max_history_turns);
    let recent = &history[recent_start..];

    let mut prompt = String::from(QUERY_REWRITE_INSTRUCTIONS);
    prompt.push_str("\n\n");
    if !recent.is_empty() {
        prompt.push_str("### Recent Conversation History\n");
        for turn in recent {
            prompt.push_str(turn.role);
            prompt.push_str(": ");
            prompt.push_str(&truncate_chars(turn.content.trim(), max_turn_chars));
            prompt.push('\n');
        }
        prompt.push('\n');
    }
    prompt.push_str("### Latest User Message\n");
    prompt.push_str(query);
    prompt
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let mut chars = text.chars();
    let prefix: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{prefix}...")
    } else {
        prefix
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::{BoxFuture, ModelSelectionError, TokenStream};
    use anyhow::bail;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct StubRewriterLlm {
        reply: Result<serde_json::Value, &'static str>,
        delay: Duration,
        calls: AtomicUsize,
        captured_prompt: Mutex<Option<String>>,
    }

    impl StubRewriterLlm {
        fn ok(json_value: serde_json::Value) -> Self {
            Self {
                reply: Ok(json_value),
                delay: Duration::ZERO,
                calls: AtomicUsize::new(0),
                captured_prompt: Mutex::new(None),
            }
        }

        fn err(msg: &'static str) -> Self {
            Self {
                reply: Err(msg),
                delay: Duration::ZERO,
                calls: AtomicUsize::new(0),
                captured_prompt: Mutex::new(None),
            }
        }

        fn with_delay(mut self, delay: Duration) -> Self {
            self.delay = delay;
            self
        }
    }

    impl ModelProvider for StubRewriterLlm {
        fn resolve_model(
            &self,
            _selection: ModelSelection<'_>,
        ) -> Result<String, ModelSelectionError> {
            Ok("stub-rewriter-model".to_string())
        }

        fn chat_completion<'a>(
            &'a self,
            _messages: &'a [ChatMessage<'a>],
            _selection: ModelSelection<'a>,
        ) -> BoxFuture<'a, anyhow::Result<String>> {
            Box::pin(async { bail!("unused in rewrite tests") })
        }

        fn chat_stream<'a>(
            &'a self,
            _messages: &'a [ChatMessage<'a>],
            _selection: ModelSelection<'a>,
        ) -> BoxFuture<'a, anyhow::Result<TokenStream>> {
            Box::pin(async { bail!("unused in rewrite tests") })
        }

        fn structured_completion<'a>(
            &'a self,
            prompt: &'a str,
            _schema: &'a serde_json::Value,
            _selection: ModelSelection<'a>,
        ) -> BoxFuture<'a, anyhow::Result<serde_json::Value>> {
            Box::pin(async move {
                self.calls.fetch_add(1, Ordering::SeqCst);
                *self.captured_prompt.lock().unwrap() = Some(prompt.to_string());
                if !self.delay.is_zero() {
                    tokio::time::sleep(self.delay).await;
                }
                match &self.reply {
                    Ok(value) => Ok(value.clone()),
                    Err(e) => bail!("{e}"),
                }
            })
        }
    }

    #[tokio::test]
    async fn rewrites_followup_query_using_recent_history_and_truncates_utf8_safely() {
        let llm = Arc::new(StubRewriterLlm::ok(serde_json::json!({
            "result": {
                "intent": "retrieve",
                "standalone_query": "pgvector HNSW m and ef_construction default values",
                "reason": "Resolved pronoun from prior turn"
            }
        })));
        let rewriter = QueryRewriter::new(
            llm.clone(),
            QueryRewriterConfig::default()
                .with_max_history_turns(2)
                .with_max_turn_chars(16),
        );
        let history = [
            ChatMessage {
                role: "user",
                content: "very old turn that should be excluded",
            },
            ChatMessage {
                role: "user",
                content: "介绍一下 PostgreSQL pgvector HNSW 索引结构与参数",
            },
            ChatMessage {
                role: "assistant",
                content: "HNSW 索引支持余弦距离检索。",
            },
        ];

        let outcome = rewriter
            .rewrite(
                "它的 m 和 ef_construction 默认值是多少？",
                &history,
                ModelSelection::Default,
            )
            .await;

        assert_eq!(outcome.intent, RetrievalIntent::Retrieve);
        assert_eq!(
            outcome.effective_query,
            "pgvector HNSW m and ef_construction default values"
        );
        assert!(outcome.rewritten);
        assert!(!outcome.fallback_used);
        assert_eq!(
            outcome.reason.as_deref(),
            Some("Resolved pronoun from prior turn")
        );

        let sent = llm.captured_prompt.lock().unwrap().clone().unwrap();
        assert!(!sent.contains("very old turn"));
        assert!(sent.contains("介绍一下 PostgreSQL ..."));
        assert!(sent.contains("HNSW 索引支持余弦距离检索。"));
    }

    #[tokio::test]
    async fn routes_conversational_message_to_direct_answer() {
        let llm = Arc::new(StubRewriterLlm::ok(serde_json::json!({
            "result": {
                "intent": "direct_answer",
                "standalone_query": "谢谢，讲得很清楚",
                "reason": "Pure acknowledgement"
            }
        })));
        let rewriter = QueryRewriter::with_defaults(llm);

        let outcome = rewriter
            .rewrite("谢谢，讲得很清楚", &[], ModelSelection::Default)
            .await;

        assert_eq!(outcome.intent, RetrievalIntent::DirectAnswer);
        assert_eq!(outcome.effective_query, "谢谢，讲得很清楚");
        assert!(!outcome.rewritten);
        assert!(!outcome.fallback_used);
    }

    #[tokio::test]
    async fn falls_back_safely_on_error_timeout_and_blank_query() {
        // 1. Upstream failure falls back to Retrieve + original query.
        let err_rewriter = QueryRewriter::with_defaults(Arc::new(StubRewriterLlm::err("boom")));
        let err_outcome = err_rewriter
            .rewrite("How does RRF work?", &[], ModelSelection::Default)
            .await;
        assert_eq!(err_outcome.intent, RetrievalIntent::Retrieve);
        assert_eq!(err_outcome.effective_query, "How does RRF work?");
        assert!(err_outcome.fallback_used);
        assert!(!err_outcome.rewritten);

        // 2. Timeout falls back cleanly without blocking caller.
        let slow_llm = Arc::new(
            StubRewriterLlm::ok(serde_json::json!({
                "result": {
                    "intent": "direct_answer",
                    "standalone_query": "never used"
                }
            }))
            .with_delay(Duration::from_millis(200)),
        );
        let timeout_rewriter = QueryRewriter::new(
            slow_llm,
            QueryRewriterConfig::default().with_timeout(Duration::from_millis(20)),
        );
        let timed_out = timeout_rewriter
            .rewrite("Explain pgvector", &[], ModelSelection::Default)
            .await;
        assert_eq!(timed_out.intent, RetrievalIntent::Retrieve);
        assert_eq!(timed_out.effective_query, "Explain pgvector");
        assert!(timed_out.fallback_used);

        // 3. Blank standalone_query falls back to original query without marking fallback_used.
        let blank_llm = Arc::new(StubRewriterLlm::ok(serde_json::json!({
            "result": {
                "intent": "retrieve",
                "standalone_query": "   "
            }
        })));
        let blank_outcome = QueryRewriter::with_defaults(blank_llm)
            .rewrite("SQLSTATE 21000", &[], ModelSelection::Default)
            .await;
        assert_eq!(blank_outcome.effective_query, "SQLSTATE 21000");
        assert!(!blank_outcome.rewritten);
        assert!(!blank_outcome.fallback_used);
    }

    #[tokio::test]
    async fn skips_llm_when_configured_and_no_history_exists() {
        let llm = Arc::new(StubRewriterLlm::err("should not be called"));
        let rewriter = QueryRewriter::new(
            llm.clone(),
            QueryRewriterConfig::default().with_skip_when_no_history(true),
        );

        let outcome = rewriter
            .rewrite("What is HNSW?", &[], ModelSelection::Default)
            .await;

        assert_eq!(llm.calls.load(Ordering::SeqCst), 0);
        assert_eq!(outcome.intent, RetrievalIntent::Retrieve);
        assert_eq!(outcome.effective_query, "What is HNSW?");
        assert!(!outcome.fallback_used);
    }
}
