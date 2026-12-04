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
