use ai_core::{ModelProvider, ModelProviderExt, ModelSelection};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::Semaphore;
use tokio::task::JoinSet;
use tracing::warn;

/// Structured LLM-as-a-Judge evaluation verdict for faithfulness and relevance (1–5 scale).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct JudgeVerdict {
    /// 1 = fabricated/unsupported claims, 5 = fully grounded in the provided context.
    #[schemars(range(min = 1, max = 5))]
    pub faithfulness: u8,
    /// 1 = off-topic, 5 = directly and completely answers the user query.
    #[schemars(range(min = 1, max = 5))]
    pub answer_relevance: u8,
    #[serde(default)]
    pub supported_claims: Vec<String>,
    #[serde(default)]
    pub unsupported_claims: Vec<String>,
    pub rationale: String,
}

/// Input payload for scoring a single RAG response via [`LlmJudge`].
#[derive(Debug, Clone)]
pub struct JudgeInput {
    pub case_id: String,
    pub query: String,
    pub answer: String,
    pub context: String,
    pub ground_truth: Option<String>,
}

/// Per-case result emitted by [`LlmJudge::score_batch`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JudgeOutcome {
    pub case_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verdict: Option<JudgeVerdict>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    pub elapsed_ms: f64,
}

/// Concurrency-bounded structured `LLM-as-a-Judge` scorer.
#[derive(Clone)]
pub struct LlmJudge {
    llm: Arc<dyn ModelProvider>,
    semaphore: Arc<Semaphore>,
    timeout: Duration,
}

impl LlmJudge {
    pub fn new(llm: Arc<dyn ModelProvider>, max_concurrency: usize, timeout: Duration) -> Self {
        Self {
            llm,
            semaphore: Arc::new(Semaphore::new(max_concurrency.max(1))),
            timeout,
        }
    }

    pub fn with_defaults(llm: Arc<dyn ModelProvider>) -> Self {
        Self::new(llm, 4, Duration::from_secs(20))
    }

    /// Score all inputs concurrently up to `max_concurrency`, preserving input order.
    pub async fn score_batch(
        &self,
        inputs: Vec<JudgeInput>,
        selection: ModelSelection<'_>,
    ) -> Vec<JudgeOutcome> {
        let mut outcomes: Vec<Option<JudgeOutcome>> = vec![None; inputs.len()];
        let mut join_set = JoinSet::new();
        let owned_selection = OwnSelection::from_selection(selection);

        for (idx, input) in inputs.into_iter().enumerate() {
            let llm = Arc::clone(&self.llm);
            let semaphore = Arc::clone(&self.semaphore);
            let timeout = self.timeout;
            let sel = owned_selection.clone();

            join_set.spawn(async move {
                let started = Instant::now();
                let Ok(_permit) = semaphore.acquire_owned().await else {
                    return (
                        idx,
                        JudgeOutcome {
                            case_id: input.case_id,
                            verdict: None,
                            error: Some("judge semaphore closed".to_string()),
                            elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
                        },
                    );
                };

                let prompt = build_judge_prompt(&input);
                let result = tokio::time::timeout(
                    timeout,
                    llm.generate_structured::<JudgeVerdict>(&prompt, sel.as_selection()),
                )
                .await;
                let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;

                let outcome = match result {
                    Ok(Ok(mut verdict)) => {
                        verdict.faithfulness = verdict.faithfulness.clamp(1, 5);
                        verdict.answer_relevance = verdict.answer_relevance.clamp(1, 5);
                        JudgeOutcome {
                            case_id: input.case_id,
                            verdict: Some(verdict),
                            error: None,
                            elapsed_ms,
                        }
                    }
                    Ok(Err(err)) => {
                        warn!(case_id = %input.case_id, error = %err, "LLM judge failed");
                        JudgeOutcome {
                            case_id: input.case_id,
                            verdict: None,
                            error: Some(err.to_string()),
                            elapsed_ms,
                        }
                    }
                    Err(_) => {
                        warn!(case_id = %input.case_id, "LLM judge timed out");
                        JudgeOutcome {
                            case_id: input.case_id,
                            verdict: None,
                            error: Some("judge request timed out".to_string()),
                            elapsed_ms,
                        }
                    }
                };
                (idx, outcome)
            });
        }

        while let Some(joined) = join_set.join_next().await {
            if let Ok((idx, outcome)) = joined
                && idx < outcomes.len()
            {
                outcomes[idx] = Some(outcome);
            }
        }

        outcomes
            .into_iter()
            .enumerate()
            .map(|(idx, item)| {
                item.unwrap_or_else(|| JudgeOutcome {
                    case_id: format!("case-{idx}"),
                    verdict: None,
                    error: Some("judge task panicked".to_string()),
                    elapsed_ms: 0.0,
                })
            })
            .collect()
    }
}

#[derive(Clone)]
enum OwnSelection {
    Default,
    Tier(ai_core::ModelTier),
    Model(String),
}

impl OwnSelection {
    fn from_selection(sel: ModelSelection<'_>) -> Self {
        match sel {
            ModelSelection::Default => Self::Default,
            ModelSelection::Tier(t) => Self::Tier(t),
            ModelSelection::Model(m) => Self::Model(m.to_string()),
        }
    }

    fn as_selection(&self) -> ModelSelection<'_> {
        match self {
            Self::Default => ModelSelection::Default,
            Self::Tier(t) => ModelSelection::Tier(*t),
            Self::Model(m) => ModelSelection::Model(m.as_str()),
        }
    }
}

fn build_judge_prompt(input: &JudgeInput) -> String {
    let mut out = format!(
        "You are a strict RAG evaluator.\n\
         Score `faithfulness` (1-5) purely by whether `answer` is supported by `context` without hallucination.\n\
         Score `answer_relevance` (1-5) by how directly and completely `answer` addresses `query`.\n\n\
         ### Query\n{}\n\n### Retrieved Context\n{}\n\n### Generated Answer\n{}",
        input.query, input.context, input.answer
    );
    if let Some(gt) = &input.ground_truth {
        out.push_str("\n\n### Ground Truth Reference\n");
        out.push_str(gt);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use ai_core::llm::ChatMessage;
    use ai_core::provider::{BoxFuture, ModelSelectionError, TokenStream};
    use anyhow::bail;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct StubJudgeLlm {
        in_flight: AtomicUsize,
        max_seen: AtomicUsize,
    }

    impl ModelProvider for StubJudgeLlm {
        fn resolve_model(
            &self,
            _selection: ModelSelection<'_>,
        ) -> Result<String, ModelSelectionError> {
            Ok("judge-model".to_string())
        }

        fn chat_completion<'a>(
            &'a self,
            _messages: &'a [ChatMessage<'a>],
            _selection: ModelSelection<'a>,
        ) -> BoxFuture<'a, anyhow::Result<String>> {
            Box::pin(async { bail!("unused") })
        }

        fn chat_stream<'a>(
            &'a self,
            _messages: &'a [ChatMessage<'a>],
            _selection: ModelSelection<'a>,
        ) -> BoxFuture<'a, anyhow::Result<TokenStream>> {
            Box::pin(async { bail!("unused") })
        }

        fn structured_completion<'a>(
            &'a self,
            prompt: &'a str,
            _schema: &'a serde_json::Value,
            _selection: ModelSelection<'a>,
        ) -> BoxFuture<'a, anyhow::Result<serde_json::Value>> {
            Box::pin(async move {
                let current = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
                self.max_seen.fetch_max(current, Ordering::SeqCst);
                tokio::time::sleep(Duration::from_millis(15)).await;
                self.in_flight.fetch_sub(1, Ordering::SeqCst);

                if prompt.contains("fail-me") {
                    bail!("simulated upstream error");
                }
                Ok(serde_json::json!({
                    "result": {
                        "faithfulness": 5,
                        "answer_relevance": 4,
                        "supported_claims": ["RRF uses k=60"],
                        "unsupported_claims": [],
                        "rationale": "Grounded in context."
                    }
                }))
            })
        }
    }

    #[tokio::test]
    async fn judge_enforces_concurrency_cap_preserves_order_and_isolates_failures() {
        let llm = Arc::new(StubJudgeLlm {
            in_flight: AtomicUsize::new(0),
            max_seen: AtomicUsize::new(0),
        });
        let judge = LlmJudge::new(llm.clone(), 2, Duration::from_secs(2));
        let inputs: Vec<JudgeInput> = (0..5)
            .map(|i| JudgeInput {
                case_id: format!("c{i}"),
                query: if i == 2 {
                    "fail-me".to_string()
                } else {
                    format!("query {i}")
                },
                answer: "RRF uses k=60".to_string(),
                context: "DEFAULT_RRF_K = 60".to_string(),
                ground_truth: None,
            })
            .collect();

        let outcomes = judge.score_batch(inputs, ModelSelection::Default).await;
        assert_eq!(outcomes.len(), 5);
        assert!(llm.max_seen.load(Ordering::SeqCst) <= 2);
        assert_eq!(outcomes[0].case_id, "c0");
        assert_eq!(outcomes[0].verdict.as_ref().unwrap().faithfulness, 5);
        assert!(outcomes[2].verdict.is_none());
        assert!(outcomes[2].error.is_some());
        assert_eq!(outcomes[4].case_id, "c4");
        assert!(outcomes[4].verdict.is_some());
    }
}
