use std::sync::OnceLock;

use ai_db::{PgPool, TenantRepository, TokenLedgerEntry, TokenSettlementResult};
use ai_parser::{TokenCounter, TokenizerEncoding};
use serde_json::{Value, json};
use uuid::Uuid;

use crate::{
    auth::TenantContext,
    error::{AppError, AppResult},
};

pub fn count_tokens(text: &str) -> i64 {
    static COUNTER: OnceLock<Option<TokenCounter>> = OnceLock::new();
    let counter = COUNTER.get_or_init(|| {
        // TokenCounter is infallible to construct. Warm the bundled vocabulary
        // once so its lazy initialization can fall back if it fails.
        std::panic::catch_unwind(|| {
            let counter = TokenCounter::new(TokenizerEncoding::Cl100kBase);
            counter.count(" ");
            counter
        })
        .inspect_err(|_| {
            tracing::warn!("Billing tokenizer unavailable; estimating from character counts")
        })
        .ok()
    });
    counter.as_ref().map_or_else(
        || text.chars().count().div_ceil(4) as i64,
        |counter| counter.count(text) as i64,
    )
}

pub fn estimate_chat_reserve(input_tokens: i64) -> i64 {
    input_tokens.max(1).saturating_add(1024)
}

pub fn estimate_agent_reserve(input_tokens: i64) -> i64 {
    input_tokens.max(1).saturating_add(2048)
}

pub fn estimate_approve_reserve(input_tokens: i64) -> i64 {
    input_tokens.max(1).saturating_add(1024)
}

pub struct TokenReservationGuard {
    db: PgPool,
    tenant_id: Uuid,
    user_id: Option<Uuid>,
    reserved_tokens: i64,
    reference_id: String,
    settled: bool,
}

impl TokenReservationGuard {
    pub async fn reserve(
        db: PgPool,
        ctx: &TenantContext,
        amount: i64,
        reference_id: String,
        metadata: Value,
    ) -> AppResult<Self> {
        let tenant_id = ctx.tenant_id;
        let user_id = ctx.user_id;
        // If the caller is cancelled during COMMIT, the resulting guard is
        // dropped with the task output and refunds the reservation.
        tokio::spawn(async move {
            let entry = TenantRepository::reserve_tokens(
                &db,
                tenant_id,
                user_id,
                amount,
                &reference_id,
                metadata,
            )
            .await?;
            Ok(Self::from_reservation(db, entry))
        })
        .await
        .map_err(|err| AppError::Internal(err.into()))?
    }

    /// Owns a reservation after the transaction that created it has committed.
    pub fn from_reservation(db: PgPool, entry: TokenLedgerEntry) -> Self {
        Self {
            db,
            tenant_id: entry.tenant_id,
            user_id: entry.user_id,
            reserved_tokens: -entry.delta,
            reference_id: entry
                .reference_id
                .expect("reservations have a reference_id"),
            settled: false,
        }
    }

    pub async fn commit(
        mut self,
        actual_tokens: i64,
        metadata: Value,
    ) -> AppResult<TokenSettlementResult> {
        self.settled = true;
        // Finish the settlement even if its HTTP request is cancelled.
        tokio::spawn(async move {
            let result = TenantRepository::commit_tokens(
                &self.db,
                self.tenant_id,
                self.user_id,
                actual_tokens,
                &self.reference_id,
                metadata,
            )
            .await;
            if let Err(ai_db::TenantRepoError::Database(_)) = &result {
                self.refund_best_effort(json!({ "reason": "settlement_failed" }))
                    .await;
            }
            Ok(result?)
        })
        .await
        .map_err(|err| AppError::Internal(err.into()))?
    }

    pub async fn refund(mut self, metadata: Value) -> AppResult<TokenLedgerEntry> {
        self.settled = true;
        tokio::spawn(async move {
            Ok(TenantRepository::refund_tokens(
                &self.db,
                self.tenant_id,
                self.user_id,
                &self.reference_id,
                metadata,
            )
            .await?)
        })
        .await
        .map_err(|err| AppError::Internal(err.into()))?
    }

    pub async fn refund_best_effort(self, metadata: Value) {
        let reference_id = self.reference_id.clone();
        if let Err(error) = self.refund(metadata).await {
            tracing::warn!(%reference_id, %error, "Token reservation refund failed");
        }
    }
}

impl Drop for TokenReservationGuard {
    fn drop(&mut self) {
        if self.settled {
            return;
        }
        let db = self.db.clone();
        let tenant_id = self.tenant_id;
        let user_id = self.user_id;
        let reference_id = std::mem::take(&mut self.reference_id);
        tracing::debug!(%tenant_id, %reference_id, reserved_tokens = self.reserved_tokens, "Refunding dropped token reservation");
        tokio::spawn(async move {
            if let Err(error) = TenantRepository::refund_tokens(
                &db,
                tenant_id,
                user_id,
                &reference_id,
                json!({ "reason": "guard_dropped" }),
            )
            .await
            {
                tracing::warn!(%tenant_id, %reference_id, %error, "Dropped token reservation refund failed");
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{agent::tests::test_config, build_app, state::AppState};
    use ai_agent::{ToolOutput, ToolRegistry, ToolRiskLevel};
    use ai_core::{
        AgentMessage, ModelProvider, ModelSelection, TokenStream, ToolCall, ToolCallFunction,
        ToolChatResponse, ToolChoice, ToolDefinition,
        llm::ChatMessage,
        provider::{BoxFuture, ModelSelectionError},
    };
    use ai_db::{AgentRunRepository, DEFAULT_TENANT_ID};
    use axum::{
        Router,
        body::Body,
        http::{Request, StatusCode},
        response::Response,
    };
    use eventsource_stream::{EventStream, Eventsource};
    use futures_util::{StreamExt, stream};
    use http_body_util::{BodyDataStream, BodyExt};
    use serde::Deserialize;
    use std::{sync::Arc, time::Duration};
    use tokio::{
        sync::Semaphore,
        time::{sleep, timeout},
    };
    use tower::ServiceExt;

    const STARTER_BALANCE: i64 = 10_000_000;
    const PROMPT: &str = "Explain the reservation";
    const OUTPUT: &str = "The reservation is settled.";
    const GOAL: &str = "Record a test value";
    const FINAL_ANSWER: &str = "Recorded.";

    enum ConversationStream {
        Gated(Arc<Semaphore>),
        Fail,
        Idle { after_delta: bool },
    }

    struct BillingProvider(Option<ConversationStream>);

    impl ModelProvider for BillingProvider {
        fn resolve_model(&self, _: ModelSelection<'_>) -> Result<String, ModelSelectionError> {
            Ok("billing-fixture".to_owned())
        }

        fn chat_completion<'a>(
            &'a self,
            _: &'a [ChatMessage<'a>],
            _: ModelSelection<'a>,
        ) -> BoxFuture<'a, anyhow::Result<String>> {
            Box::pin(async { Ok(FINAL_ANSWER.to_owned()) })
        }

        fn chat_stream<'a>(
            &'a self,
            _: &'a [ChatMessage<'a>],
            _: ModelSelection<'a>,
        ) -> BoxFuture<'a, anyhow::Result<TokenStream>> {
            Box::pin(async move {
                let upstream: TokenStream = match self.0.as_ref().expect("scripted stream") {
                    ConversationStream::Gated(gate) => {
                        let gate = Arc::clone(gate);
                        Box::pin(stream::once(async move {
                            gate.acquire().await.unwrap().forget();
                            Ok(OUTPUT.to_owned())
                        }))
                    }
                    ConversationStream::Fail => Box::pin(stream::iter([
                        Ok(OUTPUT.to_owned()),
                        Err(anyhow::anyhow!("scripted upstream failure")),
                    ])),
                    ConversationStream::Idle { after_delta } => {
                        let delta = after_delta.then(|| Ok(OUTPUT.to_owned()));
                        Box::pin(stream::iter(delta).chain(stream::pending()))
                    }
                };
                Ok(upstream)
            })
        }

        fn structured_completion<'a>(
            &'a self,
            _: &'a str,
            _: &'a Value,
            _: ModelSelection<'a>,
        ) -> BoxFuture<'a, anyhow::Result<Value>> {
            Box::pin(async {
                Ok(json!({ "result": {
                    "plan_id": "billing-plan", "goal": GOAL,
                    "steps": [{
                        "id": "record", "title": "Record a test value", "tool_name": "record_value",
                        "arguments": { "value": "verified" }, "read_only": false, "done_criteria": "Recorded"
                    }]
                }}))
            })
        }

        fn chat_with_tools<'a>(
            &'a self,
            _: &'a [AgentMessage],
            _: &'a [ToolDefinition],
            _: Option<&'a ToolChoice>,
            _: ModelSelection<'a>,
        ) -> BoxFuture<'a, anyhow::Result<ToolChatResponse>> {
            Box::pin(async {
                Ok(ToolChatResponse {
                    content: None,
                    tool_calls: vec![ToolCall {
                        id: "slow-call".to_owned(),
                        kind: "function".to_owned(),
                        function: ToolCallFunction {
                            name: "slow_tool".to_owned(),
                            arguments: r#"{"value":"wait"}"#.to_owned(),
                        },
                    }],
                    finish_reason: Some("tool_calls".to_owned()),
                })
            })
        }
    }

    fn app(
        pool: &PgPool,
        upstream: Option<ConversationStream>,
        entered_tool: Arc<Semaphore>,
    ) -> Router {
        #[derive(Deserialize, schemars::JsonSchema)]
        struct Args {
            value: String,
        }
        let mut tools = ToolRegistry::new();
        tools
            .register_typed(
                "record_value",
                "Echo a test value",
                ToolRiskLevel::RequiresApproval,
                |args: Args| async move { Ok(ToolOutput::text(args.value)) },
            )
            .unwrap();
        tools
            .register_typed(
                "slow_tool",
                "Wait for the client to disconnect",
                ToolRiskLevel::ReadOnly,
                move |_: Args| {
                    let entered_tool = Arc::clone(&entered_tool);
                    async move {
                        entered_tool.add_permits(1);
                        std::future::pending::<Result<ToolOutput, ai_agent::ToolExecutionError>>()
                            .await
                    }
                },
            )
            .unwrap();
        build_app(
            AppState::with_provider(
                test_config(),
                pool.clone(),
                Arc::new(BillingProvider(upstream)),
            )
            .with_agent_tools(tools),
        )
    }

    async fn post(app: &Router, path: &str, body: Value) -> Response {
        app.clone()
            .oneshot(
                Request::post(path)
                    .header("content-type", "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap()
    }

    async fn json_body(response: Response) -> Value {
        serde_json::from_slice(&response.into_body().collect().await.unwrap().to_bytes()).unwrap()
    }

    async fn next_event(
        events: &mut EventStream<BodyDataStream<Body>>,
    ) -> eventsource_stream::Event {
        timeout(Duration::from_secs(5), events.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap()
    }

    async fn conversation(pool: &PgPool) -> Uuid {
        ai_db::conversations::create_conversation(pool, DEFAULT_TENANT_ID, None)
            .await
            .unwrap()
            .id
    }

    async fn ledger(pool: &PgPool) -> Vec<TokenLedgerEntry> {
        TenantRepository::list_ledger(pool, DEFAULT_TENANT_ID, 100)
            .await
            .unwrap()
    }

    async fn assert_balance(pool: &PgPool, expected: i64) {
        let tenant = TenantRepository::get_tenant(pool, DEFAULT_TENANT_ID)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(tenant.token_balance, expected);
        let sum: i64 = sqlx::query_scalar(
            "SELECT COALESCE(SUM(delta), 0)::BIGINT FROM token_ledger WHERE tenant_id = $1",
        )
        .bind(DEFAULT_TENANT_ID)
        .fetch_one(pool)
        .await
        .unwrap();
        assert_eq!(sum, expected);
    }

    fn related_entries<'a>(
        rows: &'a [TokenLedgerEntry],
        reserve: &TokenLedgerEntry,
    ) -> Vec<&'a TokenLedgerEntry> {
        rows.iter()
            .filter(|row| row.reference_id == reserve.reference_id)
            .collect()
    }

    fn assert_settled(rows: &[TokenLedgerEntry], reserve: &TokenLedgerEntry, actual: i64) {
        let entries = related_entries(rows, reserve);
        assert_eq!(entries.len(), 3, "{entries:?}");
        let commit = entries
            .iter()
            .find(|entry| entry.entry_type == "commit")
            .unwrap();
        let refund = entries
            .iter()
            .find(|entry| entry.entry_type == "refund")
            .unwrap();
        assert_eq!(commit.metadata["actual_tokens"], actual);
        assert_eq!(commit.delta, 0);
        assert_eq!(refund.delta, -reserve.delta - actual);
        assert_eq!(refund.metadata["reason"], "unused_reserve_settlement");
        assert_eq!(
            entries.iter().map(|entry| entry.delta).sum::<i64>(),
            -actual
        );
    }

    fn assert_refunded(rows: &[TokenLedgerEntry], reserve: &TokenLedgerEntry, reason: &str) {
        let entries = related_entries(rows, reserve);
        assert_eq!(entries.len(), 2, "{entries:?}");
        let refund = entries
            .iter()
            .find(|entry| entry.entry_type == "refund")
            .unwrap();
        assert_eq!(refund.delta, -reserve.delta);
        assert_eq!(refund.metadata["reason"], reason);
    }

    async fn wait_for_refund(pool: &PgPool, reserve: &TokenLedgerEntry) -> Vec<TokenLedgerEntry> {
        timeout(Duration::from_secs(5), async {
            loop {
                let rows = ledger(pool).await;
                if rows.iter().any(|row| {
                    row.entry_type == "refund" && row.reference_id == reserve.reference_id
                }) {
                    return rows;
                }
                sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("reservation should have been refunded or settled")
    }

    async fn start_paused_run(app: &Router) -> Value {
        let response = post(app, "/api/agent/runs", json!({ "goal": GOAL })).await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = json_body(response).await;
        assert_eq!(body["run"]["status"], "awaiting_approval");
        assert_eq!(body["pending_approval"]["status"], "pending");
        body
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn insufficient_balance_returns_402_without_partial_writes_across_chat_and_agent(
        pool: PgPool,
    ) {
        let app = app(&pool, None, Arc::new(Semaphore::new(0)));
        let conv = conversation(&pool).await;
        let paused = start_paused_run(&app).await;
        let run_id: Uuid = serde_json::from_value(paused["run"]["id"].clone()).unwrap();
        let tenant = TenantRepository::get_tenant(&pool, DEFAULT_TENANT_ID)
            .await
            .unwrap()
            .unwrap();
        let spent = tenant.token_balance - 10;
        TenantRepository::reserve_tokens(&pool, DEFAULT_TENANT_ID, None, spent, "drain", json!({}))
            .await
            .unwrap();
        TenantRepository::commit_tokens(&pool, DEFAULT_TENANT_ID, None, spent, "drain", json!({}))
            .await
            .unwrap();
        let before = ledger(&pool).await;

        for (path, payload) in [
            (
                format!("/api/conversations/{conv}/chat"),
                json!({ "prompt": PROMPT }),
            ),
            (
                format!("/api/conversations/{conv}/chat/stream"),
                json!({ "prompt": PROMPT }),
            ),
            (
                "/api/agent/chat/stream".to_owned(),
                json!({ "prompt": PROMPT }),
            ),
            ("/api/agent/runs".to_owned(), json!({ "goal": GOAL })),
            ("/api/agent/runs/stream".to_owned(), json!({ "goal": GOAL })),
            (
                format!("/api/agent/runs/{run_id}/approve"),
                json!({ "approval_id": paused["pending_approval"]["id"] }),
            ),
        ] {
            let response = post(&app, &path, payload).await;
            assert_eq!(response.status(), StatusCode::PAYMENT_REQUIRED, "{path}");
            assert_eq!(
                json_body(response).await["error"]["code"],
                "PAYMENT_REQUIRED",
                "{path}"
            );
        }
        assert!(
            ai_db::message::get_recent_messages(&pool, conv, 10)
                .await
                .unwrap()
                .is_empty()
        );
        let count: i64 = sqlx::query_scalar("SELECT count(*) FROM agent_runs")
            .fetch_one(&pool)
            .await
            .unwrap();
        assert_eq!(count, 1);
        let detail = AgentRunRepository::get_run_detail(&pool, DEFAULT_TENANT_ID, run_id)
            .await
            .unwrap();
        assert_eq!(detail.run.status, "awaiting_approval");
        let approval = detail.pending_approval.unwrap();
        assert_eq!(json!(approval.id), paused["pending_approval"]["id"]);
        assert_eq!(approval.status, "pending");
        assert_eq!(ledger(&pool).await.len(), before.len());
        assert_balance(&pool, 10).await;
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn conversation_chat_stream_reserves_commits_and_refunds_excess(pool: PgPool) {
        let gate = Arc::new(Semaphore::new(0));
        let app = app(
            &pool,
            Some(ConversationStream::Gated(gate.clone())),
            Arc::new(Semaphore::new(0)),
        );
        let conv = conversation(&pool).await;
        let response = post(
            &app,
            &format!("/api/conversations/{conv}/chat/stream"),
            json!({ "prompt": PROMPT }),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let mut events = BodyDataStream::new(response.into_body()).eventsource();
        let rows = ledger(&pool).await;
        let reserve = rows.iter().find(|row| row.entry_type == "reserve").unwrap();
        let reserved = estimate_chat_reserve(count_tokens(PROMPT));
        assert_eq!(reserve.delta, -reserved);
        assert_eq!(related_entries(&rows, reserve).len(), 1);
        assert_balance(&pool, STARTER_BALANCE - reserved).await;

        gate.add_permits(1);
        assert_eq!(next_event(&mut events).await.event, "delta");
        assert_eq!(next_event(&mut events).await.event, "done");
        let actual = count_tokens(PROMPT) + count_tokens(OUTPUT);
        assert_settled(&ledger(&pool).await, reserve, actual);
        assert_balance(&pool, STARTER_BALANCE - actual).await;
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn conversation_stream_failure_and_disconnect_refund_or_settle_cleanly(pool: PgPool) {
        for (upstream, event, reason) in [
            (
                ConversationStream::Fail,
                Some("error"),
                Some("stream_reply_failed"),
            ),
            (
                ConversationStream::Idle { after_delta: false },
                None,
                Some("client_disconnected_before_output"),
            ),
            (
                ConversationStream::Idle { after_delta: true },
                Some("delta"),
                None,
            ),
        ] {
            let app = app(&pool, Some(upstream), Arc::new(Semaphore::new(0)));
            let conv = conversation(&pool).await;
            let response = post(
                &app,
                &format!("/api/conversations/{conv}/chat/stream"),
                json!({ "prompt": PROMPT }),
            )
            .await;
            assert_eq!(response.status(), StatusCode::OK);
            let mut events = BodyDataStream::new(response.into_body()).eventsource();
            if let Some(event) = event {
                if event == "error" {
                    assert_eq!(next_event(&mut events).await.event, "delta");
                }
                assert_eq!(next_event(&mut events).await.event, event);
            }
            let rows = ledger(&pool).await;
            let reserve = rows
                .iter()
                .find(|row| {
                    row.entry_type == "reserve" && row.metadata["conversation_id"] == json!(conv)
                })
                .unwrap();
            drop(events);
            let rows = wait_for_refund(&pool, reserve).await;
            let messages = ai_db::message::get_recent_messages(&pool, conv, 10)
                .await
                .unwrap();
            if let Some(reason) = reason {
                assert_refunded(&rows, reserve, reason);
                assert_balance(&pool, STARTER_BALANCE).await;
                if event == Some("error") {
                    assert_eq!(messages.len(), 1);
                } else {
                    assert_eq!(messages[1].content, "[Interrupted]");
                }
            } else {
                let actual = count_tokens(PROMPT) + count_tokens(OUTPUT);
                assert_settled(&rows, reserve, actual);
                assert_balance(&pool, STARTER_BALANCE - actual).await;
                assert_eq!(messages[1].content, format!("{OUTPUT}\n[Interrupted]"));
            }
        }
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn agent_chat_stream_disconnect_and_hitl_run_approve_settle_accurately(pool: PgPool) {
        let entered_tool = Arc::new(Semaphore::new(0));
        let app = app(&pool, None, entered_tool.clone());
        let response = post(&app, "/api/agent/chat/stream", json!({ "prompt": PROMPT })).await;
        assert_eq!(response.status(), StatusCode::OK);
        let mut events = BodyDataStream::new(response.into_body()).eventsource();
        assert_eq!(next_event(&mut events).await.event, "tool_call");
        timeout(Duration::from_secs(5), entered_tool.acquire())
            .await
            .unwrap()
            .unwrap()
            .forget();
        let rows = ledger(&pool).await;
        let reserve = rows.iter().find(|row| row.entry_type == "reserve").unwrap();
        assert_balance(&pool, STARTER_BALANCE + reserve.delta).await;
        drop(events);
        assert_refunded(
            &wait_for_refund(&pool, reserve).await,
            reserve,
            "client_disconnected",
        );
        assert_balance(&pool, STARTER_BALANCE).await;

        let paused = start_paused_run(&app).await;
        let plan_steps = &paused["run"]["plan_json"]["steps"];
        let pause_usage = count_tokens(GOAL) + count_tokens(&plan_steps.to_string());
        let rows = ledger(&pool).await;
        let start_reserve = rows
            .iter()
            .find(|row| row.entry_type == "reserve" && row.metadata["endpoint"] == "agent_run")
            .unwrap();
        assert_eq!(
            start_reserve.delta,
            -estimate_agent_reserve(count_tokens(GOAL))
        );
        assert_settled(&rows, start_reserve, pause_usage);
        assert_balance(&pool, STARTER_BALANCE - pause_usage).await;

        let run_id = paused["run"]["id"].as_str().unwrap();
        let path = format!("/api/agent/runs/{run_id}/approve");
        let body = json!({ "approval_id": paused["pending_approval"]["id"] });
        let (first, second) =
            tokio::join!(post(&app, &path, body.clone()), post(&app, &path, body));
        let (approved, conflict) = if first.status() == StatusCode::OK {
            (first, second)
        } else {
            (second, first)
        };
        assert_eq!(approved.status(), StatusCode::OK);
        assert_eq!(conflict.status(), StatusCode::CONFLICT);
        let finished = json_body(approved).await;
        assert_eq!(finished["run"]["status"], "completed");
        assert_eq!(finished["run"]["final_answer"], FINAL_ANSWER);
        assert_eq!(finished["steps"][0]["output"], "verified");
        let step = &plan_steps[0];
        let resume_usage = count_tokens(GOAL)
            + count_tokens(&step.to_string())
            + count_tokens("verified")
            + count_tokens(FINAL_ANSWER);
        let rows = ledger(&pool).await;
        assert_eq!(
            rows.len(),
            9,
            "losing approval must leave no ledger entries"
        );
        let approval_reserve = rows
            .iter()
            .find(|row| {
                row.entry_type == "reserve" && row.metadata["endpoint"] == "agent_run_approve"
            })
            .unwrap();
        assert_ne!(start_reserve.reference_id, approval_reserve.reference_id);
        assert_eq!(
            approval_reserve.delta,
            -estimate_approve_reserve(
                count_tokens(GOAL) + count_tokens(&step["arguments"].to_string())
            )
        );
        assert_settled(&rows, approval_reserve, resume_usage);
        assert_balance(&pool, STARTER_BALANCE - pause_usage - resume_usage).await;
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn dropping_a_reservation_guard_refunds_the_balance(pool: PgPool) {
        let reference = "drop-test";
        let guard = TokenReservationGuard::reserve(
            pool.clone(),
            &TenantContext::dev_default(),
            10,
            reference.to_owned(),
            json!({}),
        )
        .await
        .unwrap();
        let rows = ledger(&pool).await;
        let reserve = rows
            .iter()
            .find(|row| row.reference_id.as_deref() == Some(reference))
            .unwrap();
        drop(guard);
        assert_refunded(
            &wait_for_refund(&pool, reserve).await,
            reserve,
            "guard_dropped",
        );
        assert_balance(&pool, STARTER_BALANCE).await;
    }
}
