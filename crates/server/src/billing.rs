use std::sync::OnceLock;

use ai_db::{
    BillingIntentRecord, PgPool, TenantRepository, TokenLedgerEntry, TokenLedgerPage,
    TokenLedgerSummary, TokenSettlementResult,
};
use ai_parser::{TokenCounter, TokenizerEncoding};
use axum::{
    Json,
    body::Bytes,
    extract::{Path, Query, State},
    http::{HeaderMap, StatusCode},
};
use hmac::{Hmac, Mac};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use uuid::Uuid;

use crate::{
    auth::TenantContext,
    error::{AppError, AppResult},
    state::AppState,
};

#[derive(Serialize)]
pub struct BillingPackageInfo {
    package_id: &'static str,
    name: &'static str,
    description: &'static str,
    target_plan: &'static str,
    rpm_limit: i32,
    tokens_to_grant: i64,
    amount_cents: i32,
    currency: &'static str,
}

static BILLING_PACKAGES: [BillingPackageInfo; 3] = [
    BillingPackageInfo {
        package_id: "topup_100k",
        name: "Starter Token Top-Up",
        description: "Add 100,000 inference tokens to your workspace balance.",
        target_plan: "free",
        rpm_limit: 30,
        tokens_to_grant: 100_000,
        amount_cents: 500,
        currency: "usd",
    },
    BillingPackageInfo {
        package_id: "pro_monthly",
        name: "Pro Plan",
        description: "Upgrade to 120 RPM rate limit and 1,000,000 tokens.",
        target_plan: "pro",
        rpm_limit: 120,
        tokens_to_grant: 1_000_000,
        amount_cents: 2900,
        currency: "usd",
    },
    BillingPackageInfo {
        package_id: "enterprise_pack",
        name: "Enterprise Pack",
        description: "High-concurrency 600 RPM quota and 5,000,000 tokens.",
        target_plan: "enterprise",
        rpm_limit: 600,
        tokens_to_grant: 5_000_000,
        amount_cents: 12900,
        currency: "usd",
    },
];

#[derive(Serialize)]
pub struct BillingSummaryResponse {
    tenant_id: Uuid,
    slug: String,
    name: String,
    plan_tier: String,
    token_balance: i64,
    rpm_limit: i32,
    rate_limit_window_secs: u64,
    ledger_summary: TokenLedgerSummary,
    reconciled: bool,
    plans: &'static [BillingPackageInfo],
}

#[derive(Deserialize)]
pub struct LedgerQuery {
    limit: Option<i64>,
    offset: Option<i64>,
    entry_type: Option<String>,
}

#[derive(Deserialize)]
pub struct CreateBillingIntentRequest {
    package_id: String,
    idempotency_key: Option<String>,
}

#[derive(Serialize)]
pub struct CreateBillingIntentResponse {
    intent: BillingIntentRecord,
    replayed: bool,
    package: &'static BillingPackageInfo,
}

#[derive(Deserialize)]
pub struct IntentsQuery {
    limit: Option<i64>,
}

#[derive(Deserialize)]
struct BillingWebhookPayload {
    event_id: String,
    event_type: String,
    provider: Option<String>,
    tenant_id: Uuid,
    intent_id: Option<Uuid>,
    package_id: Option<String>,
}

#[derive(Serialize)]
pub struct BillingWebhookResponse {
    status: &'static str,
    duplicate: bool,
    event_id: String,
    tenant_id: Uuid,
    plan_tier: String,
    rpm_limit: i32,
    token_balance: i64,
    tokens_granted: i64,
    intent_status: Option<String>,
}

const BILLING_SIGNATURE_HEADER: &str = "x-billing-signature";

fn webhook_mac(secret: &str, timestamp: i64, raw_body: &[u8]) -> Hmac<Sha256> {
    let mut mac =
        Hmac::<Sha256>::new_from_slice(secret.as_bytes()).expect("HMAC accepts keys of any length");
    mac.update(timestamp.to_string().as_bytes());
    mac.update(b".");
    mac.update(raw_body);
    mac
}

/// Sign the exact bytes to be sent in a billing webhook request.
pub fn sign_webhook_payload(secret: &str, timestamp: i64, raw_body: &[u8]) -> String {
    let signature = hex::encode(
        webhook_mac(secret, timestamp, raw_body)
            .finalize()
            .into_bytes(),
    );
    format!("t={timestamp},v1={signature}")
}

fn verify_webhook_signature(
    secret: &str,
    tolerance_secs: u64,
    headers: &HeaderMap,
    body: &[u8],
) -> AppResult<()> {
    let unauthorized = || AppError::Unauthorized("invalid billing webhook signature".to_string());
    let values = headers.get_all(BILLING_SIGNATURE_HEADER);
    let mut values = values.iter();
    let header = values
        .next()
        .and_then(|value| value.to_str().ok())
        .ok_or_else(unauthorized)?;
    if values.next().is_some() {
        return Err(unauthorized());
    }

    let fields = header.split(',').map(str::trim);
    let mut timestamps = fields.clone().filter_map(|field| field.strip_prefix("t="));
    let timestamp = timestamps
        .next()
        .and_then(|value| value.parse::<i64>().ok())
        .ok_or_else(unauthorized)?;
    if timestamps.next().is_some()
        || chrono::Utc::now().timestamp().abs_diff(timestamp) > tolerance_secs
    {
        return Err(unauthorized());
    }

    let mac = webhook_mac(secret, timestamp, body);
    if fields
        .filter_map(|field| field.strip_prefix("v1="))
        .any(|signature| {
            hex::decode(signature).is_ok_and(|bytes| mac.clone().verify_slice(&bytes).is_ok())
        })
    {
        Ok(())
    } else {
        Err(unauthorized())
    }
}

fn billing_package(package_id: &str) -> AppResult<&'static BillingPackageInfo> {
    BILLING_PACKAGES
        .iter()
        .find(|package| package.package_id == package_id.trim())
        .ok_or_else(|| AppError::BadRequest("unknown billing package_id".to_string()))
}

pub async fn handle_billing_webhook(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> AppResult<Json<BillingWebhookResponse>> {
    let secret = state.config.effective_billing_webhook_secret()?;
    verify_webhook_signature(
        secret,
        state.config.billing.webhook_tolerance_secs,
        &headers,
        &body,
    )?;

    let bad_json = |_| AppError::BadRequest("invalid billing webhook JSON".to_string());
    let payload: BillingWebhookPayload = serde_json::from_slice(&body).map_err(bad_json)?;
    let event_type = payload.event_type.trim();
    if !matches!(event_type, "checkout.completed" | "payment.succeeded") {
        return Err(AppError::BadRequest(
            "unsupported billing event_type".to_string(),
        ));
    }
    if payload.event_id.trim().is_empty() {
        return Err(AppError::BadRequest("event_id cannot be empty".to_string()));
    }

    let package = if let Some(intent_id) = payload.intent_id {
        let intent = TenantRepository::get_billing_intent(&state.db, payload.tenant_id, intent_id)
            .await?
            .ok_or_else(|| AppError::NotFound("billing intent not found".to_string()))?;
        if payload
            .package_id
            .as_deref()
            .is_some_and(|id| id.trim() != intent.package_id)
        {
            return Err(AppError::BadRequest(
                "package_id does not match the billing intent".to_string(),
            ));
        }
        billing_package(&intent.package_id)?
    } else {
        let package_id = payload.package_id.as_deref().ok_or_else(|| {
            AppError::BadRequest("either intent_id or package_id is required".to_string())
        })?;
        billing_package(package_id)?
    };

    let payload_hash = hex::encode(Sha256::digest(&body));
    let payload_json = serde_json::from_slice(&body).map_err(bad_json)?;
    let outcome = TenantRepository::apply_payment_webhook_event(
        &state.db,
        payload.provider.as_deref().unwrap_or("billing_webhook"),
        &payload.event_id,
        event_type,
        payload.tenant_id,
        payload.intent_id,
        package.target_plan,
        package.rpm_limit,
        package.tokens_to_grant,
        &payload_hash,
        payload_json,
    )
    .await?;
    Ok(Json(BillingWebhookResponse {
        status: if outcome.duplicate {
            "duplicate"
        } else {
            "processed"
        },
        duplicate: outcome.duplicate,
        event_id: outcome.event.provider_event_id,
        tenant_id: outcome.tenant.id,
        plan_tier: outcome.tenant.plan_tier,
        rpm_limit: outcome.tenant.rpm_limit,
        token_balance: outcome.tenant.token_balance,
        tokens_granted: package.tokens_to_grant,
        intent_status: outcome.intent.map(|intent| intent.status),
    }))
}

pub async fn get_billing_summary(
    State(state): State<AppState>,
    ctx: TenantContext,
) -> AppResult<Json<BillingSummaryResponse>> {
    let tenant = TenantRepository::get_tenant(&state.db, ctx.tenant_id)
        .await?
        .ok_or_else(|| AppError::NotFound("tenant not found".to_string()))?;
    let ledger_summary = TenantRepository::get_ledger_summary(&state.db, ctx.tenant_id).await?;

    Ok(Json(BillingSummaryResponse {
        tenant_id: tenant.id,
        slug: tenant.slug,
        name: tenant.name,
        plan_tier: tenant.plan_tier,
        token_balance: tenant.token_balance,
        rpm_limit: tenant.rpm_limit,
        rate_limit_window_secs: state.config.rate_limit.window_secs,
        reconciled: tenant.token_balance == ledger_summary.ledger_balance_sum,
        ledger_summary,
        plans: &BILLING_PACKAGES,
    }))
}

pub async fn get_billing_ledger(
    State(state): State<AppState>,
    ctx: TenantContext,
    Query(query): Query<LedgerQuery>,
) -> AppResult<Json<TokenLedgerPage>> {
    let entry_type = query
        .entry_type
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty());
    let page = TenantRepository::list_ledger_paginated(
        &state.db,
        ctx.tenant_id,
        entry_type,
        query.limit.unwrap_or(20),
        query.offset.unwrap_or(0),
    )
    .await?;
    Ok(Json(page))
}

pub async fn create_billing_intent(
    State(state): State<AppState>,
    ctx: TenantContext,
    headers: HeaderMap,
    Json(payload): Json<CreateBillingIntentRequest>,
) -> AppResult<(StatusCode, Json<CreateBillingIntentResponse>)> {
    ctx.require_admin_or_owner()?;

    let header_key = if let Some(value) = headers.get("idempotency-key") {
        let key = std::str::from_utf8(value.as_bytes())
            .map_err(|_| {
                AppError::BadRequest("Idempotency-Key header must be valid UTF-8".to_string())
            })?
            .trim();
        if key.is_empty() {
            return Err(AppError::BadRequest(
                "Idempotency-Key header cannot be empty".to_string(),
            ));
        }
        Some(key)
    } else {
        None
    };
    let body_key = payload
        .idempotency_key
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty());
    if let (Some(header_key), Some(body_key)) = (header_key, body_key)
        && header_key != body_key
    {
        return Err(AppError::BadRequest(
            "Idempotency-Key header does not match body idempotency_key".to_string(),
        ));
    }
    let key = header_key.or(body_key).ok_or_else(|| {
        AppError::BadRequest(
            "idempotency_key is required via Idempotency-Key header or request body".to_string(),
        )
    })?;
    let package = billing_package(&payload.package_id)?;

    let (intent, created) = TenantRepository::create_billing_intent(
        &state.db,
        ctx.tenant_id,
        ctx.user_id,
        key,
        package.package_id,
        package.target_plan,
        package.tokens_to_grant,
        package.amount_cents,
        package.currency,
    )
    .await?;
    let status = if created {
        StatusCode::CREATED
    } else {
        StatusCode::OK
    };
    Ok((
        status,
        Json(CreateBillingIntentResponse {
            intent,
            replayed: !created,
            package,
        }),
    ))
}

pub async fn list_billing_intents(
    State(state): State<AppState>,
    ctx: TenantContext,
    Query(query): Query<IntentsQuery>,
) -> AppResult<Json<Vec<BillingIntentRecord>>> {
    ctx.require_admin_or_owner()?;
    let items =
        TenantRepository::list_billing_intents(&state.db, ctx.tenant_id, query.limit.unwrap_or(20))
            .await?;
    Ok(Json(items))
}

pub async fn get_billing_intent(
    State(state): State<AppState>,
    ctx: TenantContext,
    Path(id): Path<Uuid>,
) -> AppResult<Json<BillingIntentRecord>> {
    ctx.require_admin_or_owner()?;
    let intent = TenantRepository::get_billing_intent(&state.db, ctx.tenant_id, id)
        .await?
        .ok_or_else(|| AppError::NotFound("billing intent not found".to_string()))?;
    Ok(Json(intent))
}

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
    tasks: tokio_util::task::TaskTracker,
    _tracking: tokio_util::task::task_tracker::TaskTrackerToken,
    tenant_id: Uuid,
    user_id: Option<Uuid>,
    reserved_tokens: i64,
    reference_id: String,
    settled: bool,
}

impl TokenReservationGuard {
    pub(crate) async fn reserve_chat(
        state: &AppState,
        ctx: &TenantContext,
        endpoint: crate::telemetry::LlmEndpoint,
        input_tokens: i64,
    ) -> AppResult<Self> {
        Self::reserve(
            state,
            ctx,
            estimate_chat_reserve(input_tokens),
            Uuid::new_v4().to_string(),
            json!({ "endpoint": endpoint.as_str() }),
        )
        .await
    }

    pub(crate) async fn settle_stream(
        self,
        streamed: &anyhow::Result<bool>,
        input_tokens: i64,
        output_tokens: i64,
        metadata: Value,
    ) -> AppResult<()> {
        match streamed {
            Err(_) => self
                .refund(json!({"reason": "stream_reply_failed"}))
                .await
                .map(|_| ()),
            Ok(false) if output_tokens == 0 => self
                .refund(json!({"reason": "client_disconnected_before_output"}))
                .await
                .map(|_| ()),
            Ok(_) => self
                .commit(input_tokens.saturating_add(output_tokens), metadata)
                .await
                .map(|_| ()),
        }
    }

    pub async fn reserve(
        state: &AppState,
        ctx: &TenantContext,
        amount: i64,
        reference_id: String,
        metadata: Value,
    ) -> AppResult<Self> {
        let tenant_id = ctx.tenant_id;
        let user_id = ctx.user_id;
        // If the caller is cancelled during COMMIT, the resulting guard is
        // dropped with the task output and refunds the reservation.
        let db = state.db.clone();
        let tasks = state.background_tasks.clone();
        state
            .background_tasks
            .spawn(async move {
                let entry = TenantRepository::reserve_tokens(
                    &db,
                    tenant_id,
                    user_id,
                    amount,
                    &reference_id,
                    metadata,
                )
                .await?;
                Ok(Self::with_tracker(db, tasks, entry))
            })
            .await
            .map_err(|err| AppError::Internal(err.into()))?
    }

    /// Owns a reservation after the transaction that created it has committed.
    pub fn from_reservation(state: &AppState, entry: TokenLedgerEntry) -> Self {
        Self::with_tracker(state.db.clone(), state.background_tasks.clone(), entry)
    }

    fn with_tracker(
        db: PgPool,
        tasks: tokio_util::task::TaskTracker,
        entry: TokenLedgerEntry,
    ) -> Self {
        Self {
            db,
            _tracking: tasks.token(),
            tasks,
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
        self.tasks
            .clone()
            .spawn(async move {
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
        self.tasks
            .clone()
            .spawn(async move {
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
        self.tasks.spawn(async move {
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
    use ai_db::{AgentRunRepository, DEFAULT_FREE_STARTER_TOKENS, DEFAULT_TENANT_ID};
    use axum::{
        Router,
        body::Body,
        http::{HeaderValue, Request, header},
        response::Response,
    };
    use eventsource_stream::{EventStream, Eventsource};
    use futures_util::{StreamExt, stream};
    use http_body_util::{BodyDataStream, BodyExt};
    use std::{
        sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        },
        time::Duration,
    };
    use tokio::{
        sync::{Barrier, Semaphore},
        task::JoinSet,
        time::{sleep, timeout},
    };
    use tower::ServiceExt;

    const STARTER_BALANCE: i64 = 10_000_000;
    const PROMPT: &str = "Explain the reservation";
    const OUTPUT: &str = "The reservation is settled.";
    const SLOW_OUTPUT: &str = "The reply is still streaming.";
    const GOAL: &str = "Record a test value";
    const FINAL_ANSWER: &str = "Recorded.";

    enum ConversationStream {
        Gated(Arc<Semaphore>),
        Fail,
        Idle {
            after_delta: bool,
        },
        Delayed(Duration),
        Mixed {
            next: Arc<AtomicUsize>,
            delay: Duration,
        },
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
                    ConversationStream::Delayed(delay) => {
                        let delay = *delay;
                        Box::pin(stream::once(async move {
                            sleep(delay).await;
                            Ok(OUTPUT.to_owned())
                        }))
                    }
                    ConversationStream::Mixed { next, delay } => {
                        let (output, rest): (_, TokenStream) =
                            match next.fetch_add(1, Ordering::Relaxed) % 3 {
                                0 => (OUTPUT, Box::pin(stream::empty())),
                                1 => (
                                    OUTPUT,
                                    Box::pin(stream::iter([Err(anyhow::anyhow!(
                                        "scripted upstream failure"
                                    ))])),
                                ),
                                _ => (SLOW_OUTPUT, Box::pin(stream::pending())),
                            };
                        let delay = *delay;
                        Box::pin(
                            stream::once(async move {
                                sleep(delay).await;
                                Ok(output.to_owned())
                            })
                            .chain(rest),
                        )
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

    async fn billing_request(
        app: &Router,
        token: &str,
        path: &str,
        payload: Option<Value>,
        key: Option<HeaderValue>,
    ) -> Response {
        let mut request = if payload.is_some() {
            Request::post(path).header(header::CONTENT_TYPE, "application/json")
        } else {
            Request::get(path)
        }
        .header(header::AUTHORIZATION, format!("Bearer {token}"));
        if let Some(key) = key {
            request = request.header("Idempotency-Key", key);
        }
        let body = payload.map_or_else(Body::empty, |payload| Body::from(payload.to_string()));
        app.clone()
            .oneshot(request.body(body).unwrap())
            .await
            .unwrap()
    }

    const TEST_PASSWORD: &str = "billing-test-password";

    async fn register_billing_owner(app: &Router, slug: &str) -> (Uuid, String) {
        let response = post(
            app,
            "/api/auth/register",
            json!({
                "email": format!("{slug}@example.test"), "password": TEST_PASSWORD,
                "slug": slug, "workspace_name": slug,
            }),
        )
        .await;
        assert_eq!(response.status(), StatusCode::CREATED);
        let body = json_body(response).await;
        (
            serde_json::from_value(body["tenant"]["id"].clone()).unwrap(),
            body["access_token"].as_str().unwrap().to_owned(),
        )
    }

    const WEBHOOK_SECRET: &str = "billing-webhook-test-signing-secret";

    fn webhook_app(pool: &PgPool, secret: Option<&str>) -> Router {
        let mut config = test_config();
        config.app_env = "production".to_owned();
        config.cors_allow_origins = vec!["https://app.example.com".into()];
        config.auth_required = true;
        config.jwt_secret = Some("billing-webhook-test-authentication-secret".to_owned());
        config.billing.webhook_secret = secret.map(str::to_owned);
        build_app(AppState::with_provider(
            config,
            pool.clone(),
            Arc::new(BillingProvider(None)),
        ))
    }

    async fn webhook_request(app: &Router, body: &str, signature: Option<HeaderValue>) -> Response {
        let mut request =
            Request::post("/api/webhooks/billing").header(header::CONTENT_TYPE, "application/json");
        if let Some(signature) = signature {
            request = request.header(BILLING_SIGNATURE_HEADER, signature);
        }
        app.clone()
            .oneshot(request.body(Body::from(body.to_owned())).unwrap())
            .await
            .unwrap()
    }

    fn signed_header(secret: &str, timestamp: i64, body: &str) -> HeaderValue {
        HeaderValue::from_str(&sign_webhook_payload(secret, timestamp, body.as_bytes())).unwrap()
    }

    #[test]
    fn billing_webhook_signer_matches_an_independent_hmac_vector() {
        assert_eq!(
            sign_webhook_payload(WEBHOOK_SECRET, 1_700_000_000, b"{ }\n"),
            "t=1700000000,v1=716fae1546d56c1070cd115f0ccd366681e1e80b3b361a848a222a631c48d20b"
        );
    }

    #[tokio::test]
    async fn billing_webhook_enforces_signature_and_body_limit_before_database_access() {
        let db = ai_db::connect_lazy("postgres://test:test@127.0.0.1:1/test").unwrap();
        let app = webhook_app(&db, Some(WEBHOOK_SECRET));
        let now = chrono::Utc::now().timestamp();
        let body = "{";
        let signature = signed_header(WEBHOOK_SECRET, now, body);
        for (body, signature, status) in [
            (body, None, StatusCode::UNAUTHORIZED),
            ("{ ", Some(signature.clone()), StatusCode::UNAUTHORIZED),
            (
                body,
                Some(signed_header(WEBHOOK_SECRET, now - 600, body)),
                StatusCode::UNAUTHORIZED,
            ),
            (
                body,
                Some(signed_header(WEBHOOK_SECRET, now + 600, body)),
                StatusCode::UNAUTHORIZED,
            ),
            (body, Some(signature.clone()), StatusCode::BAD_REQUEST),
        ] {
            assert_eq!(
                webhook_request(&app, body, signature).await.status(),
                status
            );
        }
        let oversized_body = " ".repeat(256 * 1024 + 1);
        assert_eq!(
            webhook_request(&app, &oversized_body, None).await.status(),
            StatusCode::PAYLOAD_TOO_LARGE
        );
        for secret in [None, Some("too-short")] {
            let unconfigured_app = webhook_app(&db, secret);
            assert_eq!(
                webhook_request(&unconfigured_app, body, Some(signature.clone()))
                    .await
                    .status(),
                StatusCode::SERVICE_UNAVAILABLE
            );
        }
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn billing_webhook_verifies_hmac_timestamp_and_credits_idempotently(pool: PgPool) {
        let app = webhook_app(&pool, Some(WEBHOOK_SECRET));
        let (tenant_id, owner) = register_billing_owner(&app, "webhook-pro").await;
        let response = billing_request(
            &app,
            &owner,
            "/api/billing/intents",
            Some(json!({"package_id": "pro_monthly"})),
            Some(HeaderValue::from_static("webhook-pro-checkout")),
        )
        .await;
        assert_eq!(response.status(), StatusCode::CREATED);
        let intent: BillingIntentRecord =
            serde_json::from_value(json_body(response).await["intent"].clone()).unwrap();
        let payload = json!({
            "event_id": "pro-delivery",
            "event_type": "checkout.completed",
            "tenant_id": tenant_id,
            "intent_id": intent.id,
        });
        let body = serde_json::to_string_pretty(&payload).unwrap();
        let tampered_body = format!("{body}\n");
        let timestamp = chrono::Utc::now().timestamp();
        let signature = signed_header(WEBHOOK_SECRET, timestamp, &body);
        let before = TenantRepository::get_ledger_summary(&pool, tenant_id)
            .await
            .unwrap();

        for (case, header) in [
            ("missing header", None),
            (
                "non-UTF-8 header",
                Some(HeaderValue::from_bytes(b"\xff").unwrap()),
            ),
            (
                "missing timestamp",
                Some(HeaderValue::from_static("v1=abcd")),
            ),
            (
                "invalid timestamp",
                Some(HeaderValue::from_static("t=invalid,v1=abcd")),
            ),
            (
                "missing signature",
                Some(HeaderValue::from_str(&format!("t={timestamp}")).unwrap()),
            ),
            (
                "duplicate timestamp",
                Some(
                    HeaderValue::from_str(&format!(
                        "t={timestamp},{}",
                        signature.to_str().unwrap()
                    ))
                    .unwrap(),
                ),
            ),
            (
                "invalid hex",
                Some(HeaderValue::from_str(&format!("t={timestamp},v1=not-hex")).unwrap()),
            ),
            (
                "wrong secret",
                Some(signed_header("different secret", timestamp, &body)),
            ),
            (
                "stale timestamp",
                Some(signed_header(WEBHOOK_SECRET, timestamp - 600, &body)),
            ),
            (
                "future timestamp",
                Some(signed_header(WEBHOOK_SECRET, timestamp + 600, &body)),
            ),
        ] {
            assert_eq!(
                webhook_request(&app, &body, header).await.status(),
                StatusCode::UNAUTHORIZED,
                "{case}"
            );
        }
        assert_eq!(
            webhook_request(&app, &tampered_body, Some(signature.clone()))
                .await
                .status(),
            StatusCode::UNAUTHORIZED
        );
        for secret in [None, Some("too-short")] {
            let unconfigured_app = webhook_app(&pool, secret);
            let response = webhook_request(&unconfigured_app, &body, Some(signature.clone())).await;
            assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        }
        let mut mismatched_package = payload.clone();
        mismatched_package["package_id"] = json!("topup_100k");
        for raw in ["{".to_owned(), mismatched_package.to_string()] {
            let header = signed_header(WEBHOOK_SECRET, timestamp, &raw);
            assert_eq!(
                webhook_request(&app, &raw, Some(header)).await.status(),
                StatusCode::BAD_REQUEST
            );
        }
        assert_eq!(
            TenantRepository::get_ledger_summary(&pool, tenant_id)
                .await
                .unwrap(),
            before
        );
        assert_eq!(
            TenantRepository::get_billing_intent(&pool, tenant_id, intent.id)
                .await
                .unwrap(),
            Some(intent.clone())
        );
        let event_count: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM payment_events")
            .fetch_one(&pool)
            .await
            .unwrap();
        assert_eq!(event_count, 0);

        // A valid v1 can accompany an invalid or old signature during rotation.
        let signature =
            HeaderValue::from_str(&format!("v1=abcd,{}", signature.to_str().unwrap())).unwrap();
        let response = webhook_request(&app, &body, Some(signature.clone())).await;
        assert_eq!(response.status(), StatusCode::OK);
        let credited_balance = DEFAULT_FREE_STARTER_TOKENS + 1_000_000;
        let mut expected = json!({
            "status": "processed", "duplicate": false,
            "event_id": "pro-delivery", "tenant_id": tenant_id,
            "plan_tier": "pro", "rpm_limit": 120, "token_balance": credited_balance,
            "tokens_granted": 1_000_000, "intent_status": "completed",
        });
        assert_eq!(json_body(response).await, expected);

        let response = webhook_request(&app, &body, Some(signature)).await;
        assert_eq!(response.status(), StatusCode::OK);
        expected["status"] = json!("duplicate");
        expected["duplicate"] = json!(true);
        assert_eq!(json_body(response).await, expected);

        let mut new_event = payload;
        new_event["event_id"] = json!("second-pro-delivery");
        for raw in [new_event.to_string(), tampered_body] {
            let header = signed_header(WEBHOOK_SECRET, timestamp, &raw);
            assert_eq!(
                webhook_request(&app, &raw, Some(header)).await.status(),
                StatusCode::CONFLICT
            );
        }

        let summary = billing_request(&app, &owner, "/api/billing/summary", None, None).await;
        assert_eq!(summary.status(), StatusCode::OK);
        let summary = json_body(summary).await;
        assert_eq!(summary["reconciled"], true);
        assert_eq!(summary["token_balance"], credited_balance);
        assert_eq!(summary["ledger_summary"]["total_purchased"], 1_000_000);
        assert_eq!(
            summary["ledger_summary"]["total_entries"],
            before.total_entries + 1
        );
        let completed = TenantRepository::get_billing_intent(&pool, tenant_id, intent.id)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(completed.status, "completed");
        assert!(completed.completed_at.is_some());
    }

    async fn concurrent_webhook_deliveries(
        app: &Router,
        deliveries: Vec<(String, Option<HeaderValue>, StatusCode)>,
    ) -> Vec<Value> {
        let barrier = Arc::new(Barrier::new(deliveries.len()));
        let mut tasks = JoinSet::new();
        for (index, (body, signature, expected)) in deliveries.into_iter().enumerate() {
            let app = app.clone();
            let barrier = Arc::clone(&barrier);
            tasks.spawn(async move {
                barrier.wait().await;
                let response = webhook_request(&app, &body, signature).await;
                assert_eq!(response.status(), expected, "webhook delivery {index}");
                if expected == StatusCode::OK {
                    Some(json_body(response).await)
                } else {
                    None
                }
            });
        }

        let mut successful = Vec::new();
        while let Some(result) = tasks.join_next().await {
            if let Some(body) = result.unwrap() {
                successful.push(body);
            }
        }
        successful
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn concurrent_webhook_replay_storm_deduplicates_and_rejects_tampered_signatures(
        pool: PgPool,
    ) {
        let app = webhook_app(&pool, Some(WEBHOOK_SECRET));
        let (tenant_id, owner) = register_billing_owner(&app, "webhook-storm").await;
        let response = billing_request(
            &app,
            &owner,
            "/api/billing/intents",
            Some(json!({ "package_id": "pro_monthly" })),
            Some(HeaderValue::from_static("webhook-storm-checkout")),
        )
        .await;
        assert_eq!(response.status(), StatusCode::CREATED);
        let intent: BillingIntentRecord =
            serde_json::from_value(json_body(response).await["intent"].clone()).unwrap();
        assert_eq!(intent.status, "pending");
        let before = TenantRepository::get_tenant(&pool, tenant_id)
            .await
            .unwrap()
            .unwrap();

        let payload = json!({
            "event_id": "storm-pro-001",
            "event_type": "checkout.completed",
            "tenant_id": tenant_id,
            "intent_id": intent.id,
            "package_id": "pro_monthly",
        });
        let body = payload.to_string();
        let now = chrono::Utc::now().timestamp();
        let signature = signed_header(WEBHOOK_SECRET, now, &body);
        let mut tampered = payload.clone();
        tampered["event_id"] = json!("tampered-storm-event");
        let mut deliveries = vec![(body.clone(), Some(signature.clone()), StatusCode::OK); 32];
        for (invalid_body, invalid_signature) in [
            (body.clone(), None),
            (tampered.to_string(), Some(signature)),
            (
                body.clone(),
                Some(HeaderValue::from_str(&format!("t={now},v1=not-hex")).unwrap()),
            ),
            (
                body.clone(),
                Some(signed_header("different secret", now, &body)),
            ),
            (
                body.clone(),
                Some(signed_header(WEBHOOK_SECRET, now - 600, &body)),
            ),
            (
                body.clone(),
                Some(signed_header(WEBHOOK_SECRET, now + 600, &body)),
            ),
        ] {
            deliveries.extend(std::iter::repeat_n(
                (invalid_body, invalid_signature, StatusCode::UNAUTHORIZED),
                3,
            ));
        }
        assert_eq!(deliveries.len(), 50);

        let mut processed = 0;
        let mut duplicates = 0;
        for response in concurrent_webhook_deliveries(&app, deliveries).await {
            match (response["status"].as_str(), response["duplicate"].as_bool()) {
                (Some("processed"), Some(false)) => processed += 1,
                (Some("duplicate"), Some(true)) => duplicates += 1,
                _ => panic!("unexpected webhook response: {response}"),
            }
        }
        assert_eq!((processed, duplicates), (1, 31));

        let credited = TenantRepository::get_tenant(&pool, tenant_id)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(credited.token_balance, before.token_balance + 1_000_000);
        assert_eq!(credited.plan_tier, "pro");
        assert_eq!(credited.rpm_limit, 120);
        let payment_events = || async {
            sqlx::query_as::<_, ai_db::PaymentEventRecord>("SELECT * FROM payment_events")
                .fetch_all(&pool)
                .await
                .unwrap()
        };
        let events = payment_events().await;
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].provider_event_id, "storm-pro-001");
        let ledger = || async {
            let rows = TenantRepository::list_ledger(&pool, tenant_id, 100)
                .await
                .unwrap();
            json!(rows)
        };
        let credited_ledger = ledger().await;
        assert_eq!(
            credited_ledger
                .as_array()
                .unwrap()
                .iter()
                .filter(|row| row["entry_type"] == "purchase")
                .count(),
            1
        );
        let summary = billing_request(&app, &owner, "/api/billing/summary", None, None).await;
        assert_eq!(summary.status(), StatusCode::OK);
        let summary = json_body(summary).await;
        assert_eq!(summary["reconciled"], true);
        assert_eq!(summary["token_balance"], credited.token_balance);

        // Use a standalone package so the changed payload reaches the event-ID conflict check.
        let changed_package = json!({
            "event_id": "storm-pro-001",
            "event_type": "checkout.completed",
            "tenant_id": tenant_id,
            "package_id": "topup_100k",
        })
        .to_string();
        let now = chrono::Utc::now().timestamp();
        let signed_conflict = |body: String| {
            let signature = signed_header(WEBHOOK_SECRET, now, &body);
            (body, Some(signature), StatusCode::CONFLICT)
        };
        let mut conflicts = vec![signed_conflict(changed_package); 8];
        for index in 0..8 {
            let mut reused_intent = payload.clone();
            reused_intent["event_id"] = json!(format!("storm-reused-intent-{index}"));
            conflicts.push(signed_conflict(reused_intent.to_string()));
        }
        assert!(
            concurrent_webhook_deliveries(&app, conflicts)
                .await
                .is_empty()
        );

        let after = TenantRepository::get_tenant(&pool, tenant_id)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(after.token_balance, credited.token_balance);
        assert_eq!(after.plan_tier, credited.plan_tier);
        assert_eq!(after.rpm_limit, credited.rpm_limit);
        assert_eq!(payment_events().await, events);
        assert_eq!(ledger().await, credited_ledger);
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn billing_webhook_recovers_tenant_from_402_to_active_chat(pool: PgPool) {
        let app = webhook_app(&pool, Some(WEBHOOK_SECRET));
        let (tenant_id, owner) = register_billing_owner(&app, "webhook-topup").await;
        let conversation = ai_db::conversations::create_conversation(&pool, tenant_id, None)
            .await
            .unwrap()
            .id;
        let spent = DEFAULT_FREE_STARTER_TOKENS - 10;
        TenantRepository::reserve_tokens(&pool, tenant_id, None, spent, "drain", json!({}))
            .await
            .unwrap();
        TenantRepository::commit_tokens(&pool, tenant_id, None, spent, "drain", json!({}))
            .await
            .unwrap();
        let chat_path = format!("/api/conversations/{conversation}/chat");
        let response = billing_request(
            &app,
            &owner,
            &chat_path,
            Some(json!({"prompt": PROMPT})),
            None,
        )
        .await;
        assert_eq!(response.status(), StatusCode::PAYMENT_REQUIRED);

        let body = json!({
            "event_id": "topup-delivery",
            "event_type": "payment.succeeded",
            "tenant_id": tenant_id,
            "package_id": "topup_100k",
        })
        .to_string();
        let header = signed_header(WEBHOOK_SECRET, chrono::Utc::now().timestamp(), &body);
        let response = webhook_request(&app, &body, Some(header)).await;
        assert_eq!(response.status(), StatusCode::OK);
        let credited = json_body(response).await;
        assert_eq!(credited["token_balance"], 100_010);
        assert_eq!(credited["tokens_granted"], 100_000);
        assert!(credited["intent_status"].is_null());

        let response = billing_request(
            &app,
            &owner,
            &chat_path,
            Some(json!({"prompt": PROMPT})),
            None,
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let summary = billing_request(&app, &owner, "/api/billing/summary", None, None).await;
        assert_eq!(summary.status(), StatusCode::OK);
        let summary = json_body(summary).await;
        assert_eq!(summary["reconciled"], true);
        assert_eq!(
            summary["token_balance"],
            100_010 - count_tokens(PROMPT) - count_tokens(FINAL_ANSWER)
        );
        assert_eq!(summary["ledger_summary"]["total_purchased"], 100_000);
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn billing_summary_and_ledger_reflect_usage_pagination_and_tenant_isolation(
        pool: PgPool,
    ) {
        let app = app(
            &pool,
            Some(ConversationStream::Gated(Arc::new(Semaphore::new(1)))),
            Arc::new(Semaphore::new(0)),
        );
        let (tenant, owner) = register_billing_owner(&app, "billing-alpha").await;
        let (other_tenant, other_owner) = register_billing_owner(&app, "billing-beta").await;
        let conversation = ai_db::conversations::create_conversation(&pool, tenant, None)
            .await
            .unwrap()
            .id;
        let chat = billing_request(
            &app,
            &owner,
            &format!("/api/conversations/{conversation}/chat/stream"),
            Some(json!({"prompt": PROMPT})),
            None,
        )
        .await;
        assert_eq!(chat.status(), StatusCode::OK);
        let mut events = BodyDataStream::new(chat.into_body()).eventsource();
        assert_eq!(next_event(&mut events).await.event, "delta");
        assert_eq!(next_event(&mut events).await.event, "done");

        let response = billing_request(&app, &owner, "/api/billing/summary", None, None).await;
        assert_eq!(response.status(), StatusCode::OK);
        let summary = json_body(response).await;
        let actual = count_tokens(PROMPT) + count_tokens(OUTPUT);
        let balance = DEFAULT_FREE_STARTER_TOKENS - actual;
        assert_eq!(summary["tenant_id"], json!(tenant));
        assert_eq!(summary["slug"], "billing-alpha");
        assert_eq!(summary["name"], "billing-alpha");
        assert_eq!(summary["plan_tier"], "free");
        assert_eq!(summary["rpm_limit"], 30);
        assert_eq!(summary["rate_limit_window_secs"], 60);
        assert_eq!(summary["token_balance"], balance);
        assert_eq!(summary["reconciled"], true);
        let ledger_summary: TokenLedgerSummary =
            serde_json::from_value(summary["ledger_summary"].clone()).unwrap();
        assert_eq!(ledger_summary.total_entries, 4);
        assert_eq!(ledger_summary.total_granted, DEFAULT_FREE_STARTER_TOKENS);
        assert_eq!(ledger_summary.total_purchased, 0);
        assert_eq!(ledger_summary.total_spent, actual);
        assert_eq!(ledger_summary.ledger_balance_sum, balance);
        let plans = summary["plans"].as_array().unwrap();
        assert_eq!(plans.len(), 3);
        for (plan, (id, name, tier, rpm, tokens, cents)) in plans.iter().zip([
            (
                "topup_100k",
                "Starter Token Top-Up",
                "free",
                30,
                100_000,
                500,
            ),
            ("pro_monthly", "Pro Plan", "pro", 120, 1_000_000, 2900),
            (
                "enterprise_pack",
                "Enterprise Pack",
                "enterprise",
                600,
                5_000_000,
                12900,
            ),
        ]) {
            assert_eq!(plan["package_id"], id);
            assert_eq!(plan["name"], name);
            assert_eq!(plan["target_plan"], tier);
            assert_eq!(plan["rpm_limit"], rpm);
            assert_eq!(plan["tokens_to_grant"], tokens);
            assert_eq!(plan["amount_cents"], cents);
            assert_eq!(plan["currency"], "usd");
            assert!(!plan["description"].as_str().unwrap().is_empty());
        }

        let mut items = Vec::new();
        for (offset, length, more) in [(0, 2, true), (2, 2, false), (4, 0, false)] {
            let path = format!("/api/billing/ledger?limit=2&offset={offset}");
            let response = billing_request(&app, &owner, &path, None, None).await;
            assert_eq!(response.status(), StatusCode::OK);
            let page: TokenLedgerPage = serde_json::from_value(json_body(response).await).unwrap();
            assert_eq!(
                (page.total, page.limit, page.offset, page.has_more),
                (4, 2, offset, more)
            );
            assert_eq!(page.items.len(), length);
            items.extend(page.items);
        }
        assert_eq!(
            items
                .iter()
                .map(|row| row.id)
                .collect::<std::collections::HashSet<_>>()
                .len(),
            4
        );
        assert!(items.iter().all(|row| row.tenant_id == tenant));
        assert!(
            items
                .windows(2)
                .all(|pair| (pair[0].created_at, pair[0].id) > (pair[1].created_at, pair[1].id))
        );
        assert_eq!(ledger_summary.last_activity_at, Some(items[0].created_at));
        let mut types: Vec<_> = items.iter().map(|row| row.entry_type.as_str()).collect();
        types.sort_unstable();
        assert_eq!(types, ["commit", "grant", "refund", "reserve"]);

        let response = billing_request(
            &app,
            &owner,
            "/api/billing/ledger?entry_type=refund",
            None,
            None,
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let page: TokenLedgerPage = serde_json::from_value(json_body(response).await).unwrap();
        assert_eq!(
            (page.total, page.limit, page.offset, page.has_more),
            (1, 20, 0, false)
        );
        assert_eq!(page.items.len(), 1);
        assert_eq!(page.items[0].entry_type, "refund");
        assert_eq!(
            page.items[0].delta,
            estimate_chat_reserve(count_tokens(PROMPT)) - actual
        );

        for query in [
            "limit=0",
            "limit=101",
            "limit=abc",
            "entry_type=wrong",
            "offset=-1",
        ] {
            let path = format!("/api/billing/ledger?{query}");
            assert_eq!(
                billing_request(&app, &owner, &path, None, None)
                    .await
                    .status(),
                StatusCode::BAD_REQUEST
            );
        }
        let response = billing_request(
            &app,
            &other_owner,
            "/api/billing/ledger?entry_type=%20",
            None,
            None,
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let page: TokenLedgerPage = serde_json::from_value(json_body(response).await).unwrap();
        assert_eq!(page.total, 1);
        assert_eq!(page.items.len(), 1);
        assert_eq!(page.items[0].tenant_id, other_tenant);
        assert_eq!(page.items[0].entry_type, "grant");
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn billing_intents_are_idempotent_rbac_guarded_and_tenant_isolated(pool: PgPool) {
        let app = app(&pool, None, Arc::new(Semaphore::new(0)));
        let (tenant, owner) = register_billing_owner(&app, "billing-alpha").await;
        let (other_tenant, other_owner) = register_billing_owner(&app, "billing-beta").await;
        let path = "/api/billing/intents";
        let key = HeaderValue::from_static("checkout-key");
        let valid = json!({"package_id": "pro_monthly"});
        let response = billing_request(
            &app,
            &owner,
            path,
            Some(json!({
                "package_id": " pro_monthly ", "target_plan": "enterprise",
                "amount_cents": 1, "tokens_to_grant": 9, "currency": "eur", "rpm_limit": 1,
            })),
            Some(key.clone()),
        )
        .await;
        assert_eq!(response.status(), StatusCode::CREATED);
        let body = json_body(response).await;
        assert_eq!(body["replayed"], false);
        let intent: BillingIntentRecord = serde_json::from_value(body["intent"].clone()).unwrap();
        assert_eq!(intent.tenant_id, tenant);
        assert!(intent.user_id.is_some());
        assert_eq!(intent.idempotency_key, "checkout-key");
        assert_eq!(intent.package_id, "pro_monthly");
        assert_eq!(intent.target_plan, "pro");
        assert_eq!(intent.amount_cents, 2900);
        assert_eq!(intent.tokens_to_grant, 1_000_000);
        assert_eq!(intent.currency, "usd");
        assert_eq!(intent.status, "pending");
        assert!(intent.completed_at.is_none());
        assert_eq!(
            body["package"],
            json!({
                "package_id": "pro_monthly", "name": "Pro Plan",
                "description": "Upgrade to 120 RPM rate limit and 1,000,000 tokens.",
                "target_plan": "pro", "rpm_limit": 120, "tokens_to_grant": 1_000_000,
                "amount_cents": 2900, "currency": "usd",
            })
        );
        let replay =
            billing_request(&app, &owner, path, Some(valid.clone()), Some(key.clone())).await;
        assert_eq!(replay.status(), StatusCode::OK);
        let replay = json_body(replay).await;
        assert_eq!(replay["replayed"], true);
        assert_eq!(replay["intent"], body["intent"]);
        let conflict = billing_request(
            &app,
            &owner,
            path,
            Some(json!({"package_id": "topup_100k"})),
            Some(key.clone()),
        )
        .await;
        assert_eq!(conflict.status(), StatusCode::CONFLICT);

        for (payload, header_key) in [
            (json!({"package_id": "invalid"}), Some(key.clone())),
            (valid.clone(), None),
            (
                json!({"package_id": "pro_monthly", "idempotency_key": "other"}),
                Some(key.clone()),
            ),
            (
                json!({"package_id": "pro_monthly", "idempotency_key": "checkout-key"}),
                Some(HeaderValue::from_static(" ")),
            ),
            (
                valid.clone(),
                Some(HeaderValue::from_bytes(&[0xff]).unwrap()),
            ),
        ] {
            let response = billing_request(&app, &owner, path, Some(payload), header_key).await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        }
        let response = billing_request(
            &app,
            &owner,
            path,
            Some(json!({
                "package_id": "pro_monthly", "idempotency_key": " checkout-key ",
            })),
            None,
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(json_body(response).await["intent"], body["intent"]);

        let email = "member@example.test";
        let response = billing_request(
            &app,
            &owner,
            "/api/auth/members",
            Some(json!({
                "email": email, "password": TEST_PASSWORD,
            })),
            None,
        )
        .await;
        assert_eq!(response.status(), StatusCode::CREATED);
        let response = post(
            &app,
            "/api/auth/login",
            json!({"email": email, "password": TEST_PASSWORD}),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let member = json_body(response).await;
        let member = member["access_token"].as_str().unwrap();
        for read_path in ["/api/billing/summary", "/api/billing/ledger"] {
            assert_eq!(
                billing_request(&app, member, read_path, None, None)
                    .await
                    .status(),
                StatusCode::OK
            );
        }
        assert_eq!(
            billing_request(&app, member, path, None, None)
                .await
                .status(),
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            billing_request(&app, member, path, Some(valid.clone()), Some(key.clone()))
                .await
                .status(),
            StatusCode::FORBIDDEN
        );

        let response = billing_request(&app, &other_owner, path, Some(valid), Some(key)).await;
        assert_eq!(response.status(), StatusCode::CREATED);
        let other = json_body(response).await;
        assert_eq!(other["intent"]["tenant_id"], json!(other_tenant));
        assert_ne!(other["intent"]["id"], body["intent"]["id"]);
        for (token, expected) in [(&owner, &body["intent"]), (&other_owner, &other["intent"])] {
            let response = billing_request(&app, token, path, None, None).await;
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(json_body(response).await, json!([expected]));
        }
        let intent_path = format!("{path}/{}", intent.id);
        let response = billing_request(&app, &owner, &intent_path, None, None).await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(json_body(response).await, body["intent"]);
        for (token, expected) in [
            (member, StatusCode::FORBIDDEN),
            (other_owner.as_str(), StatusCode::NOT_FOUND),
        ] {
            assert_eq!(
                billing_request(&app, token, &intent_path, None, None)
                    .await
                    .status(),
                expected
            );
        }
        let response = billing_request(&app, &owner, "/api/billing/summary", None, None).await;
        assert_eq!(response.status(), StatusCode::OK);
        let summary = json_body(response).await;
        assert_eq!(summary["token_balance"], DEFAULT_FREE_STARTER_TOKENS);
        assert_eq!(summary["plan_tier"], "free");
        assert_eq!(summary["ledger_summary"]["total_entries"], 1);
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

    const CONCURRENT_CHATS: usize = 64;

    #[derive(Debug, PartialEq, Eq)]
    enum ChatOutcome {
        Completed,
        UpstreamFailed,
        Disconnected,
        InsufficientBalance,
    }

    async fn drain_or_disconnect(response: Response) -> ChatOutcome {
        let mut events = BodyDataStream::new(response.into_body()).eventsource();
        let delta = next_event(&mut events).await;
        assert_eq!(delta.event, "delta");
        let text: String = serde_json::from_str(&delta.data).unwrap();
        if text == SLOW_OUTPUT {
            drop(events);
            return ChatOutcome::Disconnected;
        }
        assert_eq!(text, OUTPUT);

        let terminal = next_event(&mut events).await;
        let outcome = match terminal.event.as_str() {
            "done" => ChatOutcome::Completed,
            "error" => ChatOutcome::UpstreamFailed,
            event => panic!("unexpected terminal SSE event: {event}"),
        };
        assert!(
            timeout(Duration::from_secs(5), events.next())
                .await
                .expect("SSE body should close after its terminal event")
                .is_none()
        );
        outcome
    }

    async fn streaming_billing_app(
        pool: &PgPool,
        balance: i64,
        upstream: ConversationStream,
    ) -> (Router, String) {
        sqlx::query(
            "WITH previous AS (
                SELECT id, token_balance FROM tenants WHERE id = $1
             ), updated AS (
                UPDATE tenants SET token_balance = $2, rpm_limit = 200, updated_at = NOW()
                FROM previous WHERE tenants.id = previous.id
                RETURNING tenants.id, tenants.token_balance, previous.token_balance AS old_balance
             )
             INSERT INTO token_ledger (tenant_id, entry_type, delta, balance_after)
             SELECT id, 'adjustment', token_balance - old_balance, token_balance FROM updated",
        )
        .bind(DEFAULT_TENANT_ID)
        .bind(balance)
        .execute(pool)
        .await
        .unwrap();
        assert_balance(pool, balance).await;

        let owner = sqlx::query_as::<_, ai_db::UserRecord>(
            "INSERT INTO users (tenant_id, email, password_hash)
             VALUES ($1, 'stream-owner@example.test', 'test-hash') RETURNING *",
        )
        .bind(DEFAULT_TENANT_ID)
        .fetch_one(pool)
        .await
        .unwrap();
        let mut config = test_config();
        config.auth_required = true;
        config.jwt_secret = Some("billing-stream-test-authentication-secret".to_owned());
        let (token, _) = crate::auth::issue_access_token(&config, &owner).unwrap();
        let app = build_app(AppState::with_provider(
            config,
            pool.clone(),
            Arc::new(BillingProvider(Some(upstream))),
        ));
        (app, token)
    }

    async fn concurrent_chats(
        pool: &PgPool,
        app: &Router,
        token: &str,
    ) -> Vec<(Uuid, ChatOutcome)> {
        // Each conversation starts with empty history so its token estimate stays fixed.
        let mut conversations = Vec::with_capacity(CONCURRENT_CHATS);
        for _ in 0..CONCURRENT_CHATS {
            conversations.push(conversation(pool).await);
        }

        let barrier = Arc::new(Barrier::new(CONCURRENT_CHATS));
        let token = Arc::<str>::from(token);
        let mut tasks = JoinSet::new();
        for conv in conversations {
            let app = app.clone();
            let barrier = Arc::clone(&barrier);
            let token = Arc::clone(&token);
            tasks.spawn(async move {
                let path = format!("/api/conversations/{conv}/chat/stream");
                barrier.wait().await;
                let response =
                    billing_request(&app, &token, &path, Some(json!({ "prompt": PROMPT })), None)
                        .await;
                assert_eq!(
                    response.headers().get("x-ratelimit-limit"),
                    Some(&HeaderValue::from_static("200")),
                    "unexpected rate limit for {conv} ({})",
                    response.status()
                );
                let outcome = match response.status() {
                    StatusCode::OK => drain_or_disconnect(response).await,
                    StatusCode::PAYMENT_REQUIRED => ChatOutcome::InsufficientBalance,
                    status => panic!("unexpected streaming status for {conv}: {status}"),
                };
                (conv, outcome)
            });
        }

        let mut outcomes = Vec::with_capacity(CONCURRENT_CHATS);
        while let Some(result) = tasks.join_next().await {
            outcomes.push(result.unwrap());
        }
        outcomes
    }

    async fn wait_for_stream_settlements(pool: &PgPool, admitted: usize) -> Vec<TokenLedgerEntry> {
        timeout(Duration::from_secs(10), async {
            loop {
                let rows: Vec<TokenLedgerEntry> = sqlx::query_as(
                    "SELECT * FROM token_ledger WHERE tenant_id = $1 ORDER BY created_at, id",
                )
                .bind(DEFAULT_TENANT_ID)
                .fetch_all(pool)
                .await
                .unwrap();
                let mut reserves = rows.iter().filter(|row| row.entry_type == "reserve");
                if reserves.clone().count() == admitted
                    && reserves.all(|reserve| {
                        rows.iter().any(|row| {
                            row.entry_type == "refund" && row.reference_id == reserve.reference_id
                        })
                    })
                {
                    return rows;
                }
                sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("every admitted reservation should have a refund within 10 seconds")
    }

    fn assert_nonnegative_running_balance(rows: &[TokenLedgerEntry], expected: i64) {
        let mut total_delta = 0_i64;
        let mut out_degree: std::collections::HashMap<i64, usize> =
            std::collections::HashMap::new();
        let mut in_degree: std::collections::HashMap<i64, usize> = std::collections::HashMap::new();
        for row in rows {
            assert!(
                row.balance_after >= 0,
                "negative balance_after {} after {} ({})",
                row.balance_after,
                row.id,
                row.entry_type
            );
            let before = row.balance_after - row.delta;
            assert!(
                before >= 0,
                "negative balance before {} ({}): {}",
                row.id,
                row.entry_type,
                before
            );
            total_delta += row.delta;
            *out_degree.entry(before).or_insert(0) += 1;
            *in_degree.entry(row.balance_after).or_insert(0) += 1;
        }
        assert_eq!(total_delta, expected);

        // `created_at` uses PostgreSQL transaction start time (`NOW()`) and `id` is UUIDv4,
        // so serialize-order verification must inspect the state transition chain `(before -> balance_after)`.
        let states: std::collections::BTreeSet<i64> =
            out_degree.keys().chain(in_degree.keys()).copied().collect();
        if expected == 0 {
            assert!(out_degree.get(&0).copied().unwrap_or(0) >= 1);
            for state in states {
                assert_eq!(
                    in_degree.get(&state).copied().unwrap_or(0),
                    out_degree.get(&state).copied().unwrap_or(0),
                    "unbalanced ledger transition degree at state {state}"
                );
            }
        } else {
            for state in states {
                let in_cnt = in_degree.get(&state).copied().unwrap_or(0) as isize;
                let out_cnt = out_degree.get(&state).copied().unwrap_or(0) as isize;
                let expected_net = if state == 0 {
                    -1
                } else if state == expected {
                    1
                } else {
                    0
                };
                assert_eq!(
                    in_cnt - out_cnt,
                    expected_net,
                    "unbalanced ledger transition degree at state {state}"
                );
            }
        }
    }

    async fn assert_streaming_balance(pool: &PgPool, app: &Router, token: &str, expected: i64) {
        assert!(expected >= 0, "negative final balance: {expected}");
        assert_balance(pool, expected).await;
        let response = billing_request(app, token, "/api/billing/summary", None, None).await;
        assert_eq!(response.status(), StatusCode::OK);
        let summary = json_body(response).await;
        assert_eq!(summary["reconciled"], true);
        assert_eq!(summary["token_balance"], expected);
        assert_eq!(summary["rpm_limit"], 200);
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn concurrent_64_streaming_requests_never_overdraw_and_conserve_ledger(pool: PgPool) {
        let reserve = estimate_chat_reserve(count_tokens(PROMPT));
        let actual = count_tokens(PROMPT) + count_tokens(OUTPUT);
        let initial_balance = reserve * 6 + reserve / 2;
        let (app, token) = streaming_billing_app(
            &pool,
            initial_balance,
            ConversationStream::Delayed(Duration::from_millis(15)),
        )
        .await;

        let (mut admitted, mut rejected_402) = (0_usize, 0_usize);
        for (_, outcome) in concurrent_chats(&pool, &app, &token).await {
            match outcome {
                ChatOutcome::Completed => admitted += 1,
                ChatOutcome::InsufficientBalance => rejected_402 += 1,
                outcome => panic!("delayed stream should complete: {outcome:?}"),
            }
        }
        assert!(admitted >= 6, "only {admitted} streams were admitted");
        assert!(
            rejected_402 > 0,
            "the burst should exhaust available reserves"
        );
        assert_eq!(admitted + rejected_402, CONCURRENT_CHATS);

        let rows = wait_for_stream_settlements(&pool, admitted).await;
        for entry in rows.iter().filter(|row| row.entry_type == "reserve") {
            assert_eq!(entry.delta, -reserve);
            assert_settled(&rows, entry, actual);
        }
        let expected = initial_balance - admitted as i64 * actual;
        assert_streaming_balance(&pool, &app, &token, expected).await;
        assert_nonnegative_running_balance(&rows, expected);
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn concurrent_64_streaming_requests_with_failures_and_disconnects_conserve_ledger(
        pool: PgPool,
    ) {
        let prompt_tokens = count_tokens(PROMPT);
        let reserve = estimate_chat_reserve(prompt_tokens);
        let initial_balance = reserve * 8 + reserve / 2;
        let (app, token) = streaming_billing_app(
            &pool,
            initial_balance,
            ConversationStream::Mixed {
                next: Arc::new(AtomicUsize::new(0)),
                delay: Duration::from_millis(15),
            },
        )
        .await;

        let outcomes = concurrent_chats(&pool, &app, &token).await;
        let rejected_402 = outcomes
            .iter()
            .filter(|(_, outcome)| *outcome == ChatOutcome::InsufficientBalance)
            .count();
        let admitted = outcomes.len() - rejected_402;
        assert!(admitted > 0);
        assert!(
            rejected_402 > 0,
            "the burst should exhaust available reserves"
        );
        assert_eq!(admitted + rejected_402, CONCURRENT_CHATS);
        for expected in [
            ChatOutcome::Completed,
            ChatOutcome::UpstreamFailed,
            ChatOutcome::Disconnected,
        ] {
            assert!(
                outcomes.iter().any(|(_, outcome)| *outcome == expected),
                "missing {expected:?} stream"
            );
        }

        let rows = wait_for_stream_settlements(&pool, admitted).await;
        let mut spent = 0;
        for (conv, outcome) in outcomes {
            let entry = rows.iter().find(|row| {
                row.entry_type == "reserve" && row.metadata["conversation_id"] == json!(conv)
            });
            if outcome == ChatOutcome::InsufficientBalance {
                assert!(entry.is_none(), "rejected request {conv} wrote a reserve");
                continue;
            }
            let entry = entry.expect("admitted request must have a reserve");
            assert_eq!(entry.delta, -reserve);
            if outcome == ChatOutcome::UpstreamFailed {
                assert_refunded(&rows, entry, "stream_reply_failed");
                continue;
            }
            let interrupted = outcome == ChatOutcome::Disconnected;
            let output = if interrupted { SLOW_OUTPUT } else { OUTPUT };
            let actual = prompt_tokens + count_tokens(output);
            assert_settled(&rows, entry, actual);
            let commit = related_entries(&rows, entry)
                .into_iter()
                .find(|row| row.entry_type == "commit")
                .unwrap();
            assert_eq!(commit.metadata["interrupted"], interrupted);
            spent += actual;
        }
        let expected = initial_balance - spent;
        assert_streaming_balance(&pool, &app, &token, expected).await;
        assert_nonnegative_running_balance(&rows, expected);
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
        let state = AppState::new(test_config(), pool.clone());
        let guard = TokenReservationGuard::reserve(
            &state,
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
