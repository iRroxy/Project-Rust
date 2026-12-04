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
    use crate::{build_app, state::AppState, tests::test_config};
    use axum::{
        body::Body,
        http::{HeaderValue, Request, header},
    };
    use tower::ServiceExt;

    const WEBHOOK_SECRET: &str = "whsec_test_secret_with_at_least_32_bytes";

    #[test]
    fn billing_webhook_signer_matches_hmac_vector() {
        assert_eq!(
            sign_webhook_payload(WEBHOOK_SECRET, 1_700_000_000, b"{ }\n"),
            "t=1700000000,v1=5fa3d2c50e4c4e42acd2b8bf45668d7de931e30d62355c0dfd2c4d952613c7c2"
        );
        assert!(count_tokens("hello billing") > 0);
    }

    #[tokio::test]
    async fn billing_webhook_enforces_signature_before_db() {
        let mut cfg = test_config(None);
        cfg.app_env = "production".to_owned();
        cfg.cors_allow_origins = vec!["https://app.example.com".into()];
        cfg.auth_required = true;
        cfg.jwt_secret = Some("billing-webhook-test-authentication-secret".to_owned());
        cfg.billing.webhook_secret = Some(WEBHOOK_SECRET.to_owned());
        let db = ai_db::connect_lazy("postgres://test:test@127.0.0.1:1/test").unwrap();
        let app = build_app(AppState::new(cfg, db));
        let now = chrono::Utc::now().timestamp();
        let sig = HeaderValue::from_str(&sign_webhook_payload(WEBHOOK_SECRET, now, b"{")).unwrap();

        for (body, hdr, status) in [
            ("{", None, StatusCode::UNAUTHORIZED),
            ("{ ", Some(sig.clone()), StatusCode::UNAUTHORIZED),
            ("{", Some(sig), StatusCode::BAD_REQUEST),
        ] {
            let mut req = Request::post("/api/webhooks/billing")
                .header(header::CONTENT_TYPE, "application/json");
            if let Some(h) = hdr {
                req = req.header(BILLING_SIGNATURE_HEADER, h);
            }
            assert_eq!(
                app.clone()
                    .oneshot(req.body(Body::from(body)).unwrap())
                    .await
                    .unwrap()
                    .status(),
                status
            );
        }
    }
}
