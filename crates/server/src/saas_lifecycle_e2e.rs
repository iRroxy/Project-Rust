use std::{
    net::{IpAddr, Ipv4Addr},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use ai_core::{
    AgentMessage, ModelSelection, ModelSelectionError,
    llm::{ChatMessage, ToolChatResponse, ToolChoice, ToolDefinition},
    provider::{BoxFuture, ModelProvider, TokenStream},
};
use ai_db::PgPool;
use axum::{
    Router,
    body::Body,
    http::{Method, Request, StatusCode, header},
    response::Response,
};
use eventsource_stream::Eventsource;
use http_body_util::{BodyDataStream, BodyExt};
use serde_json::{Value, json};
use tokio_stream::StreamExt;
use tower::ServiceExt;
use uuid::Uuid;

use crate::{
    billing::sign_webhook_payload,
    build_app,
    rate_limit::{RateLimitBackend, RateLimitConfig},
    semantic_cache::{X_CACHE, X_CACHE_SAVED_TOKENS, X_CACHE_SIMILARITY},
    state::{
        AppConfig, AppState, BillingConfig, DEFAULT_SHUTDOWN_DRAIN_TIMEOUT_SECS, EmbeddingConfig,
        RerankerConfig, SemanticCacheConfig, TelemetryConfig,
    },
};

const E2E_JWT_SECRET: &str = "day116-e2e-jwt-secret-at-least-32-bytes";
const E2E_WEBHOOK_SECRET: &str = "day116-e2e-billing-webhook-secret-32b";
const E2E_MCP_TOKEN: &str = "day116-e2e-mcp-auth-token";
const E2E_METRICS_TOKEN: &str = "day116-e2e-metrics-bearer-token";
const GROUNDED_REPLY: &str = "Acme semantic caching isolates tenants via kb_epoch [^1].";

#[derive(Default)]
struct CountingLifecycleModel {
    inference_calls: AtomicUsize,
}

impl CountingLifecycleModel {
    fn calls(&self) -> usize {
        self.inference_calls.load(Ordering::Acquire)
    }
}

impl ModelProvider for CountingLifecycleModel {
    fn resolve_model(&self, _selection: ModelSelection<'_>) -> Result<String, ModelSelectionError> {
        Ok("deepseek-chat".to_string())
    }

    fn chat_completion<'a>(
        &'a self,
        _messages: &'a [ChatMessage<'a>],
        _selection: ModelSelection<'a>,
    ) -> BoxFuture<'a, anyhow::Result<String>> {
        self.inference_calls.fetch_add(1, Ordering::AcqRel);
        Box::pin(async { Ok(GROUNDED_REPLY.to_string()) })
    }

    fn chat_stream<'a>(
        &'a self,
        _messages: &'a [ChatMessage<'a>],
        _selection: ModelSelection<'a>,
    ) -> BoxFuture<'a, anyhow::Result<TokenStream>> {
        self.inference_calls.fetch_add(1, Ordering::AcqRel);
        Box::pin(async {
            Ok(Box::pin(tokio_stream::once(Ok(GROUNDED_REPLY.to_string()))) as TokenStream)
        })
    }

    fn structured_completion<'a>(
        &'a self,
        _prompt: &'a str,
        _schema: &'a Value,
        _selection: ModelSelection<'a>,
    ) -> BoxFuture<'a, anyhow::Result<Value>> {
        self.inference_calls.fetch_add(1, Ordering::AcqRel);
        Box::pin(async {
            Ok(json!({
                "result": {
                    "title": "Lifecycle report",
                    "summary": GROUNDED_REPLY,
                    "key_points": ["tenant isolation"],
                    "score": 95
                }
            }))
        })
    }

    fn chat_with_tools<'a>(
        &'a self,
        _messages: &'a [AgentMessage],
        _tools: &'a [ToolDefinition],
        _tool_choice: Option<&'a ToolChoice>,
        _selection: ModelSelection<'a>,
    ) -> BoxFuture<'a, anyhow::Result<ToolChatResponse>> {
        self.inference_calls.fetch_add(1, Ordering::AcqRel);
        Box::pin(async {
            Ok(ToolChatResponse {
                content: Some(GROUNDED_REPLY.to_string()),
                tool_calls: Vec::new(),
                finish_reason: Some("stop".to_string()),
            })
        })
    }
}

fn e2e_production_config() -> AppConfig {
    let redis_url = std::env::var("REDIS_URL")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    AppConfig {
        app_env: "production".to_string(),
        host: IpAddr::V4(Ipv4Addr::UNSPECIFIED),
        port: 0,
        run_migrations: false,
        shutdown_drain_timeout_secs: DEFAULT_SHUTDOWN_DRAIN_TIMEOUT_SECS,
        cors_allow_origins: vec!["https://app.example.com".to_string()],
        llm_api_base: "https://api.deepseek.com/v1".to_string(),
        llm_api_key: "sk-day116-e2e-live-key".to_string(),
        llm_model: "deepseek-chat".to_string(),
        llm_reasoning_model: None,
        llm_reasoning_api_base: None,
        llm_reasoning_api_key: None,
        mcp_auth_token: Some(E2E_MCP_TOKEN.to_string()),
        jwt_secret: Some(E2E_JWT_SECRET.to_string()),
        jwt_ttl_secs: 3600,
        auth_required: true,
        embedding: EmbeddingConfig {
            provider: Some("mock".to_string()),
            ..EmbeddingConfig::default()
        },
        semantic_cache: SemanticCacheConfig::default(),
        reranker: RerankerConfig::default(),
        rate_limit: RateLimitConfig {
            backend: RateLimitBackend::Auto,
            redis_url,
            window_secs: 2,
            ..RateLimitConfig::default()
        },
        billing: BillingConfig {
            webhook_secret: Some(E2E_WEBHOOK_SECRET.to_string()),
            webhook_tolerance_secs: 300,
        },
        telemetry: TelemetryConfig {
            metrics_auth_token: Some(E2E_METRICS_TOKEN.to_string()),
            ..TelemetryConfig::default()
        },
        database_url: "postgres://ai_saas:ai_saas_dev@127.0.0.1:5432/ai_saas".to_string(),
        config_errors: Vec::new(),
    }
}

enum Credential<'a> {
    None,
    Bearer(&'a str),
    ApiKey(&'a str),
}

async fn send_request(
    app: &Router,
    method: Method,
    path: &str,
    cred: Credential<'_>,
    body: Option<Value>,
    extra_headers: &[(&str, &str)],
) -> Response {
    let mut builder = Request::builder().method(method).uri(path);
    match cred {
        Credential::None => {}
        Credential::Bearer(token) => {
            builder = builder.header(header::AUTHORIZATION, format!("Bearer {token}"));
        }
        Credential::ApiKey(key) => {
            builder = builder.header("x-api-key", key);
        }
    }
    for &(name, value) in extra_headers {
        builder = builder.header(name, value);
    }
    let body = match body {
        Some(payload) => {
            builder = builder.header(header::CONTENT_TYPE, "application/json");
            Body::from(payload.to_string())
        }
        None => Body::empty(),
    };
    app.clone()
        .oneshot(builder.body(body).unwrap())
        .await
        .unwrap()
}

async fn read_json(response: Response) -> Value {
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    serde_json::from_slice(&bytes).unwrap_or_else(|err| {
        panic!(
            "invalid JSON body ({err}): {}",
            String::from_utf8_lossy(&bytes)
        )
    })
}

async fn collect_sse_events(response: Response) -> Vec<(String, Value)> {
    let stream = BodyDataStream::new(response.into_body()).eventsource();
    tokio::pin!(stream);
    let mut events = Vec::new();
    while let Some(item) = tokio::time::timeout(Duration::from_secs(5), stream.next())
        .await
        .expect("SSE stream timed out")
    {
        let ev = item.expect("SSE parse failed");
        let parsed: Value = serde_json::from_str(&ev.data).unwrap_or_else(|_| json!(ev.data));
        events.push((ev.event, parsed));
    }
    events
}

async fn set_balance_with_ledger_adjustment(pool: &PgPool, tenant_id: Uuid, target_balance: i64) {
    let mut tx = pool.begin().await.unwrap();
    let current: i64 =
        sqlx::query_scalar("SELECT token_balance FROM tenants WHERE id = $1 FOR UPDATE")
            .bind(tenant_id)
            .fetch_one(&mut *tx)
            .await
            .unwrap();
    let delta = target_balance - current;
    sqlx::query("UPDATE tenants SET token_balance = $1, updated_at = NOW() WHERE id = $2")
        .bind(target_balance)
        .bind(tenant_id)
        .execute(&mut *tx)
        .await
        .unwrap();
    sqlx::query(
        "INSERT INTO token_ledger (tenant_id, entry_type, delta, balance_after, reference_id, metadata)
         VALUES ($1, 'adjustment', $2, $3, $4, $5)",
    )
    .bind(tenant_id)
    .bind(delta)
    .bind(target_balance)
    .bind(format!("e2e-drain-{}", Uuid::new_v4()))
    .bind(json!({ "reason": "e2e_402_threshold" }))
    .execute(&mut *tx)
    .await
    .unwrap();
    tx.commit().await.unwrap();
}

#[sqlx::test(migrations = "../../migrations")]
async fn full_saas_tenant_commercial_lifecycle_end_to_end(pool: PgPool) {
    let config = e2e_production_config();
    config
        .validate_for_startup()
        .expect("production E2E config must pass Day 112 startup validation");

    let model = Arc::new(CountingLifecycleModel::default());
    let state = AppState::with_provider(config, pool.clone(), model.clone());
    let app = build_app(state);

    // Stage 1: Fail-Closed auth & Day 112 security response headers on unauthenticated request.
    let unauth_resp = send_request(
        &app,
        Method::GET,
        "/api/conversations",
        Credential::None,
        None,
        &[],
    )
    .await;
    assert_eq!(unauth_resp.status(), StatusCode::UNAUTHORIZED);
    assert_eq!(
        unauth_resp.headers()[header::X_CONTENT_TYPE_OPTIONS],
        "nosniff"
    );
    assert_eq!(unauth_resp.headers()[header::X_FRAME_OPTIONS], "DENY");
    assert_eq!(
        unauth_resp.headers()[header::STRICT_TRANSPORT_SECURITY],
        "max-age=31536000; includeSubDomains"
    );
    assert!(uuid::Uuid::parse_str(unauth_resp.headers()["x-request-id"].to_str().unwrap()).is_ok());

    // Stage 2: Register Tenant A and Tenant B, verifying starter Free quota (100k tokens, 30 RPM).
    let reg_a = send_request(
        &app,
        Method::POST,
        "/api/auth/register",
        Credential::None,
        Some(json!({
            "email": "owner@acme-e2e.example",
            "password": "CorrectHorseBattery99!",
            "workspace_name": "Acme E2E"
        })),
        &[],
    )
    .await;
    assert_eq!(reg_a.status(), StatusCode::CREATED);
    let reg_a_json = read_json(reg_a).await;
    let jwt_a = reg_a_json["access_token"].as_str().unwrap().to_string();
    let tenant_a_id: Uuid = reg_a_json["tenant"]["id"]
        .as_str()
        .unwrap()
        .parse()
        .unwrap();
    assert_eq!(reg_a_json["tenant"]["plan_tier"], "free");
    assert_eq!(reg_a_json["tenant"]["token_balance"], 100_000);
    assert_eq!(reg_a_json["tenant"]["rpm_limit"], 30);

    let reg_b = send_request(
        &app,
        Method::POST,
        "/api/auth/register",
        Credential::None,
        Some(json!({
            "email": "rival@beta-e2e.example",
            "password": "CorrectHorseBattery88!",
            "workspace_name": "Beta E2E"
        })),
        &[],
    )
    .await;
    assert_eq!(reg_b.status(), StatusCode::CREATED);
    let reg_b_json = read_json(reg_b).await;
    let jwt_b = reg_b_json["access_token"].as_str().unwrap().to_string();

    // Stage 3: Create Tenant A Scoped API Key & verify X-API-Key authentication.
    let key_resp = send_request(
        &app,
        Method::POST,
        "/api/auth/api-keys",
        Credential::Bearer(&jwt_a),
        Some(json!({ "name": "lifecycle-e2e-key" })),
        &[],
    )
    .await;
    assert_eq!(key_resp.status(), StatusCode::CREATED);
    let key_json = read_json(key_resp).await;
    let api_key_a = key_json["api_key"].as_str().unwrap().to_string();
    let api_key_a_id = key_json["key"]["id"].as_str().unwrap().to_string();

    let me_resp = send_request(
        &app,
        Method::GET,
        "/api/auth/me",
        Credential::ApiKey(&api_key_a),
        None,
        &[],
    )
    .await;
    assert_eq!(me_resp.status(), StatusCode::OK);
    let me_json = read_json(me_resp).await;
    assert_eq!(me_json["auth_method"], "api_key");
    assert_eq!(me_json["tenant"]["id"], tenant_a_id.to_string());

    // Stage 4: Ingest doc & run Tenant A RAG conversation stream -> MISS, pre-auth reserve & settle.
    let ingest_a = send_request(
        &app,
        Method::POST,
        "/api/documents/ingest",
        Credential::ApiKey(&api_key_a),
        Some(json!({
            "filename": "guide.md",
            "content": "# Acme Cache Guide\n\nAcme semantic caching isolates tenants via kb_epoch and refunds tokens on hit."
        })),
        &[],
    )
    .await;
    assert_eq!(ingest_a.status(), StatusCode::OK);

    let conv_a1 = read_json(
        send_request(
            &app,
            Method::POST,
            "/api/conversations",
            Credential::ApiKey(&api_key_a),
            Some(json!({ "title": "Stage 4 Miss" })),
            &[],
        )
        .await,
    )
    .await;
    let conv_a1_id = conv_a1["id"].as_str().unwrap();

    let rag_question = "How does Acme semantic caching isolate tenants?";
    let miss_resp = send_request(
        &app,
        Method::POST,
        &format!("/api/conversations/{conv_a1_id}/chat/stream"),
        Credential::ApiKey(&api_key_a),
        Some(json!({
            "prompt": rag_question,
            "use_rag": true
        })),
        &[],
    )
    .await;
    assert_eq!(miss_resp.status(), StatusCode::OK);
    assert_eq!(miss_resp.headers()[X_CACHE], "MISS");
    assert_eq!(miss_resp.headers()[X_CACHE_SAVED_TOKENS], "0");
    let miss_events = collect_sse_events(miss_resp).await;
    assert!(miss_events.iter().any(|(ev, _)| ev == "citations"));
    assert!(miss_events.iter().any(|(ev, _)| ev == "delta"));
    let miss_done = miss_events
        .iter()
        .find(|(ev, _)| ev == "done")
        .map(|(_, data)| data)
        .expect("MISS stream must emit done");
    assert_eq!(miss_done["cache_hit"], Value::Null);
    assert_eq!(model.calls(), 1);

    let summary_after_miss = read_json(
        send_request(
            &app,
            Method::GET,
            "/api/billing/summary",
            Credential::Bearer(&jwt_a),
            None,
            &[],
        )
        .await,
    )
    .await;
    let balance_after_miss = summary_after_miss["token_balance"].as_i64().unwrap();
    assert!(
        balance_after_miss < 100_000,
        "expected debit after MISS, got {balance_after_miss}"
    );
    assert_eq!(summary_after_miss["reconciled"], true);
    assert!(
        summary_after_miss["ledger_summary"]["total_spent"]
            .as_i64()
            .unwrap()
            > 0
    );

    // Stage 5: Tenant A cache HIT (full refund, 0 upstream calls) & Tenant B cross-tenant MISS.
    let conv_a2 = read_json(
        send_request(
            &app,
            Method::POST,
            "/api/conversations",
            Credential::ApiKey(&api_key_a),
            Some(json!({ "title": "Stage 5 Hit" })),
            &[],
        )
        .await,
    )
    .await;
    let conv_a2_id = conv_a2["id"].as_str().unwrap();

    let hit_resp = send_request(
        &app,
        Method::POST,
        &format!("/api/conversations/{conv_a2_id}/chat/stream"),
        Credential::ApiKey(&api_key_a),
        Some(json!({
            "prompt": rag_question,
            "use_rag": true
        })),
        &[],
    )
    .await;
    assert_eq!(hit_resp.status(), StatusCode::OK);
    assert_eq!(hit_resp.headers()[X_CACHE], "HIT");
    assert_eq!(hit_resp.headers()[X_CACHE_SIMILARITY], "1.0000");
    let saved_header: u64 = hit_resp.headers()[X_CACHE_SAVED_TOKENS]
        .to_str()
        .unwrap()
        .parse()
        .unwrap();
    assert!(saved_header > 0);
    let hit_events = collect_sse_events(hit_resp).await;
    let hit_done = hit_events
        .iter()
        .find(|(ev, _)| ev == "done")
        .map(|(_, data)| data)
        .expect("HIT stream must emit done");
    assert_eq!(hit_done["cache_hit"], true);
    assert_eq!(model.calls(), 1, "cache HIT must not invoke upstream LLM");

    let summary_after_hit = read_json(
        send_request(
            &app,
            Method::GET,
            "/api/billing/summary",
            Credential::Bearer(&jwt_a),
            None,
            &[],
        )
        .await,
    )
    .await;
    assert_eq!(
        summary_after_hit["token_balance"].as_i64().unwrap(),
        balance_after_miss,
        "semantic cache HIT must refund reservation completely"
    );

    let conv_b1 = read_json(
        send_request(
            &app,
            Method::POST,
            "/api/conversations",
            Credential::Bearer(&jwt_b),
            Some(json!({ "title": "Tenant B Isolation" })),
            &[],
        )
        .await,
    )
    .await;
    let conv_b1_id = conv_b1["id"].as_str().unwrap();
    let tenant_b_resp = send_request(
        &app,
        Method::POST,
        &format!("/api/conversations/{conv_b1_id}/chat/stream"),
        Credential::Bearer(&jwt_b),
        Some(json!({
            "prompt": rag_question,
            "use_rag": true
        })),
        &[],
    )
    .await;
    assert_eq!(tenant_b_resp.status(), StatusCode::OK);
    assert_eq!(tenant_b_resp.headers()[X_CACHE], "MISS");
    let _ = collect_sse_events(tenant_b_resp).await;
    assert_eq!(model.calls(), 2, "Tenant B must not hit Tenant A's cache");

    // Stage 6: Sliding-window rate limit (429 + Retry-After) & window recovery.
    sqlx::query("UPDATE tenants SET rpm_limit = 3 WHERE id = $1")
        .bind(tenant_a_id)
        .execute(&pool)
        .await
        .unwrap();
    // Wait for prior requests from Stages 3-5 to age out of the 2-second sliding window.
    tokio::time::sleep(Duration::from_millis(2150)).await;

    for expected_remaining in [2u64, 1, 0] {
        let ok_resp = send_request(
            &app,
            Method::POST,
            "/api/echo",
            Credential::ApiKey(&api_key_a),
            Some(json!({ "message": "rate limit probe" })),
            &[],
        )
        .await;
        assert_eq!(ok_resp.status(), StatusCode::OK);
        assert_eq!(ok_resp.headers()["x-ratelimit-limit"], "3");
        assert_eq!(
            ok_resp.headers()["x-ratelimit-remaining"],
            expected_remaining.to_string().as_str()
        );
    }
    let throttled = send_request(
        &app,
        Method::POST,
        "/api/echo",
        Credential::ApiKey(&api_key_a),
        Some(json!({ "message": "exceeded" })),
        &[],
    )
    .await;
    assert_eq!(throttled.status(), StatusCode::TOO_MANY_REQUESTS);
    let retry_after: u64 = throttled.headers()[header::RETRY_AFTER]
        .to_str()
        .unwrap()
        .parse()
        .unwrap();
    assert!(retry_after >= 1);

    tokio::time::sleep(Duration::from_millis(2150)).await;
    let recovered = send_request(
        &app,
        Method::POST,
        "/api/echo",
        Credential::ApiKey(&api_key_a),
        Some(json!({ "message": "window recovered" })),
        &[],
    )
    .await;
    assert_eq!(recovered.status(), StatusCode::OK);

    // Restore Free-tier 30 RPM before Stage 7 so 402 quota exhaustion is deterministic.
    sqlx::query("UPDATE tenants SET rpm_limit = 30 WHERE id = $1")
        .bind(tenant_a_id)
        .execute(&pool)
        .await
        .unwrap();

    // Stage 7: Quota exhaustion -> 402 Payment Required before upstream call.
    set_balance_with_ledger_adjustment(&pool, tenant_a_id, 5).await;

    let conv_a3 = read_json(
        send_request(
            &app,
            Method::POST,
            "/api/conversations",
            Credential::ApiKey(&api_key_a),
            Some(json!({ "title": "Stage 7 Low Quota" })),
            &[],
        )
        .await,
    )
    .await;
    let conv_a3_id = conv_a3["id"].as_str().unwrap();
    let blocked_question = "Explain billing ledger reconciliation guarantees in detail.";
    let ledger_state = || {
        sqlx::query_as::<_, (i64, i64)>(
            "SELECT count(*), COALESCE(sum(delta), 0)::bigint FROM token_ledger WHERE tenant_id = $1",
        )
        .bind(tenant_a_id)
        .fetch_one(&pool)
    };
    let before_block = ledger_state().await.unwrap();
    for path in [
        "/api/analyze",
        "/api/chat",
        "/api/chat/rag/stream",
        &format!("/api/conversations/{conv_a3_id}/chat/stream"),
    ] {
        let response = send_request(
            &app,
            Method::POST,
            path,
            Credential::ApiKey(&api_key_a),
            Some(json!({ "prompt": blocked_question, "use_rag": true })),
            &[],
        )
        .await;
        assert_eq!(response.status(), StatusCode::PAYMENT_REQUIRED, "{path}");
    }
    assert_eq!(model.calls(), 2, "402 block must not reach upstream LLM");
    assert_eq!(ledger_state().await.unwrap(), before_block);

    // Stage 8: Billing intent + HMAC Webhook Pro upgrade + idempotent replay.
    let intent_resp = send_request(
        &app,
        Method::POST,
        "/api/billing/intents",
        Credential::Bearer(&jwt_a),
        Some(json!({ "package_id": "pro_monthly" })),
        &[("idempotency-key", "day116-intent-pro-001")],
    )
    .await;
    assert_eq!(intent_resp.status(), StatusCode::CREATED);
    let intent_json = read_json(intent_resp).await;
    let intent_id = intent_json["intent"]["id"].as_str().unwrap().to_string();

    let webhook_body = json!({
        "event_id": "evt_day116_pro_upgrade_001",
        "event_type": "checkout.completed",
        "provider": "stripe_test",
        "tenant_id": tenant_a_id,
        "intent_id": intent_id,
        "package_id": "pro_monthly"
    })
    .to_string();

    let bad_sig_resp = send_request(
        &app,
        Method::POST,
        "/api/webhooks/billing",
        Credential::None,
        Some(serde_json::from_str(&webhook_body).unwrap()),
        &[("x-billing-signature", "t=1700000000,v1=deadbeef")],
    )
    .await;
    assert_eq!(bad_sig_resp.status(), StatusCode::UNAUTHORIZED);

    let now_ts = chrono::Utc::now().timestamp();
    let sig_header = sign_webhook_payload(E2E_WEBHOOK_SECRET, now_ts, webhook_body.as_bytes());
    let raw_webhook_req = Request::builder()
        .method(Method::POST)
        .uri("/api/webhooks/billing")
        .header(header::CONTENT_TYPE, "application/json")
        .header("x-billing-signature", &sig_header)
        .body(Body::from(webhook_body.clone()))
        .unwrap();
    let webhook_ok = app.clone().oneshot(raw_webhook_req).await.unwrap();
    assert_eq!(webhook_ok.status(), StatusCode::OK);
    let webhook_json = read_json(webhook_ok).await;
    assert_eq!(webhook_json["duplicate"], false);
    assert_eq!(webhook_json["plan_tier"], "pro");
    assert_eq!(webhook_json["rpm_limit"], 120);
    assert_eq!(webhook_json["tokens_granted"], 1_000_000);
    assert_eq!(webhook_json["token_balance"], 1_000_005);
    assert_eq!(webhook_json["intent_status"], "completed");

    let replay_req = Request::builder()
        .method(Method::POST)
        .uri("/api/webhooks/billing")
        .header(header::CONTENT_TYPE, "application/json")
        .header("x-billing-signature", &sig_header)
        .body(Body::from(webhook_body))
        .unwrap();
    let replay_ok = app.clone().oneshot(replay_req).await.unwrap();
    assert_eq!(replay_ok.status(), StatusCode::OK);
    let replay_json = read_json(replay_ok).await;
    assert_eq!(replay_json["duplicate"], true);
    assert_eq!(replay_json["token_balance"], 1_000_005);

    // Stage 9: Balance recovery -> KB invalidation -> Analytics -> Metrics -> Key Revocation.
    let conv_a4 = read_json(
        send_request(
            &app,
            Method::POST,
            "/api/conversations",
            Credential::ApiKey(&api_key_a),
            Some(json!({ "title": "Stage 9 Recovered" })),
            &[],
        )
        .await,
    )
    .await;
    let conv_a4_id = conv_a4["id"].as_str().unwrap();
    let recovered_chat = send_request(
        &app,
        Method::POST,
        &format!("/api/conversations/{conv_a4_id}/chat/stream"),
        Credential::ApiKey(&api_key_a),
        Some(json!({
            "prompt": blocked_question,
            "use_rag": true
        })),
        &[],
    )
    .await;
    assert_eq!(recovered_chat.status(), StatusCode::OK);
    assert_eq!(recovered_chat.headers()[X_CACHE], "MISS");
    let _ = collect_sse_events(recovered_chat).await;
    assert_eq!(model.calls(), 3);

    // Ingest new knowledge doc -> bumps kb_epoch -> invalidates cached Stage 4 query.
    let ingest_v2 = send_request(
        &app,
        Method::POST,
        "/api/documents/ingest",
        Credential::ApiKey(&api_key_a),
        Some(json!({
            "filename": "guide-v2.md",
            "content": "# Acme Cache Guide v2\n\nUpdated knowledge forces automatic kb_epoch cache invalidation."
        })),
        &[],
    )
    .await;
    assert_eq!(ingest_v2.status(), StatusCode::OK);

    let conv_a5 = read_json(
        send_request(
            &app,
            Method::POST,
            "/api/conversations",
            Credential::ApiKey(&api_key_a),
            Some(json!({ "title": "Stage 9 Invalidated" })),
            &[],
        )
        .await,
    )
    .await;
    let conv_a5_id = conv_a5["id"].as_str().unwrap();
    let invalidated_resp = send_request(
        &app,
        Method::POST,
        &format!("/api/conversations/{conv_a5_id}/chat/stream"),
        Credential::ApiKey(&api_key_a),
        Some(json!({
            "prompt": rag_question,
            "use_rag": true
        })),
        &[],
    )
    .await;
    assert_eq!(invalidated_resp.status(), StatusCode::OK);
    assert_eq!(
        invalidated_resp.headers()[X_CACHE],
        "MISS",
        "document mutation must invalidate prior semantic cache entries via kb_epoch"
    );
    let _ = collect_sse_events(invalidated_resp).await;
    assert_eq!(model.calls(), 4);

    // Billing summary reconciliation & ledger entry types.
    let final_summary = read_json(
        send_request(
            &app,
            Method::GET,
            "/api/billing/summary",
            Credential::Bearer(&jwt_a),
            None,
            &[],
        )
        .await,
    )
    .await;
    assert_eq!(final_summary["plan_tier"], "pro");
    assert_eq!(final_summary["rpm_limit"], 120);
    assert_eq!(final_summary["reconciled"], true);
    assert!(final_summary["token_balance"].as_i64().unwrap() < 1_000_005);

    let ledger = read_json(
        send_request(
            &app,
            Method::GET,
            "/api/billing/ledger?limit=50",
            Credential::Bearer(&jwt_a),
            None,
            &[],
        )
        .await,
    )
    .await;
    let entry_types: Vec<&str> = ledger["items"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|item| item["entry_type"].as_str())
        .collect();
    assert!(entry_types.contains(&"grant"));
    assert!(entry_types.contains(&"purchase"));
    assert!(entry_types.contains(&"adjustment"));
    let items = ledger["items"].as_array().unwrap();
    let entries = |entry_type: &str| -> Vec<_> {
        items
            .iter()
            .filter(|item| item["entry_type"] == entry_type)
            .collect()
    };
    let reserves = entries("reserve");
    let refunds = entries("refund");
    let commits = entries("commit");
    assert_eq!((reserves.len(), commits.len(), refunds.len()), (4, 3, 4));
    for reserve in reserves {
        let reference = reserve["reference_id"].as_str().unwrap();
        let deltas: Vec<_> = items
            .iter()
            .filter(|item| item["reference_id"] == reference)
            .collect();
        let net: i64 = deltas
            .iter()
            .map(|item| item["delta"].as_i64().unwrap())
            .sum();
        match deltas.as_slice() {
            [_, _] => {
                let refund = refunds
                    .iter()
                    .find(|item| item["reference_id"] == reference)
                    .unwrap();
                assert_eq!(refund["metadata"]["reason"], "semantic_cache_hit");
                assert_eq!(net, 0);
            }
            [_, _, _] => {
                let commit = commits
                    .iter()
                    .find(|item| item["reference_id"] == reference)
                    .unwrap();
                assert!(refunds.iter().any(|item| item["reference_id"] == reference));
                let actual = commit["metadata"]["actual_tokens"].as_i64().unwrap();
                assert!(actual > 0);
                assert_eq!(net, -actual);
            }
            _ => panic!("unexpected ledger entries for {reference}: {deltas:?}"),
        }
    }
    let ledger_balance: i64 = items
        .iter()
        .map(|item| item["delta"].as_i64().unwrap())
        .sum();
    assert_eq!(final_summary["token_balance"], ledger_balance);

    // Tenant analytics isolation & cache metrics.
    let analytics_a = read_json(
        send_request(
            &app,
            Method::GET,
            "/api/analytics/overview?days=30",
            Credential::Bearer(&jwt_a),
            None,
            &[],
        )
        .await,
    )
    .await;
    assert!(analytics_a["total_requests"].as_i64().unwrap() >= 4);
    assert!(analytics_a["cache_hits"].as_i64().unwrap() >= 1);
    assert!(analytics_a["saved_tokens"].as_i64().unwrap() > 0);

    let analytics_b = read_json(
        send_request(
            &app,
            Method::GET,
            "/api/analytics/overview?days=30",
            Credential::Bearer(&jwt_b),
            None,
            &[],
        )
        .await,
    )
    .await;
    assert_eq!(analytics_b["total_requests"].as_i64().unwrap(), 1);
    assert_eq!(analytics_b["cache_hits"].as_i64().unwrap(), 0);

    // Metrics Bearer token guard + Prometheus output.
    let metrics_unauth =
        send_request(&app, Method::GET, "/metrics", Credential::None, None, &[]).await;
    assert_eq!(metrics_unauth.status(), StatusCode::UNAUTHORIZED);
    let metrics_ok = send_request(
        &app,
        Method::GET,
        "/metrics",
        Credential::Bearer(E2E_METRICS_TOKEN),
        None,
        &[],
    )
    .await;
    assert_eq!(metrics_ok.status(), StatusCode::OK);
    let metrics_body = String::from_utf8(
        metrics_ok
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();
    assert!(metrics_body.contains("ai_saas_http_requests_total"));
    assert!(metrics_body.contains("ai_semantic_cache_requests_total"));
    assert!(metrics_body.contains("ai_semantic_cache_saved_tokens_total"));

    // Immediate API Key revocation.
    let revoke = send_request(
        &app,
        Method::DELETE,
        &format!("/api/auth/api-keys/{api_key_a_id}"),
        Credential::Bearer(&jwt_a),
        None,
        &[],
    )
    .await;
    assert_eq!(revoke.status(), StatusCode::NO_CONTENT);

    let revoked_call = send_request(
        &app,
        Method::GET,
        "/api/auth/me",
        Credential::ApiKey(&api_key_a),
        None,
        &[],
    )
    .await;
    assert_eq!(revoked_call.status(), StatusCode::UNAUTHORIZED);
}
