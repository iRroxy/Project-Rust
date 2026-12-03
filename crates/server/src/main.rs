mod agent;
mod agent_memory;
mod analytics;
mod auth;
pub mod billing;
mod conversations;
mod documents;
mod error;
mod mcp;
mod rag;
mod rate_limit;
#[cfg(test)]
mod saas_lifecycle_e2e;
#[cfg(test)]
mod saas_perf_bench;
mod search;
mod security;
#[cfg(test)]
mod security_audit;
pub mod semantic_cache;
mod state;
mod stream;
mod telemetry;

use crate::{
    analytics::Usage,
    auth::TenantContext,
    billing::{TokenReservationGuard, count_tokens},
    error::{AppError, AppResult},
    state::{AppConfig, AppState, ModelsInfo},
    telemetry::{LlmEndpoint, LlmOutcome},
};
use ai_core::{ModelTier, SystemInfo, llm::ChatMessage, report::TechReport};
use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, State},
    http::{HeaderName, HeaderValue, Method, StatusCode, header},
    middleware,
    routing::{delete, get, post},
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{
    net::SocketAddr,
    time::{Duration, Instant},
};
use tower_http::{cors::CorsLayer, timeout::TimeoutLayer};

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
    environment: String,
    system: SystemInfo,
    rate_limiter: ai_core::RateLimiterHealth,
}

async fn health_check(State(state): State<AppState>) -> AppResult<Json<HealthResponse>> {
    tracing::debug!("Health check endpoint called");
    Ok(Json(HealthResponse {
        status: "ok",
        environment: state.config.app_env.clone(),
        system: SystemInfo::current(),
        rate_limiter: state.rate_limiter.health_check().await,
    }))
}

async fn list_models(State(state): State<AppState>) -> AppResult<Json<ModelsInfo>> {
    Ok(Json(state.models_info().clone()))
}

#[derive(Deserialize)]
struct AnalyzeRequest {
    prompt: String,
    #[serde(default)]
    tier: Option<ModelTier>,
    #[serde(default)]
    model: Option<String>,
}

/// POST /api/analyze - Generates a validated structured TechReport
async fn analyze(
    State(state): State<AppState>,
    ctx: TenantContext,
    Json(payload): Json<AnalyzeRequest>,
) -> AppResult<Json<TechReport>> {
    let started = Instant::now();
    let prompt = payload.prompt.trim();
    if prompt.is_empty() {
        return Err(AppError::BadRequest("prompt cannot be empty".to_string()));
    }

    let selection = state.resolve_model_selection(payload.tier, payload.model.as_deref())?;
    let endpoint = LlmEndpoint::Analyze;
    let usage = Usage::start_at(&state, &ctx, endpoint, selection, started);
    let input_tokens = count_tokens(prompt);
    let guard = TokenReservationGuard::reserve_chat(&state, &ctx, endpoint, input_tokens).await?;
    let metrics = state.start_llm_request(endpoint, selection);
    let report: TechReport =
        match ai_core::provider::generate_structured(&*state.llm, prompt, selection).await {
            Ok(report) => report,
            Err(error) => {
                guard
                    .refund_best_effort(json!({ "reason": "upstream_failed" }))
                    .await;
                metrics.finish(LlmOutcome::Error, input_tokens, 0);
                usage.record(&state, LlmOutcome::Error, input_tokens, 0);
                return Err(error.into());
            }
        };
    let output_tokens = count_tokens(
        &serde_json::to_string(&report).map_err(|error| AppError::Internal(error.into()))?,
    );
    let settlement = guard.commit(input_tokens.saturating_add(output_tokens), json!({
        "endpoint": endpoint.as_str(), "input_tokens": input_tokens, "output_tokens": output_tokens,
    })).await;
    let outcome = if settlement.is_ok() {
        LlmOutcome::Ok
    } else {
        LlmOutcome::Error
    };
    metrics.finish(outcome, input_tokens, output_tokens);
    usage.record(&state, outcome, input_tokens, output_tokens);
    settlement?;
    Ok(Json(report))
}

#[derive(Deserialize)]
struct EchoRequest {
    message: String,
}

#[derive(Serialize)]
struct EchoResponse {
    reply: String,
    length: usize,
}

async fn echo(Json(payload): Json<EchoRequest>) -> AppResult<Json<EchoResponse>> {
    let trimmed = payload.message.trim();
    if trimmed.is_empty() {
        return Err(AppError::BadRequest("message cannot be empty".to_string()));
    }

    Ok(Json(EchoResponse {
        reply: format!("Echo: {}", trimmed),
        length: trimmed.chars().count(),
    }))
}

#[derive(Deserialize)]
struct ChatRequest {
    prompt: String,
    #[serde(default)]
    tier: Option<ModelTier>,
    #[serde(default)]
    model: Option<String>,
}

#[derive(Serialize)]
struct ChatResponse {
    reply: String,
}

async fn chat(
    State(state): State<AppState>,
    ctx: TenantContext,
    Json(payload): Json<ChatRequest>,
) -> AppResult<Json<ChatResponse>> {
    let started = Instant::now();
    let prompt = payload.prompt.trim();
    if prompt.is_empty() {
        return Err(AppError::BadRequest("prompt cannot be empty".to_string()));
    }

    let selection = state.resolve_model_selection(payload.tier, payload.model.as_deref())?;
    let usage = Usage::start_at(&state, &ctx, LlmEndpoint::Chat, selection, started);
    let input_tokens = count_tokens(prompt);
    let guard =
        TokenReservationGuard::reserve_chat(&state, &ctx, LlmEndpoint::Chat, input_tokens).await?;
    let metrics = state.start_llm_request(LlmEndpoint::Chat, selection);
    let result = state
        .llm
        .chat_completion(
            &[ChatMessage {
                role: "user",
                content: prompt,
            }],
            selection,
        )
        .await;
    let reply = match result {
        Ok(reply) => {
            let output_tokens = count_tokens(&reply);
            let settlement = guard.commit(input_tokens.saturating_add(output_tokens), json!({
                "endpoint": LlmEndpoint::Chat.as_str(), "input_tokens": input_tokens, "output_tokens": output_tokens,
            })).await;
            let outcome = if settlement.is_ok() {
                LlmOutcome::Ok
            } else {
                LlmOutcome::Error
            };
            metrics.finish(outcome, input_tokens, output_tokens);
            usage.record(&state, outcome, input_tokens, output_tokens);
            settlement?;
            reply
        }
        Err(error) => {
            guard
                .refund_best_effort(json!({ "reason": "upstream_failed" }))
                .await;
            metrics.finish(LlmOutcome::Error, input_tokens, 0);
            usage.record(&state, LlmOutcome::Error, input_tokens, 0);
            return Err(error.into());
        }
    };
    Ok(Json(ChatResponse { reply }))
}

#[tokio::main]
async fn main() {
    dotenvy::dotenv().ok();
    let config = AppConfig::from_env();
    let _telemetry_guard =
        telemetry::init_tracing(&config.telemetry).expect("Failed to initialize tracing");

    if let Err(err) = config.validate_for_startup() {
        tracing::error!(error = %err, "Startup configuration validation failed (fail-closed)");
        eprintln!("Startup configuration validation failed:\n{err}");
        std::process::exit(1);
    }

    let host = config.host;
    let port = config.port;
    let run_migrations = config.run_migrations;
    let drain_timeout = Duration::from_secs(config.shutdown_drain_timeout_secs);
    let db = ai_db::connect(&config.database_url)
        .await
        .expect("Failed to connect to PostgreSQL");
    tracing::info!("database pool ready");

    if run_migrations {
        ai_db::run_migrations(&db)
            .await
            .expect("Failed to run database migrations");
        tracing::info!("database migrations up to date");
    }

    let state = AppState::new(config, db);
    let limiter = state.rate_limiter.clone();
    tokio::spawn(async move {
        let health = limiter.health_check().await;
        if health.healthy {
            tracing::info!(rate_limiter = ?health, "Rate limiter startup probe succeeded");
        } else {
            tracing::warn!(rate_limiter = ?health, "Rate limiter startup probe failed");
        }
    });
    let app = build_app(state.clone());

    let addr = SocketAddr::from((host, port));
    tracing::info!("server listening on http://{}", addr);

    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .expect("Failed to bind TCP listener");

    security::serve_with_drain_timeout(
        listener,
        app,
        shutdown_signal(),
        drain_timeout,
        state.background_tasks,
        Some(state.usage_recorder),
    )
    .await
    .expect("Server error");
}

pub fn build_app(state: AppState) -> Router {
    let allowed_origins: Vec<HeaderValue> = state
        .config
        .cors_allow_origins
        .iter()
        .map(|origin| {
            crate::state::canonical_cors_origin(origin, state.config.is_production())
                .unwrap_or_else(|error| panic!("Invalid CORS origin: {error}"))
                .parse::<HeaderValue>()
                .unwrap_or_else(|_| panic!("Invalid CORS origin header value: {origin}"))
        })
        .collect();

    let cors = CorsLayer::new()
        .allow_origin(allowed_origins)
        .allow_methods([Method::GET, Method::POST, Method::DELETE, Method::OPTIONS])
        .allow_headers([
            header::CONTENT_TYPE,
            header::AUTHORIZATION,
            HeaderName::from_static("x-api-key"),
            HeaderName::from_static("idempotency-key"),
            HeaderName::from_static("x-billing-signature"),
            security::X_REQUEST_ID,
            HeaderName::from_static("traceparent"),
            HeaderName::from_static("tracestate"),
        ])
        .expose_headers([
            header::RETRY_AFTER,
            security::X_REQUEST_ID,
            HeaderName::from_static("x-ratelimit-limit"),
            HeaderName::from_static("x-ratelimit-remaining"),
            HeaderName::from_static("x-ratelimit-reset"),
            HeaderName::from_static("x-ratelimit-degraded"),
            semantic_cache::X_CACHE,
            semantic_cache::X_CACHE_SAVED_TOKENS,
            semantic_cache::X_CACHE_SIMILARITY,
        ]);

    let public_routes = Router::new()
        .route("/metrics", get(telemetry::metrics_handler))
        .route("/api/health", get(health_check))
        .route("/api/models", get(list_models))
        .route("/api/auth/register", post(auth::register))
        .route("/api/auth/login", post(auth::login))
        .route(
            "/api/webhooks/billing",
            post(billing::handle_billing_webhook).layer(DefaultBodyLimit::max(256 * 1024)),
        )
        .layer(TimeoutLayer::with_status_code(
            StatusCode::REQUEST_TIMEOUT,
            Duration::from_secs(30),
        ));

    let mcp_routes = Router::new()
        .route("/mcp", post(mcp::mcp_post).get(mcp::mcp_sse))
        .layer(TimeoutLayer::with_status_code(
            StatusCode::REQUEST_TIMEOUT,
            Duration::from_secs(120),
        ));

    let tenant_llm_routes = Router::new()
        .route("/api/analyze", post(analyze))
        .route("/api/chat", post(chat))
        .route("/api/chat/rag/stream", post(rag::rag_chat_stream))
        .route("/api/agent/chat/stream", post(agent::agent_chat_stream))
        .route("/api/agent/runs", post(agent::start_agent_run))
        .route(
            "/api/agent/runs/stream",
            post(agent::start_agent_run_stream),
        )
        .route(
            "/api/agent/runs/{id}/approve",
            post(agent::approve_agent_run),
        )
        .route(
            "/api/documents/ingest",
            post(documents::ingest_document).layer(DefaultBodyLimit::max(4 * 1024 * 1024)),
        )
        .route("/api/conversations/{id}/chat", post(conversations::chat))
        .route(
            "/api/conversations/{id}/chat/stream",
            post(conversations::chat_stream),
        )
        .layer(TimeoutLayer::with_status_code(
            StatusCode::REQUEST_TIMEOUT,
            Duration::from_secs(120),
        ));

    let tenant_standard_routes = Router::new()
        .route("/api/analytics/overview", get(analytics::overview))
        .route("/api/analytics/daily", get(analytics::daily))
        .route("/api/analytics/models", get(analytics::models))
        .route("/api/analytics/tools", get(analytics::tools))
        .route("/api/billing/summary", get(billing::get_billing_summary))
        .route("/api/billing/ledger", get(billing::get_billing_ledger))
        .route(
            "/api/billing/intents",
            get(billing::list_billing_intents).post(billing::create_billing_intent),
        )
        .route(
            "/api/billing/intents/{id}",
            get(billing::get_billing_intent),
        )
        .route("/api/auth/me", get(auth::me))
        .route(
            "/api/auth/members",
            get(auth::list_members).post(auth::create_member),
        )
        .route(
            "/api/auth/api-keys",
            get(auth::list_api_keys).post(auth::create_api_key),
        )
        .route("/api/auth/api-keys/{id}", delete(auth::revoke_api_key))
        .route("/api/echo", post(echo))
        .route(
            "/api/conversations",
            get(conversations::list_conversations).post(conversations::create_conversation),
        )
        .route(
            "/api/conversations/{id}",
            delete(conversations::delete_conversation),
        )
        .route(
            "/api/conversations/{id}/messages",
            get(conversations::list_messages),
        )
        .route(
            "/api/documents/parse",
            post(documents::parse_document).layer(DefaultBodyLimit::max(4 * 1024 * 1024)),
        )
        .route(
            "/api/documents/chunk",
            post(documents::chunk_document).layer(DefaultBodyLimit::max(4 * 1024 * 1024)),
        )
        .route(
            "/api/documents/parse-batch",
            post(documents::parse_documents_batch).layer(DefaultBodyLimit::max(10 * 1024 * 1024)),
        )
        .route(
            "/api/documents/{*document_id}",
            delete(documents::delete_document),
        )
        .route("/api/search/vector", post(search::vector_search))
        .route("/api/search/hybrid", post(search::hybrid_search))
        .route("/api/agent/runs/{id}", get(agent::get_agent_run))
        .route("/api/agent/runs/{id}/reject", post(agent::reject_agent_run))
        .route("/api/stream-demo", get(stream::demo))
        .layer(TimeoutLayer::with_status_code(
            StatusCode::REQUEST_TIMEOUT,
            Duration::from_secs(30),
        ));

    let protected_routes = Router::new()
        .merge(tenant_llm_routes)
        .merge(tenant_standard_routes)
        .route_layer(middleware::from_fn_with_state(
            state.clone(),
            rate_limit::rate_limit_middleware,
        ))
        .route_layer(middleware::from_fn_with_state(
            state.clone(),
            auth::tenant_auth_middleware,
        ));

    let http_metrics =
        middleware::from_fn_with_state(state.clone(), telemetry::http_metrics_middleware);
    let security_headers =
        middleware::from_fn_with_state(state.clone(), security::security_headers_middleware);
    Router::new()
        .merge(public_routes)
        .merge(mcp_routes)
        .merge(protected_routes)
        .fallback(telemetry::fallback_not_found)
        .layer(cors)
        .layer(http_metrics)
        .layer(security_headers)
        .with_state(state)
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sigterm) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sigterm.recv().await;
        } else {
            std::future::pending::<()>().await;
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {
            tracing::info!("ctrl-c shutdown signal received, draining connections");
        }
        _ = terminate => {
            tracing::info!("SIGTERM shutdown signal received, draining connections");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{body::Body, http::Request};
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    pub(super) fn test_config(reasoning_model: Option<&str>) -> AppConfig {
        AppConfig {
            app_env: "test".to_string(),
            host: std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST),
            port: 0,
            run_migrations: false,
            shutdown_drain_timeout_secs: crate::state::DEFAULT_SHUTDOWN_DRAIN_TIMEOUT_SECS,
            cors_allow_origins: vec![
                "http://localhost:3000".to_string(),
                "http://127.0.0.1:3000".to_string(),
            ],
            llm_api_base: "https://api.deepseek.com/v1".to_string(),
            llm_api_key: String::new(),
            llm_model: "deepseek-chat".to_string(),
            llm_reasoning_model: reasoning_model.map(str::to_string),
            llm_reasoning_api_base: None,
            llm_reasoning_api_key: None,
            mcp_auth_token: None,
            jwt_secret: None,
            jwt_ttl_secs: 3600,
            auth_required: false,
            embedding: crate::state::EmbeddingConfig::default(),
            semantic_cache: crate::state::SemanticCacheConfig::default(),
            reranker: crate::state::RerankerConfig::default(),
            rate_limit: crate::rate_limit::RateLimitConfig::default(),
            billing: crate::state::BillingConfig::default(),
            telemetry: crate::telemetry::TelemetryConfig::default(),
            database_url: "postgres://test:test@localhost:5432/test".to_string(),
            config_errors: Vec::new(),
        }
    }

    fn test_app() -> Router {
        let db = ai_db::connect_lazy("postgres://test:test@localhost:5432/test").unwrap();
        test_app_with_pool(db)
    }

    fn test_app_with_pool(db: ai_db::PgPool) -> Router {
        build_app(AppState::new(test_config(None), db))
    }

    #[tokio::test]
    async fn test_health_check() {
        let app = test_app();
        let req = Request::builder()
            .uri("/api/health")
            .body(Body::empty())
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        let payload: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(payload["rate_limiter"]["backend"], "memory");
        assert_eq!(payload["rate_limiter"]["healthy"], true);
    }

    #[tokio::test]
    async fn test_health_check_reports_degraded_redis_without_failing() {
        let db = ai_db::connect_lazy("postgres://test:test@localhost:5432/test").unwrap();
        let mut config = test_config(None);
        config.rate_limit.backend = crate::rate_limit::RateLimitBackend::Redis;
        let app = build_app(AppState::new(config, db));

        let req = Request::builder()
            .uri("/api/health")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        let payload: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(payload["rate_limiter"]["backend"], "redis");
        assert_eq!(payload["rate_limiter"]["healthy"], false);
        assert_eq!(payload["rate_limiter"]["degraded"], true);
    }

    #[tokio::test]
    async fn test_list_models_and_cors_allowlist() {
        let db = ai_db::connect_lazy("postgres://test:test@localhost:5432/test").unwrap();
        let app = build_app(AppState::new(test_config(Some("deepseek-reasoner")), db));

        let req = Request::builder()
            .uri("/api/models")
            .header(header::ORIGIN, "http://127.0.0.1:3000")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(
            resp.headers()
                .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
                .and_then(|v| v.to_str().ok()),
            Some("http://127.0.0.1:3000")
        );

        let body = resp.into_body().collect().await.unwrap().to_bytes();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["default_tier"], "fast");
        assert_eq!(json["tiers"]["fast"], "deepseek-chat");
        assert_eq!(json["tiers"]["reasoning"], "deepseek-reasoner");
        assert_eq!(
            json["models"],
            serde_json::json!(["deepseek-chat", "deepseek-reasoner"])
        );
    }

    #[tokio::test]
    async fn test_echo_and_bad_request() {
        let app = test_app();
        let req = Request::builder()
            .method(Method::POST)
            .uri("/api/echo")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(r#"{"message": "Hello week 1"}"#))
            .unwrap();
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let body_bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let json: serde_json::Value = serde_json::from_slice(&body_bytes).unwrap();
        assert_eq!(json["reply"], "Echo: Hello week 1");
        assert_eq!(json["length"], 12);

        let bad_req = Request::builder()
            .method(Method::POST)
            .uri("/api/echo")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(r#"{"message": "   "}"#))
            .unwrap();
        let bad_resp = app.oneshot(bad_req).await.unwrap();
        assert_eq!(bad_resp.status(), StatusCode::BAD_REQUEST);
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn test_chat_mock_response(db: ai_db::PgPool) {
        let app = build_app(AppState::new(test_config(None), db));
        let req = Request::builder()
            .method(Method::POST)
            .uri("/api/chat")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(r#"{"prompt": "Hi Rust"}"#))
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn test_analyze_endpoint_validation(db: ai_db::PgPool) {
        let app = build_app(AppState::new(test_config(None), db));
        let req = Request::builder()
            .method(Method::POST)
            .uri("/api/analyze")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(r#"{"prompt": "   "}"#))
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn test_chat_dynamic_model_routing_and_validation(db: ai_db::PgPool) {
        let app = build_app(AppState::new(test_config(Some("deepseek-reasoner")), db));

        for (body, expected_model) in [
            (r#"{"prompt":"Hi"}"#, "deepseek-chat"),
            (r#"{"prompt":"Hi","tier":"fast"}"#, "deepseek-chat"),
            (r#"{"prompt":"Hi","tier":"reasoning"}"#, "deepseek-reasoner"),
            (
                r#"{"prompt":"Hi","model":"deepseek-reasoner"}"#,
                "deepseek-reasoner",
            ),
        ] {
            let req = Request::builder()
                .method(Method::POST)
                .uri("/api/chat")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(body))
                .unwrap();
            let resp = app.clone().oneshot(req).await.unwrap();
            assert_eq!(resp.status(), StatusCode::OK, "{body}");
            let bytes = resp.into_body().collect().await.unwrap().to_bytes();
            let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(
                json["reply"],
                format!("[Mock LLM ({expected_model})] You said: Hi")
            );
        }

        for invalid_body in [
            r#"{"prompt":"Hi","model":"   "}"#,
            r#"{"prompt":"Hi","model":"unknown-model"}"#,
            r#"{"prompt":"Hi","tier":"fast","model":"deepseek-chat"}"#,
        ] {
            let req = Request::builder()
                .method(Method::POST)
                .uri("/api/chat")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(invalid_body))
                .unwrap();
            let resp = app.clone().oneshot(req).await.unwrap();
            assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "{invalid_body}");
        }

        // Unconfigured reasoning tier returns 400 Bad Request rather than silently falling back.
        let fast_only_app = test_app();
        let req = Request::builder()
            .method(Method::POST)
            .uri("/api/chat")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(r#"{"prompt":"Hi","tier":"reasoning"}"#))
            .unwrap();
        let resp = fast_only_app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn test_conversation_and_messages_api(pool: ai_db::PgPool) {
        let conv = ai_db::conversations::create_conversation(
            &pool,
            ai_db::DEFAULT_TENANT_ID,
            Some("api test"),
        )
        .await
        .unwrap();
        let user = ai_db::message::save_message(&pool, conv.id, "user", "hi", None)
            .await
            .unwrap();
        let assistant =
            ai_db::message::save_message(&pool, conv.id, "assistant", "hello!", Some(3))
                .await
                .unwrap();
        for (id, seconds) in [(user.id, 0), (assistant.id, 1)] {
            sqlx::query(
                "UPDATE messages SET created_at = TIMESTAMPTZ '2026-01-01 00:00:00+00' \
                 + $2::int * INTERVAL '1 second' WHERE id = $1",
            )
            .bind(id)
            .bind(seconds)
            .execute(&pool)
            .await
            .unwrap();
        }
        let app = test_app_with_pool(pool.clone());

        // 列表
        let req = Request::builder()
            .uri("/api/conversations")
            .body(Body::empty())
            .unwrap();
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json[0]["id"], conv.id.to_string());
        assert_eq!(json[0]["title"], "api test");

        // 消息历史(正序)
        let req = Request::builder()
            .uri(format!("/api/conversations/{}/messages", conv.id))
            .body(Body::empty())
            .unwrap();
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json[0]["role"], "user");
        assert_eq!(json[1]["content"], "hello!");
        assert_eq!(json[0]["content"], "hi");
        assert_eq!(json[0]["token_count"], serde_json::Value::Null);
        assert_eq!(json[1]["role"], "assistant");
        assert_eq!(json[1]["token_count"], 3);

        // 不存在的会话 -> 404
        let req = Request::builder()
            .uri("/api/conversations/00000000-0000-0000-0000-000000000000/messages")
            .body(Body::empty())
            .unwrap();
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["error"]["code"], "NOT_FOUND");

        let req = Request::builder()
            .method(Method::DELETE)
            .uri(format!("/api/conversations/{}", conv.id))
            .body(Body::empty())
            .unwrap();
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::NO_CONTENT);
        let remaining: i64 =
            sqlx::query_scalar("SELECT count(*) FROM messages WHERE conversation_id = $1")
                .bind(conv.id)
                .fetch_one(&pool)
                .await
                .unwrap();
        assert_eq!(remaining, 0);

        let req = Request::builder()
            .uri(format!("/api/conversations/{}/messages", conv.id))
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn test_message_history_limits_and_isolation(pool: ai_db::PgPool) {
        let conv = ai_db::conversations::create_conversation(
            &pool,
            ai_db::DEFAULT_TENANT_ID,
            Some("history"),
        )
        .await
        .unwrap();
        let other = ai_db::conversations::create_conversation(
            &pool,
            ai_db::DEFAULT_TENANT_ID,
            Some("other"),
        )
        .await
        .unwrap();
        let app = test_app_with_pool(pool.clone());

        let req = Request::builder()
            .uri(format!("/api/conversations/{}/messages", conv.id))
            .body(Body::empty())
            .unwrap();
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        let empty: Vec<ai_db::models::Message> = serde_json::from_slice(&body).unwrap();
        assert!(empty.is_empty());

        sqlx::query(
            "INSERT INTO messages (conversation_id, role, content, created_at) \
             SELECT $1, 'user', i::text, TIMESTAMPTZ '2026-01-01 00:00:00+00' \
             + i * INTERVAL '1 second' FROM generate_series(1, 205) AS i",
        )
        .bind(conv.id)
        .execute(&pool)
        .await
        .unwrap();
        ai_db::message::save_message(&pool, other.id, "user", "private to other", None)
            .await
            .unwrap();

        for (query, first) in [
            ("", 156),
            ("?limit=3", 203),
            ("?limit=0", 205),
            ("?limit=999", 6),
        ] {
            let req = Request::builder()
                .uri(format!("/api/conversations/{}/messages{query}", conv.id))
                .body(Body::empty())
                .unwrap();
            let resp = app.clone().oneshot(req).await.unwrap();
            assert_eq!(resp.status(), StatusCode::OK, "{query}");
            let body = resp.into_body().collect().await.unwrap().to_bytes();
            let messages: Vec<ai_db::models::Message> = serde_json::from_slice(&body).unwrap();
            let contents: Vec<_> = messages.iter().map(|m| m.content.as_str()).collect();
            let expected: Vec<_> = (first..=205).map(|i| i.to_string()).collect();
            assert_eq!(contents, expected, "{query}");
            assert!(messages.iter().all(|m| m.conversation_id == conv.id));
        }
    }
}
