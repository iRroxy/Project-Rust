mod agent;
mod agent_memory;
mod analytics;
mod auth;
pub mod billing;
mod conversations;
mod documents;
mod error;
mod rag;
mod rate_limit;
mod search;
mod security;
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

struct MeteredLlm {
    endpoint: LlmEndpoint,
    usage: Usage,
    input_tokens: i64,
    guard: TokenReservationGuard,
    metrics: crate::telemetry::LlmRequest,
}

impl MeteredLlm {
    async fn start<'a>(
        state: &AppState,
        ctx: &TenantContext,
        endpoint: LlmEndpoint,
        raw_prompt: &'a str,
        tier: Option<ModelTier>,
        model: Option<&'a str>,
    ) -> AppResult<(&'a str, ai_core::ModelSelection<'a>, Self)> {
        let started = Instant::now();
        let prompt = raw_prompt.trim();
        if prompt.is_empty() {
            return Err(AppError::BadRequest("prompt cannot be empty".to_string()));
        }
        let selection = state.resolve_model_selection(tier, model)?;
        let usage = Usage::start_at(state, ctx, endpoint, selection, started);
        let input_tokens = count_tokens(prompt);
        let guard = TokenReservationGuard::reserve_chat(state, ctx, endpoint, input_tokens).await?;
        let metrics = state.start_llm_request(endpoint, selection);
        Ok((
            prompt,
            selection,
            Self {
                endpoint,
                usage,
                input_tokens,
                guard,
                metrics,
            },
        ))
    }

    async fn finish<T>(
        self,
        state: &AppState,
        result: anyhow::Result<T>,
        output_tokens_of: impl FnOnce(&T) -> AppResult<i64>,
    ) -> AppResult<T> {
        let value = match result {
            Ok(value) => value,
            Err(error) => {
                self.guard
                    .refund_best_effort(json!({ "reason": "upstream_failed" }))
                    .await;
                self.metrics.finish(LlmOutcome::Error, self.input_tokens, 0);
                self.usage
                    .record(state, LlmOutcome::Error, self.input_tokens, 0);
                return Err(error.into());
            }
        };
        let output_tokens = output_tokens_of(&value)?;
        let settlement = self
            .guard
            .commit(
                self.input_tokens.saturating_add(output_tokens),
                json!({
                    "endpoint": self.endpoint.as_str(),
                    "input_tokens": self.input_tokens,
                    "output_tokens": output_tokens,
                }),
            )
            .await;
        let outcome = if settlement.is_ok() {
            LlmOutcome::Ok
        } else {
            LlmOutcome::Error
        };
        self.metrics
            .finish(outcome, self.input_tokens, output_tokens);
        self.usage
            .record(state, outcome, self.input_tokens, output_tokens);
        settlement?;
        Ok(value)
    }
}

/// POST /api/analyze - Generates a validated structured TechReport
async fn analyze(
    State(state): State<AppState>,
    ctx: TenantContext,
    Json(payload): Json<AnalyzeRequest>,
) -> AppResult<Json<TechReport>> {
    let (prompt, selection, session) = MeteredLlm::start(
        &state,
        &ctx,
        LlmEndpoint::Analyze,
        &payload.prompt,
        payload.tier,
        payload.model.as_deref(),
    )
    .await?;
    let res = ai_core::provider::generate_structured(&*state.llm, prompt, selection).await;
    let report = session
        .finish(&state, res, |report| {
            serde_json::to_string(report)
                .map(|s| count_tokens(&s))
                .map_err(|e| AppError::Internal(e.into()))
        })
        .await?;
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
    let (prompt, selection, session) = MeteredLlm::start(
        &state,
        &ctx,
        LlmEndpoint::Chat,
        &payload.prompt,
        payload.tier,
        payload.model.as_deref(),
    )
    .await?;
    let res = state
        .llm
        .chat_completion(
            &[ChatMessage {
                role: "user",
                content: prompt,
            }],
            selection,
        )
        .await;
    let reply = session.finish(&state, res, |r| Ok(count_tokens(r))).await?;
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
}
