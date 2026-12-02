use crate::{
    agent::PgDocumentChunkStore,
    auth::AuthMethod,
    error::{AppError, AppResult},
    state::AppState,
};
use ai_agent::{DocumentChunkStore, ToolRegistry};
use ai_core::{HybridSearchService, provider::BoxFuture};
use ai_db::PgPool;
use ai_mcp::{
    DocumentCatalog, ImplementationInfo, JsonRpcError, KbDocumentResourceProvider, McpServer,
    register_mcp_knowledge_tools,
};
use axum::{
    Json,
    extract::State,
    http::{HeaderMap, StatusCode, header},
    response::{
        IntoResponse, Response, Sse,
        sse::{Event, KeepAlive},
    },
};
use std::{convert::Infallible, sync::Arc};
use tokio_stream::{Stream, StreamExt as _};
use uuid::Uuid;

const MAX_CATALOG_DOCUMENTS: i64 = 200;

/// PostgreSQL-backed [`DocumentCatalog`] listing distinct indexed `document_id`s.
#[derive(Clone)]
pub struct PgDocumentCatalog {
    db: PgPool,
    tenant_id: Uuid,
}

impl PgDocumentCatalog {
    pub fn new_for_tenant(db: PgPool, tenant_id: Uuid) -> Self {
        Self { db, tenant_id }
    }
}

impl DocumentCatalog for PgDocumentCatalog {
    fn list_document_ids(&self) -> BoxFuture<'_, Result<Vec<String>, JsonRpcError>> {
        Box::pin(async move {
            sqlx::query_scalar::<_, String>(
                "SELECT DISTINCT document_id FROM document_chunks
                 WHERE tenant_id = $1 ORDER BY document_id ASC LIMIT $2",
            )
            .bind(self.tenant_id)
            .bind(MAX_CATALOG_DOCUMENTS)
            .fetch_all(&self.db)
            .await
            .map_err(|err| JsonRpcError::internal_error(format!("database catalog error: {err}")))
        })
    }
}

/// Construct the HTTP/SSE [`McpServer`] wired into [`AppState`] for the default tenant.
pub fn build_mcp_server(hybrid_search: Arc<HybridSearchService>, db: PgPool) -> Arc<McpServer> {
    build_mcp_server_for_tenant(hybrid_search, db, ai_db::DEFAULT_TENANT_ID)
}

/// Construct a tenant-scoped HTTP/SSE [`McpServer`].
pub fn build_mcp_server_for_tenant(
    hybrid_search: Arc<HybridSearchService>,
    db: PgPool,
    tenant_id: Uuid,
) -> Arc<McpServer> {
    let mut registry = ToolRegistry::new();
    register_mcp_knowledge_tools(&mut registry, Some(hybrid_search))
        .expect("MCP knowledge tools must always register cleanly");

    let chunk_store: Arc<dyn DocumentChunkStore> =
        Arc::new(PgDocumentChunkStore::new_for_tenant(db.clone(), tenant_id));
    let catalog: Arc<dyn DocumentCatalog> =
        Arc::new(PgDocumentCatalog::new_for_tenant(db, tenant_id));
    let resource_provider =
        Arc::new(KbDocumentResourceProvider::new(chunk_store).with_catalog(catalog));

    Arc::new(
        McpServer::new(
            ImplementationInfo::new("ai-server-mcp", env!("CARGO_PKG_VERSION")),
            registry,
        )
        .with_instructions(
            "Rust AI knowledge & AST MCP server exposing rag_hybrid_search, parse_code_ast, chunk_document, and kb://documents/{document_id} resources.",
        )
        .with_resources(resource_provider)
        .with_require_initialized(false),
    )
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let len_diff = a.len() ^ b.len();
    let max_len = a.len().max(b.len());
    let mut diff = len_diff;
    for i in 0..max_len {
        let x = a.get(i).copied().unwrap_or(0);
        let y = b.get(i).copied().unwrap_or(0);
        diff |= (x ^ y) as usize;
    }
    diff == 0
}

fn extract_bearer_token(headers: &HeaderMap) -> Option<&str> {
    let raw = headers.get(header::AUTHORIZATION)?.to_str().ok()?.trim();
    let (scheme, token) = raw.split_once(' ')?;
    if !scheme.eq_ignore_ascii_case("bearer") {
        return None;
    }
    let trimmed = token.trim();
    (!trimmed.is_empty()).then_some(trimmed)
}

async fn verify_mcp_auth(state: &AppState, headers: &HeaderMap) -> AppResult<Uuid> {
    if let Some(expected) = state.config.mcp_auth_token.as_deref()
        && let Some(provided) = extract_bearer_token(headers)
        && constant_time_eq(provided.as_bytes(), expected.as_bytes())
    {
        return Ok(ai_db::DEFAULT_TENANT_ID);
    }

    let has_tenant_creds =
        headers.contains_key(header::AUTHORIZATION) || headers.contains_key("x-api-key");
    if has_tenant_creds {
        let ctx = crate::auth::resolve_tenant_context(state, headers).await?;
        if ctx.auth_method != AuthMethod::DevDefault {
            return Ok(ctx.tenant_id);
        }
        return Err(AppError::Unauthorized(
            "invalid MCP credentials".to_string(),
        ));
    }

    if state.config.mcp_auth_token.is_some() {
        return Err(AppError::Unauthorized(
            "missing or malformed Bearer token for MCP endpoint".to_string(),
        ));
    }

    if state.config.is_production() {
        return Err(AppError::ServiceUnavailable(
            "MCP_AUTH_TOKEN must be configured in production".to_string(),
        ));
    }

    if state.config.auth_required {
        return Err(AppError::Unauthorized(
            "authentication required for MCP endpoint".to_string(),
        ));
    }

    Ok(ai_db::DEFAULT_TENANT_ID)
}

fn prefers_sse(headers: &HeaderMap) -> bool {
    let Some(accept) = headers.get(header::ACCEPT).and_then(|v| v.to_str().ok()) else {
        return false;
    };
    let lower = accept.to_ascii_lowercase();
    lower.contains("text/event-stream") && !lower.contains("application/json")
}

/// POST /mcp — MCP Streamable HTTP JSON-RPC 2.0 endpoint (returns JSON or SSE `message` frame,
/// or `202 Accepted` for notifications).
pub async fn mcp_post(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: String,
) -> AppResult<Response> {
    let tenant_id = verify_mcp_auth(&state, &headers).await?;

    let server = state.mcp_server_for_tenant(tenant_id);
    let Some(response) = server.handle_line(body.trim()).await else {
        return Ok(StatusCode::ACCEPTED.into_response());
    };

    if prefers_sse(&headers) {
        let payload =
            serde_json::to_string(&response).map_err(|err| AppError::Internal(err.into()))?;
        let event = Event::default().event("message").data(payload);
        let sse_stream = tokio_stream::iter([Ok::<Event, Infallible>(event)]);
        return Ok(Sse::new(sse_stream).into_response());
    }

    Ok((StatusCode::OK, Json(response)).into_response())
}

/// GET /mcp — Legacy/SSE handshake stream emitting the `endpoint` URI (`/mcp`) and keep-alives.
pub async fn mcp_sse(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> AppResult<Sse<impl Stream<Item = Result<Event, Infallible>>>> {
    let _tenant_id = verify_mcp_auth(&state, &headers).await?;

    let endpoint_event = Event::default().event("endpoint").data("/mcp");
    let initial = tokio_stream::iter([Ok::<Event, Infallible>(endpoint_event)]);
    let keep_open = tokio_stream::pending::<Result<Event, Infallible>>();
    let combined = initial.chain(keep_open);

    Ok(Sse::new(combined).keep_alive(KeepAlive::default()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{build_app, state::AppConfig};
    use axum::{body::Body, http::Request};
    use http_body_util::BodyExt;
    use serde_json::{Value, json};
    use std::net::{IpAddr, Ipv4Addr};
    use tower::ServiceExt;

    fn test_config(app_env: &str, mcp_auth_token: Option<&str>) -> AppConfig {
        AppConfig {
            app_env: app_env.to_string(),
            host: IpAddr::V4(Ipv4Addr::LOCALHOST),
            port: 0,
            run_migrations: false,
            shutdown_drain_timeout_secs: crate::state::DEFAULT_SHUTDOWN_DRAIN_TIMEOUT_SECS,
            cors_allow_origins: vec!["https://app.example.com".to_string()],
            llm_api_base: "https://api.deepseek.com/v1".to_string(),
            llm_api_key: String::new(),
            llm_model: "deepseek-chat".to_string(),
            llm_reasoning_model: None,
            llm_reasoning_api_base: None,
            llm_reasoning_api_key: None,
            mcp_auth_token: mcp_auth_token.map(str::to_string),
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

    fn test_app(app_env: &str, mcp_auth_token: Option<&str>) -> axum::Router {
        let cfg = test_config(app_env, mcp_auth_token);
        let db = ai_db::connect_lazy(&cfg.database_url).unwrap();
        build_app(AppState::new(cfg, db))
    }

    #[tokio::test]
    async fn mcp_post_handles_json_sse_accept_and_notifications() {
        let app = test_app("development", None);

        // 1. initialize
        let init_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/mcp")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "jsonrpc": "2.0",
                            "id": 1,
                            "method": "initialize",
                            "params": { "protocolVersion": "2024-11-05" }
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(init_resp.status(), StatusCode::OK);
        let init_json: Value =
            serde_json::from_slice(&init_resp.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        assert_eq!(init_json["result"]["serverInfo"]["name"], "ai-server-mcp");

        // 2. notification returns 202 Accepted
        let note_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/mcp")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "jsonrpc": "2.0",
                            "method": "notifications/initialized"
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(note_resp.status(), StatusCode::ACCEPTED);

        // 3. tools/list returns 3 knowledge tools
        let list_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/mcp")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list" }).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        let list_json: Value =
            serde_json::from_slice(&list_resp.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        let names: Vec<&str> = list_json["result"]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["name"].as_str().unwrap())
            .collect();
        assert_eq!(
            names,
            vec!["parse_code_ast", "chunk_document", "rag_hybrid_search"]
        );

        // 4. tools/call with Accept: text/event-stream returns SSE message frame
        let sse_resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/mcp")
                    .header(header::CONTENT_TYPE, "application/json")
                    .header(header::ACCEPT, "text/event-stream")
                    .body(Body::from(
                        json!({
                            "jsonrpc": "2.0",
                            "id": 3,
                            "method": "tools/call",
                            "params": {
                                "name": "parse_code_ast",
                                "arguments": {
                                    "source": "pub fn http_mcp_ok() {}",
                                    "language": "rust"
                                }
                            }
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(sse_resp.status(), StatusCode::OK);
        let ctype = sse_resp
            .headers()
            .get(header::CONTENT_TYPE)
            .unwrap()
            .to_str()
            .unwrap()
            .to_string();
        assert!(ctype.contains("text/event-stream"));
        let sse_body = String::from_utf8(
            sse_resp
                .into_body()
                .collect()
                .await
                .unwrap()
                .to_bytes()
                .to_vec(),
        )
        .unwrap();
        assert!(sse_body.contains("event: message"));
        assert!(sse_body.contains("http_mcp_ok"));
    }

    #[tokio::test]
    async fn mcp_enforces_bearer_token_when_configured() {
        let app = test_app("development", Some("secret-123"));
        let ping_body = json!({ "jsonrpc": "2.0", "id": 1, "method": "ping" }).to_string();

        // Missing Authorization header -> 401
        let no_auth = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/mcp")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(ping_body.clone()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(no_auth.status(), StatusCode::UNAUTHORIZED);

        // Wrong Bearer token -> 401
        let bad_auth = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/mcp")
                    .header(header::CONTENT_TYPE, "application/json")
                    .header(header::AUTHORIZATION, "Bearer wrong-token")
                    .body(Body::from(ping_body.clone()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(bad_auth.status(), StatusCode::UNAUTHORIZED);

        // Correct Bearer token -> 200
        let ok_auth = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/mcp")
                    .header(header::CONTENT_TYPE, "application/json")
                    .header(header::AUTHORIZATION, "Bearer secret-123")
                    .body(Body::from(ping_body))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(ok_auth.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn mcp_fails_closed_in_production_without_auth_token() {
        let app = test_app("production", None);
        let resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/mcp")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({ "jsonrpc": "2.0", "id": 1, "method": "ping" }).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    }

    #[tokio::test]
    async fn mcp_http_benchmark_concurrent_throughput_and_latency() {
        let app = test_app("development", None);
        let workers = 4;
        let per_worker = 50;
        let total = workers * per_worker;
        let started = std::time::Instant::now();
        let mut set = tokio::task::JoinSet::new();

        for w in 0..workers {
            let app = app.clone();
            set.spawn(async move {
                let mut latencies = Vec::with_capacity(per_worker);
                for i in 0..per_worker {
                    let id = w * per_worker + i;
                    let payload = if i % 2 == 0 {
                        json!({ "jsonrpc": "2.0", "id": id, "method": "ping" })
                    } else {
                        json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "method": "tools/call",
                            "params": {
                                "name": "parse_code_ast",
                                "arguments": {
                                    "source": format!("pub fn http_{w}_{i}() {{}}"),
                                    "language": "rust"
                                }
                            }
                        })
                    };
                    let t0 = std::time::Instant::now();
                    let resp = app
                        .clone()
                        .oneshot(
                            Request::builder()
                                .method("POST")
                                .uri("/mcp")
                                .header(header::CONTENT_TYPE, "application/json")
                                .body(Body::from(payload.to_string()))
                                .unwrap(),
                        )
                        .await
                        .unwrap();
                    assert_eq!(resp.status(), StatusCode::OK);
                    latencies.push(t0.elapsed().as_secs_f64() * 1000.0);
                }
                latencies
            });
        }

        let mut all = Vec::with_capacity(total);
        while let Some(res) = set.join_next().await {
            all.extend(res.unwrap());
        }
        let elapsed = started.elapsed().as_secs_f64();
        all.sort_by(f64::total_cmp);
        let p50 = all[((all.len() as f64 - 1.0) * 0.50).round() as usize];
        let p99 = all[((all.len() as f64 - 1.0) * 0.99).round() as usize];
        let rps = total as f64 / elapsed;
        println!(
            "[mcp-http-bench] total={total} workers={workers} rps={rps:.1} p50={p50:.3}ms p99={p99:.3}ms"
        );
        assert_eq!(all.len(), total);
        assert!(
            p99 < 50.0,
            "HTTP /mcp p99 {p99:.3} ms exceeded 50 ms budget"
        );
    }
}
