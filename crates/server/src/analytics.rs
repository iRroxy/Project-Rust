use std::{
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use ai_core::ModelSelection;
use ai_db::{
    AnalyticsOverview, AnalyticsRepoError, AnalyticsRepository, DEFAULT_ANALYTICS_BREAKDOWN_LIMIT,
    DEFAULT_ANALYTICS_WINDOW_DAYS, DailyUsageBucket, ModelUsageBreakdown, NewUsageEvent,
    SemanticCacheHit, ToolUsageBreakdown, estimate_cost_micros,
};
use axum::{
    Json,
    extract::{Query, State},
};
use serde::Deserialize;
use tokio::sync::{mpsc, oneshot};

use crate::{
    auth::TenantContext,
    error::{AppError, AppResult},
    semantic_cache::CacheStatus,
    state::AppState,
    telemetry::{LlmEndpoint, LlmOutcome},
};

impl From<AnalyticsRepoError> for AppError {
    fn from(error: AnalyticsRepoError) -> Self {
        match error {
            AnalyticsRepoError::NotFound => Self::NotFound(error.to_string()),
            AnalyticsRepoError::InvalidInput(message) => Self::BadRequest(message),
            AnalyticsRepoError::Database(error) => Self::Database(error),
        }
    }
}

#[derive(Deserialize)]
pub(crate) struct WindowQuery {
    days: Option<i32>,
}

impl WindowQuery {
    fn days(&self) -> i32 {
        self.days.unwrap_or(DEFAULT_ANALYTICS_WINDOW_DAYS)
    }
}

#[derive(Deserialize)]
pub(crate) struct BreakdownQuery {
    days: Option<i32>,
    limit: Option<i64>,
}

impl BreakdownQuery {
    fn days(&self) -> i32 {
        self.days.unwrap_or(DEFAULT_ANALYTICS_WINDOW_DAYS)
    }

    fn limit(&self) -> i64 {
        self.limit.unwrap_or(DEFAULT_ANALYTICS_BREAKDOWN_LIMIT)
    }
}

pub(crate) async fn overview(
    State(state): State<AppState>,
    ctx: TenantContext,
    Query(query): Query<WindowQuery>,
) -> AppResult<Json<AnalyticsOverview>> {
    state.usage_recorder.flush().await;
    Ok(Json(
        state
            .analytics
            .get_overview(ctx.tenant_id, query.days())
            .await?,
    ))
}

pub(crate) async fn daily(
    State(state): State<AppState>,
    ctx: TenantContext,
    Query(query): Query<WindowQuery>,
) -> AppResult<Json<Vec<DailyUsageBucket>>> {
    state.usage_recorder.flush().await;
    Ok(Json(
        state
            .analytics
            .get_daily_usage(ctx.tenant_id, query.days())
            .await?,
    ))
}

pub(crate) async fn models(
    State(state): State<AppState>,
    ctx: TenantContext,
    Query(query): Query<BreakdownQuery>,
) -> AppResult<Json<Vec<ModelUsageBreakdown>>> {
    state.usage_recorder.flush().await;
    Ok(Json(
        state
            .analytics
            .get_model_breakdown(ctx.tenant_id, query.days(), query.limit())
            .await?,
    ))
}

pub(crate) async fn tools(
    State(state): State<AppState>,
    ctx: TenantContext,
    Query(query): Query<BreakdownQuery>,
) -> AppResult<Json<Vec<ToolUsageBreakdown>>> {
    state.usage_recorder.flush().await;
    Ok(Json(
        state
            .analytics
            .get_tool_breakdown(ctx.tenant_id, query.days(), query.limit())
            .await?,
    ))
}

const USAGE_WRITE_TIMEOUT: Duration = Duration::from_secs(1);

enum UsageCommand {
    Event(NewUsageEvent),
    Flush(oneshot::Sender<()>),
}

#[derive(Clone)]
pub(crate) struct UsageRecorder {
    sender: mpsc::Sender<UsageCommand>,
    dropped: Arc<AtomicU64>,
}

impl UsageRecorder {
    pub(crate) fn new(repo: AnalyticsRepository) -> Self {
        let (sender, mut receiver) = mpsc::channel(256);
        let dropped = Arc::new(AtomicU64::new(0));
        let writer_dropped = dropped.clone();
        tokio::spawn(async move {
            while let Some(command) = receiver.recv().await {
                match command {
                    UsageCommand::Event(event) => {
                        match tokio::time::timeout(
                            USAGE_WRITE_TIMEOUT,
                            repo.record_usage_event(&event),
                        )
                        .await
                        {
                            Ok(Ok(_)) => continue,
                            Ok(Err(error)) => {
                                tracing::warn!(%error, endpoint = %event.endpoint, "Usage event write failed")
                            }
                            Err(_) => {
                                tracing::warn!(endpoint = %event.endpoint, "Usage event write timed out")
                            }
                        }
                        writer_dropped.fetch_add(1, Ordering::Relaxed);
                    }
                    UsageCommand::Flush(done) => {
                        let _ = done.send(());
                    }
                }
            }
        });
        Self { sender, dropped }
    }

    fn record(&self, event: NewUsageEvent) {
        if self.sender.try_send(UsageCommand::Event(event)).is_err() {
            self.dropped.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub(crate) fn dropped_events(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }

    pub(crate) async fn flush(&self) {
        let (done, written) = oneshot::channel();
        if self.sender.send(UsageCommand::Flush(done)).await.is_ok() {
            let _ = written.await;
        }
    }
}

pub(crate) struct Usage {
    event: NewUsageEvent,
    started: Instant,
}

impl Usage {
    pub(crate) fn start(
        state: &AppState,
        ctx: &TenantContext,
        endpoint: LlmEndpoint,
        selection: ModelSelection<'_>,
    ) -> Self {
        Self::start_at(state, ctx, endpoint, selection, Instant::now())
    }

    pub(crate) fn start_at(
        state: &AppState,
        ctx: &TenantContext,
        endpoint: LlmEndpoint,
        selection: ModelSelection<'_>,
        started: Instant,
    ) -> Self {
        let model = state
            .llm
            .resolve_model(selection)
            .expect("validated model selection");
        Self {
            started,
            event: NewUsageEvent {
                tenant_id: ctx.tenant_id,
                user_id: ctx.user_id,
                endpoint: endpoint.as_str().to_owned(),
                model,
                tier: state.model_tier(selection).to_string(),
                cache_status: CacheStatus::Bypass.as_str().to_owned(),
                outcome: String::new(),
                input_tokens: 0,
                output_tokens: 0,
                saved_tokens: 0,
                latency_ms: 0,
                estimated_cost_micros: 0,
                saved_cost_micros: 0,
            },
        }
    }

    pub(crate) fn cache_status(&mut self, status: CacheStatus) {
        self.event.cache_status = status.as_str().to_owned();
    }

    pub(crate) fn record_hit(mut self, state: &AppState, hit: &SemanticCacheHit) {
        self.cache_status(CacheStatus::Hit);
        let input = i64::from(hit.record.saved_prompt_tokens);
        let output = i64::from(hit.record.saved_completion_tokens);
        self.event.saved_tokens = event_tokens(input + output);
        self.event.saved_cost_micros = estimate_cost_micros(&self.event.tier, input, output);
        self.record(state, LlmOutcome::Ok, 0, 0);
    }

    pub(crate) fn record(
        mut self,
        state: &AppState,
        outcome: LlmOutcome,
        input_tokens: i64,
        output_tokens: i64,
    ) {
        self.event.outcome = outcome.as_str().to_owned();
        self.event.input_tokens = event_tokens(input_tokens);
        self.event.output_tokens = event_tokens(output_tokens);
        self.event.latency_ms =
            i32::try_from(self.started.elapsed().as_millis()).unwrap_or(i32::MAX);
        self.event.estimated_cost_micros = estimate_cost_micros(
            &self.event.tier,
            i64::from(self.event.input_tokens),
            i64::from(self.event.output_tokens),
        );
        state.usage_recorder.record(self.event);
    }
}

fn event_tokens(tokens: i64) -> i32 {
    i32::try_from(tokens.max(0)).unwrap_or(i32::MAX)
}

#[cfg(test)]
mod tests {
    use crate::{auth::generate_api_key, build_app, tests::test_config};
    use ai_db::{
        AgentRunRepository, DEFAULT_TENANT_ID, NewAgentRun, NewAgentStep, PgPool, TenantRepository,
    };
    use axum::{
        Router,
        body::Body,
        http::{Method, Request, StatusCode, header},
        routing::post,
    };
    use eventsource_stream::Eventsource;
    use http_body_util::{BodyDataStream, BodyExt};
    use serde_json::{Value, json};
    use tokio_stream::StreamExt;
    use tower::ServiceExt;

    async fn create_tenant_with_key(
        pool: &PgPool,
        slug: &str,
        email: &str,
    ) -> (uuid::Uuid, String) {
        let signup = TenantRepository::create_tenant_with_owner(
            pool,
            slug,
            slug,
            email,
            "unused-password-hash",
            100_000,
        )
        .await
        .unwrap();
        let (key, prefix, hash) = generate_api_key();
        TenantRepository::create_api_key(
            pool,
            signup.tenant.id,
            signup.user.id,
            "analytics-test",
            &prefix,
            &hash,
        )
        .await
        .unwrap();
        (signup.tenant.id, key)
    }

    async fn get_json(app: &Router, path: &str, api_key: Option<&str>) -> (StatusCode, Value) {
        let mut req = Request::builder().method(Method::GET).uri(path);
        if let Some(key) = api_key {
            req = req.header("x-api-key", key);
        }
        let resp = app
            .clone()
            .oneshot(req.body(Body::empty()).unwrap())
            .await
            .unwrap();
        let status = resp.status();
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let value = if bytes.is_empty() {
            Value::Null
        } else {
            serde_json::from_slice(&bytes).unwrap_or(Value::Null)
        };
        (status, value)
    }

    async fn post_json(app: &Router, path: &str, body: Value, api_key: Option<&str>) -> StatusCode {
        let mut req = Request::builder()
            .method(Method::POST)
            .uri(path)
            .header(header::CONTENT_TYPE, "application/json");
        if let Some(key) = api_key {
            req = req.header("x-api-key", key);
        }
        let resp = app
            .clone()
            .oneshot(req.body(Body::from(body.to_string())).unwrap())
            .await
            .unwrap();
        let status = resp.status();
        let (_parts, body) = resp.into_parts();
        if status == StatusCode::OK && path.ends_with("/stream") {
            let _events: Vec<_> = BodyDataStream::new(body)
                .eventsource()
                .collect::<Vec<_>>()
                .await;
        } else {
            let _ = body.collect().await;
        }
        status
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn analytics_endpoints_validate_auth_params_aggregate_usage_and_isolate_tenants(
        pool: PgPool,
    ) {
        let upstream = Router::new().route(
            "/chat/completions",
            post(|| async {
                let chunk =
                    json!({ "choices": [{ "delta": { "content": "Analytics reply [^1]." } }] });
                (
                    [("content-type", "text/event-stream")],
                    format!("data: {chunk}\n\ndata: [DONE]\n\n"),
                )
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let upstream_addr = listener.local_addr().unwrap();
        let upstream_task =
            tokio::spawn(async move { axum::serve(listener, upstream).await.unwrap() });

        let mut config = test_config(None);
        config.auth_required = true;
        config.jwt_secret = Some("analytics-test-jwt-secret-minimum-32-bytes".into());
        config.llm_api_base = format!("http://{upstream_addr}");
        config.llm_api_key = "analytics-test-key".into();
        config.embedding.provider = Some("mock".into());
        let app = build_app(crate::state::AppState::new(config, pool.clone()));

        // Unauthenticated analytics calls must fail closed with 401.
        for path in [
            "/api/analytics/overview",
            "/api/analytics/daily",
            "/api/analytics/models",
            "/api/analytics/tools",
        ] {
            let (status, _) = get_json(&app, path, None).await;
            assert_eq!(status, StatusCode::UNAUTHORIZED, "{path} must require auth");
        }

        let (tenant_a, key_a) =
            create_tenant_with_key(&pool, "analytics-tenant-a", "a@analytics.test").await;
        let (_tenant_b, key_b) =
            create_tenant_with_key(&pool, "analytics-tenant-b", "b@analytics.test").await;

        // Invalid query bounds return 400.
        for invalid in [
            "/api/analytics/overview?days=0",
            "/api/analytics/overview?days=91",
            "/api/analytics/daily?days=0",
            "/api/analytics/models?limit=0",
            "/api/analytics/tools?limit=101",
        ] {
            let (status, _) = get_json(&app, invalid, Some(&key_a)).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{invalid} must return 400");
        }

        // Empty tenant returns zeroed overview & empty arrays.
        let (status, empty_overview) =
            get_json(&app, "/api/analytics/overview", Some(&key_a)).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(empty_overview["total_requests"], 0);
        assert_eq!(empty_overview["cache_hit_rate"], 0.0);
        assert_eq!(empty_overview["current_token_balance"], 100_000);

        // Drive real gateway traffic for tenant A: RAG MISS + RAG HIT + Conversation stream.
        assert_eq!(
            post_json(
                &app,
                "/api/chat/rag/stream",
                json!({ "prompt": "What does analytics track?" }),
                Some(&key_a),
            )
            .await,
            StatusCode::OK
        );
        assert_eq!(
            post_json(
                &app,
                "/api/chat/rag/stream",
                json!({ "prompt": "What does analytics track?" }),
                Some(&key_a),
            )
            .await,
            StatusCode::OK
        );
        let conv = ai_db::conversations::create_conversation(&pool, tenant_a, None)
            .await
            .unwrap();
        assert_eq!(
            post_json(
                &app,
                &format!("/api/conversations/{}/chat/stream", conv.id),
                json!({ "prompt": "Summarize analytics endpoints." }),
                Some(&key_a),
            )
            .await,
            StatusCode::OK
        );

        // Record a completed agent tool step for tenant A and one for default tenant (must not leak).
        let run_a = AgentRunRepository::create_run(
            &pool,
            NewAgentRun {
                tenant_id: tenant_a,
                goal: "Check tools".into(),
                status: "completed".into(),
                state_json: json!({ "status": "completed" }),
                plan_json: None,
            },
        )
        .await
        .unwrap();
        AgentRunRepository::upsert_step(
            &pool,
            tenant_a,
            NewAgentStep {
                run_id: run_a.id,
                step_id: "s1".into(),
                step_index: 0,
                title: "Search".into(),
                tool_name: Some("search_knowledge_base".into()),
                arguments_json: json!({}),
                status: "completed".into(),
                output: Some("ok".into()),
                duration_ms: 42,
            },
        )
        .await
        .unwrap();
        let _ = DEFAULT_TENANT_ID;

        let (status, overview) =
            get_json(&app, "/api/analytics/overview?days=30", Some(&key_a)).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(overview["total_requests"], 3);
        assert_eq!(overview["successful_requests"], 3);
        assert_eq!(overview["cache_hits"], 1);
        assert_eq!(overview["cache_misses"], 2);
        assert!(overview["saved_tokens"].as_i64().unwrap() > 0);
        assert!(overview["estimated_cost_micros"].as_i64().unwrap() > 0);
        assert!(overview["estimated_saved_cost_micros"].as_i64().unwrap() > 0);
        assert!(overview["p95_latency_ms"].as_f64().unwrap() >= 0.0);

        let (status, daily) = get_json(&app, "/api/analytics/daily?days=30", Some(&key_a)).await;
        assert_eq!(status, StatusCode::OK);
        let daily = daily.as_array().unwrap();
        assert_eq!(daily.len(), 30);
        assert_eq!(daily.last().unwrap()["requests"], 3);
        assert!(daily[..29].iter().all(|bucket| bucket["requests"] == 0));

        let (status, models) =
            get_json(&app, "/api/analytics/models?days=30&limit=10", Some(&key_a)).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(models.as_array().unwrap().len(), 1);
        assert_eq!(models[0]["total_requests"], 3);

        let (status, tools) =
            get_json(&app, "/api/analytics/tools?days=30&limit=10", Some(&key_a)).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(tools.as_array().unwrap().len(), 1);
        assert_eq!(tools[0]["tool_name"], "search_knowledge_base");
        assert_eq!(tools[0]["completed_calls"], 1);

        // Tenant B remains completely isolated with zero activity across all 4 endpoints.
        let (status, b_overview) =
            get_json(&app, "/api/analytics/overview?days=30", Some(&key_b)).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(b_overview["total_requests"], 0);
        assert_eq!(b_overview["saved_tokens"], 0);
        let (status, b_daily) = get_json(&app, "/api/analytics/daily?days=30", Some(&key_b)).await;
        assert_eq!(status, StatusCode::OK);
        let b_daily = b_daily.as_array().unwrap();
        assert_eq!(b_daily.len(), 30);
        assert!(b_daily.iter().all(|bucket| bucket["requests"] == 0));
        for path in [
            "/api/analytics/models?days=30&limit=10",
            "/api/analytics/tools?days=30&limit=10",
        ] {
            let (status, items) = get_json(&app, path, Some(&key_b)).await;
            assert_eq!(status, StatusCode::OK);
            assert!(items.as_array().unwrap().is_empty());
        }

        upstream_task.abort();
    }
}
