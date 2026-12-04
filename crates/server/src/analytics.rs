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

const USAGE_QUEUE_CAPACITY: usize = 256;
const USAGE_BATCH_SIZE: usize = 64;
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
        let (sender, mut receiver) = mpsc::channel(USAGE_QUEUE_CAPACITY);
        let dropped = Arc::new(AtomicU64::new(0));
        let writer_dropped = dropped.clone();
        tokio::spawn(async move {
            let mut batch = Vec::with_capacity(USAGE_BATCH_SIZE);
            while let Some(command) = receiver.recv().await {
                let first = match command {
                    UsageCommand::Event(event) => event,
                    UsageCommand::Flush(done) => {
                        let _ = done.send(());
                        continue;
                    }
                };

                batch.push(first);
                let mut flush = None;
                while batch.len() < USAGE_BATCH_SIZE {
                    match receiver.try_recv() {
                        Ok(UsageCommand::Event(event)) => batch.push(event),
                        Ok(UsageCommand::Flush(done)) => {
                            flush = Some(done);
                            break;
                        }
                        Err(_) => break,
                    }
                }

                write_usage_batch(&repo, &batch, &writer_dropped).await;
                batch.clear();
                if let Some(done) = flush {
                    let _ = done.send(());
                }
            }
        });
        Self { sender, dropped }
    }

    // Analytics is best-effort. A full or closed queue drops the newest event
    // so an unavailable analytics database cannot block chat or billing.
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

async fn write_usage_batch(
    repo: &AnalyticsRepository,
    batch: &[NewUsageEvent],
    dropped: &AtomicU64,
) {
    let result = tokio::time::timeout(USAGE_WRITE_TIMEOUT, repo.record_usage_events(batch)).await;
    match result {
        Ok(Ok(())) => {}
        Ok(Err(AnalyticsRepoError::Database(sqlx::Error::Database(error))))
            if batch.len() > 1 && error.code().is_some_and(|code| code.starts_with("23")) =>
        {
            // A constraint failure rolls back the statement. Isolate invalid rows so
            // a tenant deleted during the queue wait does not discard other tenants' events.
            for event in batch {
                match tokio::time::timeout(
                    USAGE_WRITE_TIMEOUT,
                    repo.record_usage_events(std::slice::from_ref(event)),
                )
                .await
                {
                    Ok(Ok(())) => continue,
                    Ok(Err(error)) => {
                        tracing::warn!(%error, endpoint = %event.endpoint, "Usage event write failed")
                    }
                    Err(_) => {
                        tracing::warn!(endpoint = %event.endpoint, "Usage event write timed out")
                    }
                }
                dropped.fetch_add(1, Ordering::Relaxed);
            }
        }
        Ok(Err(error)) => {
            tracing::warn!(%error, count = batch.len(), "Usage batch write failed");
            dropped.fetch_add(batch.len() as u64, Ordering::Relaxed);
        }
        Err(_) => {
            tracing::warn!(count = batch.len(), "Usage batch write timed out");
            dropped.fetch_add(batch.len() as u64, Ordering::Relaxed);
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
