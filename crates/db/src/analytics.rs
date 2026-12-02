use chrono::{DateTime, Utc};
use serde::Serialize;
use sqlx::{FromRow, PgPool};
use uuid::Uuid;

pub const DEFAULT_ANALYTICS_WINDOW_DAYS: i32 = 30;
pub const MAX_ANALYTICS_WINDOW_DAYS: i32 = 90;
pub const DEFAULT_ANALYTICS_BREAKDOWN_LIMIT: i64 = 20;
pub const MAX_ANALYTICS_BREAKDOWN_LIMIT: i64 = 100;

/// Estimate micro-USD with a single ceiling after pricing both token counts.
pub fn estimate_cost_micros(tier: &str, input_tokens: i64, output_tokens: i64) -> i64 {
    let input = i128::from(input_tokens.max(0));
    let output = i128::from(output_tokens.max(0));
    let micros = match tier {
        "reasoning" => 2 * input + 8 * output,
        _ => (input + 3 * output + 1) / 2,
    };
    i64::try_from(micros).unwrap_or(i64::MAX)
}

pub fn micros_to_usd(micros: i64) -> f64 {
    micros as f64 / 1_000_000.0
}

#[derive(Debug, thiserror::Error)]
pub enum AnalyticsRepoError {
    #[error("tenant not found")]
    NotFound,
    #[error("{0}")]
    InvalidInput(String),
    #[error(transparent)]
    Database(#[from] sqlx::Error),
}

#[derive(Debug)]
pub struct NewUsageEvent {
    pub tenant_id: Uuid,
    pub user_id: Option<Uuid>,
    pub endpoint: String,
    pub model: String,
    pub tier: String,
    pub cache_status: String,
    pub outcome: String,
    pub input_tokens: i32,
    pub output_tokens: i32,
    pub saved_tokens: i32,
    pub latency_ms: i32,
    pub estimated_cost_micros: i64,
    pub saved_cost_micros: i64,
}

#[derive(Debug, Serialize, FromRow)]
pub struct UsageEventRecord {
    pub id: Uuid,
    pub tenant_id: Uuid,
    pub user_id: Option<Uuid>,
    pub endpoint: String,
    pub model: String,
    pub tier: String,
    pub cache_status: String,
    pub outcome: String,
    pub input_tokens: i32,
    pub output_tokens: i32,
    pub saved_tokens: i32,
    pub latency_ms: i32,
    pub estimated_cost_micros: i64,
    pub saved_cost_micros: i64,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Serialize, FromRow)]
pub struct AnalyticsOverview {
    pub window_days: i32,
    pub total_requests: i64,
    pub successful_requests: i64,
    pub error_requests: i64,
    pub total_input_tokens: i64,
    pub total_output_tokens: i64,
    pub total_tokens: i64,
    pub cache_eligible_requests: i64,
    pub cache_hits: i64,
    pub cache_misses: i64,
    pub cache_bypasses: i64,
    pub cache_hit_rate: f64,
    pub saved_tokens: i64,
    pub p50_latency_ms: f64,
    pub p95_latency_ms: f64,
    pub avg_latency_ms: f64,
    pub estimated_cost_micros: i64,
    pub estimated_saved_cost_micros: i64,
    #[sqlx(skip)]
    pub estimated_cost_usd: f64,
    #[sqlx(skip)]
    pub estimated_saved_cost_usd: f64,
    pub current_token_balance: i64,
    pub plan_tier: String,
}

#[derive(Debug, Serialize, FromRow)]
pub struct DailyUsageBucket {
    pub day: String,
    pub requests: i64,
    pub input_tokens: i64,
    pub output_tokens: i64,
    pub total_tokens: i64,
    pub cache_hits: i64,
    pub cache_misses: i64,
    pub saved_tokens: i64,
    pub p95_latency_ms: f64,
    pub estimated_cost_micros: i64,
    pub estimated_saved_cost_micros: i64,
    #[sqlx(skip)]
    pub estimated_cost_usd: f64,
    #[sqlx(skip)]
    pub estimated_saved_cost_usd: f64,
}

#[derive(Debug, Serialize, FromRow)]
pub struct ModelUsageBreakdown {
    pub model: String,
    pub tier: String,
    pub total_requests: i64,
    pub input_tokens: i64,
    pub output_tokens: i64,
    pub total_tokens: i64,
    pub cache_hits: i64,
    pub cache_misses: i64,
    pub cache_hit_rate: f64,
    pub saved_tokens: i64,
    pub p50_latency_ms: f64,
    pub p95_latency_ms: f64,
    pub estimated_cost_micros: i64,
    pub estimated_saved_cost_micros: i64,
    #[sqlx(skip)]
    pub estimated_cost_usd: f64,
    #[sqlx(skip)]
    pub estimated_saved_cost_usd: f64,
}

#[derive(Debug, Serialize, FromRow)]
pub struct ToolUsageBreakdown {
    pub tool_name: String,
    pub total_calls: i64,
    pub completed_calls: i64,
    pub failed_calls: i64,
    pub rejected_calls: i64,
    pub awaiting_approval_calls: i64,
    pub success_rate: f64,
    pub avg_duration_ms: f64,
    pub p95_duration_ms: f64,
}

#[derive(Clone)]
pub struct AnalyticsRepository {
    pool: PgPool,
}

fn validate_window(days: i32) -> Result<(), AnalyticsRepoError> {
    if !(1..=MAX_ANALYTICS_WINDOW_DAYS).contains(&days) {
        return Err(AnalyticsRepoError::InvalidInput(format!(
            "days must be between 1 and {MAX_ANALYTICS_WINDOW_DAYS}"
        )));
    }
    Ok(())
}

fn validate_limit(limit: i64) -> Result<(), AnalyticsRepoError> {
    if !(1..=MAX_ANALYTICS_BREAKDOWN_LIMIT).contains(&limit) {
        return Err(AnalyticsRepoError::InvalidInput(format!(
            "limit must be between 1 and {MAX_ANALYTICS_BREAKDOWN_LIMIT}"
        )));
    }
    Ok(())
}

impl AnalyticsRepository {
    pub fn new(pool: PgPool) -> Self {
        Self { pool }
    }

    pub async fn record_usage_event(
        &self,
        event: &NewUsageEvent,
    ) -> Result<UsageEventRecord, AnalyticsRepoError> {
        let record = sqlx::query_as(
            "INSERT INTO usage_events
                (tenant_id, user_id, endpoint, model, tier, cache_status, outcome,
                 input_tokens, output_tokens, saved_tokens, latency_ms,
                 estimated_cost_micros, saved_cost_micros)
             VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13)
             RETURNING *",
        )
        .bind(event.tenant_id)
        .bind(event.user_id)
        .bind(&event.endpoint)
        .bind(&event.model)
        .bind(&event.tier)
        .bind(&event.cache_status)
        .bind(&event.outcome)
        .bind(event.input_tokens)
        .bind(event.output_tokens)
        .bind(event.saved_tokens)
        .bind(event.latency_ms)
        .bind(event.estimated_cost_micros)
        .bind(event.saved_cost_micros)
        .fetch_one(&self.pool)
        .await?;
        Ok(record)
    }

    pub async fn get_overview(
        &self,
        tenant_id: Uuid,
        window_days: i32,
    ) -> Result<AnalyticsOverview, AnalyticsRepoError> {
        validate_window(window_days)?;
        let mut overview = sqlx::query_as::<_, AnalyticsOverview>(
            "SELECT $2 AS window_days, usage.*, t.token_balance AS current_token_balance, t.plan_tier
             FROM tenants t
             CROSS JOIN LATERAL (
                 SELECT COUNT(*) AS total_requests,
                        COUNT(*) FILTER (WHERE outcome = 'ok') AS successful_requests,
                        COUNT(*) FILTER (WHERE outcome = 'error') AS error_requests,
                        COALESCE(SUM(input_tokens), 0) AS total_input_tokens,
                        COALESCE(SUM(output_tokens), 0) AS total_output_tokens,
                        COALESCE(SUM(input_tokens::bigint + output_tokens), 0)::bigint AS total_tokens,
                        COUNT(*) FILTER (WHERE cache_status IN ('hit', 'miss')) AS cache_eligible_requests,
                        COUNT(*) FILTER (WHERE cache_status = 'hit') AS cache_hits,
                        COUNT(*) FILTER (WHERE cache_status = 'miss') AS cache_misses,
                        COUNT(*) FILTER (WHERE cache_status = 'bypass') AS cache_bypasses,
                        COALESCE(COUNT(*) FILTER (WHERE cache_status = 'hit')::float8 /
                            NULLIF(COUNT(*) FILTER (WHERE cache_status IN ('hit', 'miss')), 0), 0)
                            AS cache_hit_rate,
                        COALESCE(SUM(saved_tokens), 0) AS saved_tokens,
                        COALESCE(percentile_cont(0.50) WITHIN GROUP (ORDER BY latency_ms), 0) AS p50_latency_ms,
                        COALESCE(percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms), 0) AS p95_latency_ms,
                        COALESCE(AVG(latency_ms)::float8, 0) AS avg_latency_ms,
                        COALESCE(SUM(estimated_cost_micros), 0)::bigint AS estimated_cost_micros,
                        COALESCE(SUM(saved_cost_micros), 0)::bigint AS estimated_saved_cost_micros
                 FROM usage_events
                 WHERE tenant_id = t.id AND created_at >= NOW() - make_interval(days => $2)
             ) usage
             WHERE t.id = $1",
        )
        .bind(tenant_id)
        .bind(window_days)
        .fetch_optional(&self.pool)
        .await?
        .ok_or(AnalyticsRepoError::NotFound)?;
        overview.estimated_cost_usd = micros_to_usd(overview.estimated_cost_micros);
        overview.estimated_saved_cost_usd = micros_to_usd(overview.estimated_saved_cost_micros);
        Ok(overview)
    }

    pub async fn get_daily_usage(
        &self,
        tenant_id: Uuid,
        window_days: i32,
    ) -> Result<Vec<DailyUsageBucket>, AnalyticsRepoError> {
        validate_window(window_days)?;
        let mut buckets = sqlx::query_as::<_, DailyUsageBucket>(
            "WITH bounds AS (SELECT (now() AT TIME ZONE 'UTC')::date AS today),
                  dates AS (SELECT today - offset_days AS day FROM bounds, generate_series(0, $2::int - 1) offset_days),
                  usage AS (
                      SELECT (created_at AT TIME ZONE 'UTC')::date AS day,
                             COUNT(*) AS requests, SUM(input_tokens) AS input_tokens,
                             SUM(output_tokens) AS output_tokens,
                             SUM(input_tokens::bigint + output_tokens)::bigint AS total_tokens,
                             COUNT(*) FILTER (WHERE cache_status = 'hit') AS cache_hits,
                             COUNT(*) FILTER (WHERE cache_status = 'miss') AS cache_misses,
                             SUM(saved_tokens) AS saved_tokens,
                             percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms) AS p95_latency_ms,
                             SUM(estimated_cost_micros)::bigint AS estimated_cost_micros,
                             SUM(saved_cost_micros)::bigint AS estimated_saved_cost_micros
                      FROM usage_events CROSS JOIN bounds
                      WHERE tenant_id = $1
                        AND created_at >= ((today - ($2 - 1))::timestamp AT TIME ZONE 'UTC')
                        AND created_at < ((today + 1)::timestamp AT TIME ZONE 'UTC')
                      GROUP BY 1
                  )
             SELECT to_char(dates.day, 'YYYY-MM-DD') AS day,
                    COALESCE(requests, 0) AS requests,
                    COALESCE(input_tokens, 0) AS input_tokens,
                    COALESCE(output_tokens, 0) AS output_tokens,
                    COALESCE(total_tokens, 0) AS total_tokens,
                    COALESCE(cache_hits, 0) AS cache_hits,
                    COALESCE(cache_misses, 0) AS cache_misses,
                    COALESCE(saved_tokens, 0) AS saved_tokens,
                    COALESCE(p95_latency_ms, 0) AS p95_latency_ms,
                    COALESCE(estimated_cost_micros, 0) AS estimated_cost_micros,
                    COALESCE(estimated_saved_cost_micros, 0) AS estimated_saved_cost_micros
             FROM dates LEFT JOIN usage USING (day)
             ORDER BY dates.day",
        )
        .bind(tenant_id)
        .bind(window_days)
        .fetch_all(&self.pool)
        .await?;
        for bucket in &mut buckets {
            bucket.estimated_cost_usd = micros_to_usd(bucket.estimated_cost_micros);
            bucket.estimated_saved_cost_usd = micros_to_usd(bucket.estimated_saved_cost_micros);
        }
        Ok(buckets)
    }

    pub async fn get_model_breakdown(
        &self,
        tenant_id: Uuid,
        window_days: i32,
        limit: i64,
    ) -> Result<Vec<ModelUsageBreakdown>, AnalyticsRepoError> {
        validate_window(window_days)?;
        validate_limit(limit)?;
        let mut models = sqlx::query_as::<_, ModelUsageBreakdown>(
            "SELECT model, tier, COUNT(*) AS total_requests,
                    SUM(input_tokens) AS input_tokens,
                    SUM(output_tokens) AS output_tokens,
                    SUM(input_tokens::bigint + output_tokens)::bigint AS total_tokens,
                    COUNT(*) FILTER (WHERE cache_status = 'hit') AS cache_hits,
                    COUNT(*) FILTER (WHERE cache_status = 'miss') AS cache_misses,
                    COALESCE(COUNT(*) FILTER (WHERE cache_status = 'hit')::float8 /
                        NULLIF(COUNT(*) FILTER (WHERE cache_status IN ('hit', 'miss')), 0), 0)
                        AS cache_hit_rate,
                    SUM(saved_tokens) AS saved_tokens,
                    percentile_cont(0.50) WITHIN GROUP (ORDER BY latency_ms) AS p50_latency_ms,
                    percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms) AS p95_latency_ms,
                    SUM(estimated_cost_micros)::bigint AS estimated_cost_micros,
                    SUM(saved_cost_micros)::bigint AS estimated_saved_cost_micros
             FROM usage_events
             WHERE tenant_id = $1 AND created_at >= NOW() - make_interval(days => $2)
             GROUP BY model, tier
             ORDER BY total_tokens DESC, total_requests DESC, model, tier
             LIMIT $3",
        )
        .bind(tenant_id)
        .bind(window_days)
        .bind(limit)
        .fetch_all(&self.pool)
        .await?;
        for model in &mut models {
            model.estimated_cost_usd = micros_to_usd(model.estimated_cost_micros);
            model.estimated_saved_cost_usd = micros_to_usd(model.estimated_saved_cost_micros);
        }
        Ok(models)
    }

    pub async fn get_tool_breakdown(
        &self,
        tenant_id: Uuid,
        window_days: i32,
        limit: i64,
    ) -> Result<Vec<ToolUsageBreakdown>, AnalyticsRepoError> {
        validate_window(window_days)?;
        validate_limit(limit)?;
        let tools = sqlx::query_as(
            "SELECT s.tool_name,
                    COUNT(*) AS total_calls,
                    COUNT(*) FILTER (WHERE s.status = 'completed') AS completed_calls,
                    COUNT(*) FILTER (WHERE s.status = 'failed') AS failed_calls,
                    COUNT(*) FILTER (WHERE s.status = 'rejected') AS rejected_calls,
                    COUNT(*) FILTER (WHERE s.status = 'awaiting_approval') AS awaiting_approval_calls,
                    COUNT(*) FILTER (WHERE s.status = 'completed')::float8 / COUNT(*) AS success_rate,
                    AVG(s.duration_ms)::float8 AS avg_duration_ms,
                    percentile_cont(0.95) WITHIN GROUP (ORDER BY s.duration_ms) AS p95_duration_ms
             FROM agent_steps s
             INNER JOIN agent_runs r ON r.id = s.run_id
             WHERE r.tenant_id = $1 AND s.tool_name IS NOT NULL
                   AND s.created_at >= NOW() - make_interval(days => $2)
             GROUP BY s.tool_name
             ORDER BY total_calls DESC, s.tool_name
             LIMIT $3",
        )
        .bind(tenant_id)
        .bind(window_days)
        .bind(limit)
        .fetch_all(&self.pool)
        .await?;
        Ok(tools)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        AgentRunRepository, DEFAULT_TENANT_ID, NewAgentRun, NewAgentStep, tests::create_test_tenant,
    };
    use serde_json::json;
    use sqlx::postgres::PgPoolOptions;

    #[tokio::test]
    async fn cost_estimation_and_validation_work_deterministically() {
        assert_eq!(estimate_cost_micros("fast", 0, 0), 0);
        assert_eq!(estimate_cost_micros("fast", -100, -50), 0);
        // (1000 + 3*2000 + 1) / 2 = 3500
        assert_eq!(estimate_cost_micros("fast", 1_000, 2_000), 3_500);
        // Ceiling on odd sum: (1 + 0 + 1) / 2 = 1
        assert_eq!(estimate_cost_micros("fast", 1, 0), 1);
        // Reasoning tier: 2 * 1000 + 8 * 500 = 6000
        assert_eq!(estimate_cost_micros("reasoning", 1_000, 500), 6_000);
        assert!((micros_to_usd(1_500_000) - 1.5).abs() < 1e-12);

        let lazy_pool = PgPoolOptions::new()
            .connect_lazy("postgres://test:test@127.0.0.1:5432/test")
            .unwrap();
        let repo = AnalyticsRepository::new(lazy_pool);

        assert!(matches!(
            repo.get_overview(Uuid::nil(), 0).await,
            Err(AnalyticsRepoError::InvalidInput(_))
        ));
        assert!(matches!(
            repo.get_overview(Uuid::nil(), MAX_ANALYTICS_WINDOW_DAYS + 1)
                .await,
            Err(AnalyticsRepoError::InvalidInput(_))
        ));
        assert!(matches!(
            repo.get_model_breakdown(Uuid::nil(), 30, 0).await,
            Err(AnalyticsRepoError::InvalidInput(_))
        ));
        assert!(matches!(
            repo.get_tool_breakdown(Uuid::nil(), 30, MAX_ANALYTICS_BREAKDOWN_LIMIT + 1)
                .await,
            Err(AnalyticsRepoError::InvalidInput(_))
        ));
    }

    fn usage_event(
        tenant_id: Uuid,
        (endpoint, model, tier): (&str, &str, &str),
        (cache_status, outcome): (&str, &str),
        (input_tokens, output_tokens, saved_tokens): (i32, i32, i32),
        latency_ms: i32,
    ) -> NewUsageEvent {
        let (estimated_cost_micros, saved_cost_micros) = if cache_status == "hit" {
            (0, estimate_cost_micros(tier, i64::from(saved_tokens), 0))
        } else {
            (
                estimate_cost_micros(tier, i64::from(input_tokens), i64::from(output_tokens)),
                0,
            )
        };
        NewUsageEvent {
            tenant_id,
            user_id: None,
            endpoint: endpoint.to_string(),
            model: model.to_string(),
            tier: tier.to_string(),
            cache_status: cache_status.to_string(),
            outcome: outcome.to_string(),
            input_tokens,
            output_tokens,
            saved_tokens,
            latency_ms,
            estimated_cost_micros,
            saved_cost_micros,
        }
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn analytics_overview_daily_models_tools_and_isolation(pool: PgPool) {
        let repo = AnalyticsRepository::new(pool.clone());
        let tenant_a = create_test_tenant(&pool).await;
        let tenant_b = create_test_tenant(&pool).await;

        // Missing tenant yields NotFound; empty tenant returns deterministic zeros.
        assert!(matches!(
            repo.get_overview(Uuid::new_v4(), 30).await,
            Err(AnalyticsRepoError::NotFound)
        ));
        let empty = repo.get_overview(tenant_a, 30).await.unwrap();
        assert_eq!(empty.window_days, 30);
        assert_eq!(empty.total_requests, 0);
        assert_eq!(empty.cache_hit_rate, 0.0);
        assert_eq!(empty.p95_latency_ms, 0.0);
        assert_eq!(empty.estimated_cost_micros, 0);
        assert_eq!(empty.current_token_balance, 100_000);
        let daily = repo.get_daily_usage(tenant_a, 30).await.unwrap();
        assert_eq!(daily.len(), 30);
        assert!(
            daily
                .iter()
                .all(|bucket| bucket.requests == 0 && bucket.total_tokens == 0)
        );
        assert!(
            repo.get_model_breakdown(tenant_a, 30, 20)
                .await
                .unwrap()
                .is_empty()
        );
        assert!(
            repo.get_tool_breakdown(tenant_a, 30, 20)
                .await
                .unwrap()
                .is_empty()
        );

        // Insert tenant A events across models, cache statuses, outcomes, and days.
        let e1 = repo
            .record_usage_event(&usage_event(
                tenant_a,
                ("rag_chat_stream", "deepseek-chat", "fast"),
                ("miss", "ok"),
                (200, 100, 0),
                100,
            ))
            .await
            .unwrap();
        let _e2 = repo
            .record_usage_event(&usage_event(
                tenant_a,
                ("rag_chat_stream", "deepseek-chat", "fast"),
                ("hit", "ok"),
                (0, 0, 300),
                10,
            ))
            .await
            .unwrap();
        let e3 = repo
            .record_usage_event(&usage_event(
                tenant_a,
                ("agent_run", "deepseek-reasoner", "reasoning"),
                ("bypass", "error"),
                (500, 0, 0),
                300,
            ))
            .await
            .unwrap();
        let e_old = repo
            .record_usage_event(&usage_event(
                tenant_a,
                ("chat", "legacy-model", "fast"),
                ("bypass", "ok"),
                (900, 100, 0),
                999,
            ))
            .await
            .unwrap();
        // Move e1 to 2 days ago (within 30d window) and e_old to 40 days ago (outside 30d window).
        sqlx::query("UPDATE usage_events SET created_at = NOW() - INTERVAL '2 days' WHERE id = $1")
            .bind(e1.id)
            .execute(&pool)
            .await
            .unwrap();
        sqlx::query(
            "UPDATE usage_events SET created_at = NOW() - INTERVAL '40 days' WHERE id = $1",
        )
        .bind(e_old.id)
        .execute(&pool)
        .await
        .unwrap();

        // Noise event on tenant B & default tenant must never leak into tenant A.
        repo.record_usage_event(&usage_event(
            tenant_b,
            ("chat", "tenant-b-model", "fast"),
            ("hit", "ok"),
            (1000, 1000, 5000),
            50,
        ))
        .await
        .unwrap();

        let overview = repo.get_overview(tenant_a, 30).await.unwrap();
        assert_eq!(overview.total_requests, 3);
        assert_eq!(overview.successful_requests, 2);
        assert_eq!(overview.error_requests, 1);
        assert_eq!(overview.total_input_tokens, 700);
        assert_eq!(overview.total_output_tokens, 100);
        assert_eq!(overview.total_tokens, 800);
        assert_eq!(overview.cache_eligible_requests, 2);
        assert_eq!(overview.cache_hits, 1);
        assert_eq!(overview.cache_misses, 1);
        assert_eq!(overview.cache_bypasses, 1);
        assert!((overview.cache_hit_rate - 0.5).abs() < 1e-9);
        assert_eq!(overview.saved_tokens, 300);
        assert!((overview.p50_latency_ms - 100.0).abs() < 1e-9);
        assert!((overview.p95_latency_ms - 280.0).abs() < 1e-9);
        assert_eq!(
            overview.estimated_cost_micros,
            estimate_cost_micros("fast", 200, 100) + estimate_cost_micros("reasoning", 500, 0)
        );
        assert_eq!(
            overview.estimated_saved_cost_micros,
            estimate_cost_micros("fast", 300, 0)
        );

        let daily = repo.get_daily_usage(tenant_a, 30).await.unwrap();
        assert_eq!(daily.len(), 30);
        assert!(daily.windows(2).all(|days| days[0].day < days[1].day));
        assert_eq!(
            daily
                .iter()
                .filter(|day| day.requests > 0)
                .map(|day| day.requests)
                .collect::<Vec<_>>(),
            [1, 2]
        );
        assert_eq!(daily.iter().map(|b| b.total_tokens).sum::<i64>(), 800);

        let models = repo.get_model_breakdown(tenant_a, 30, 10).await.unwrap();
        assert_eq!(models.len(), 2);
        assert_eq!(models[0].model, "deepseek-reasoner");
        assert_eq!(models[0].total_tokens, 500);
        assert_eq!(models[1].model, "deepseek-chat");
        assert_eq!(models[1].total_requests, 2);
        assert!((models[1].cache_hit_rate - 0.5).abs() < 1e-9);
        assert_eq!(
            repo.get_model_breakdown(tenant_a, 30, 1)
                .await
                .unwrap()
                .len(),
            1
        );

        // Agent step tool breakdown strictly scoped by tenant_id and non-null tool_name.
        let run_a = AgentRunRepository::create_run(
            &pool,
            NewAgentRun {
                tenant_id: tenant_a,
                goal: "Analyze code".into(),
                status: "completed".into(),
                state_json: json!({ "status": "completed" }),
                plan_json: None,
            },
        )
        .await
        .unwrap();
        let run_b = AgentRunRepository::create_run(
            &pool,
            NewAgentRun {
                tenant_id: tenant_b,
                goal: "Other tenant".into(),
                status: "completed".into(),
                state_json: json!({ "status": "completed" }),
                plan_json: None,
            },
        )
        .await
        .unwrap();
        for (idx, (run_id, tid, tool_name, status, duration_ms)) in [
            (
                run_a.id,
                tenant_a,
                Some("search_knowledge_base"),
                "completed",
                20,
            ),
            (
                run_a.id,
                tenant_a,
                Some("search_knowledge_base"),
                "failed",
                80,
            ),
            (
                run_a.id,
                tenant_a,
                Some("parse_code_symbols"),
                "rejected",
                15,
            ),
            (run_a.id, tenant_a, None, "completed", 50),
            (
                run_b.id,
                tenant_b,
                Some("search_knowledge_base"),
                "completed",
                500,
            ),
        ]
        .into_iter()
        .enumerate()
        {
            AgentRunRepository::upsert_step(
                &pool,
                tid,
                NewAgentStep {
                    run_id,
                    step_id: format!("step-{idx}"),
                    step_index: idx as i32,
                    title: format!("Step {idx}"),
                    tool_name: tool_name.map(str::to_string),
                    arguments_json: json!({}),
                    status: status.to_string(),
                    output: None,
                    duration_ms,
                },
            )
            .await
            .unwrap();
        }
        // Keep compiler happy if e3 unused beyond insert check.
        let _ = (e3.id, DEFAULT_TENANT_ID);

        let tools_a = repo.get_tool_breakdown(tenant_a, 30, 10).await.unwrap();
        assert_eq!(tools_a.len(), 2);
        assert_eq!(tools_a[0].tool_name, "search_knowledge_base");
        assert_eq!(tools_a[0].total_calls, 2);
        assert_eq!(tools_a[0].completed_calls, 1);
        assert_eq!(tools_a[0].failed_calls, 1);
        assert!((tools_a[0].success_rate - 0.5).abs() < 1e-9);
        assert!((tools_a[0].avg_duration_ms - 50.0).abs() < 1e-9);
        assert_eq!(tools_a[1].tool_name, "parse_code_symbols");
        assert_eq!(tools_a[1].rejected_calls, 1);

        let tools_b = repo.get_tool_breakdown(tenant_b, 30, 10).await.unwrap();
        assert_eq!(tools_b.len(), 1);
        assert_eq!(tools_b[0].total_calls, 1);
    }
}
