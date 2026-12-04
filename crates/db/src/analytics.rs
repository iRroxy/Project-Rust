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

    /// Persist a batch in one statement without returning analytics rows.
    pub async fn record_usage_events(
        &self,
        batch: &[NewUsageEvent],
    ) -> Result<(), AnalyticsRepoError> {
        sqlx::query(
            "INSERT INTO usage_events
                (tenant_id, user_id, endpoint, model, tier, cache_status, outcome,
                 input_tokens, output_tokens, saved_tokens, latency_ms,
                 estimated_cost_micros, saved_cost_micros)
             SELECT * FROM UNNEST(
                 $1::uuid[], $2::uuid[], $3::text[], $4::text[], $5::text[],
                 $6::text[], $7::text[], $8::int4[], $9::int4[], $10::int4[],
                 $11::int4[], $12::int8[], $13::int8[]
             )",
        )
        .bind(
            batch
                .iter()
                .map(|event| event.tenant_id)
                .collect::<Vec<_>>(),
        )
        .bind(batch.iter().map(|event| event.user_id).collect::<Vec<_>>())
        .bind(
            batch
                .iter()
                .map(|event| event.endpoint.as_str())
                .collect::<Vec<_>>(),
        )
        .bind(
            batch
                .iter()
                .map(|event| event.model.as_str())
                .collect::<Vec<_>>(),
        )
        .bind(
            batch
                .iter()
                .map(|event| event.tier.as_str())
                .collect::<Vec<_>>(),
        )
        .bind(
            batch
                .iter()
                .map(|event| event.cache_status.as_str())
                .collect::<Vec<_>>(),
        )
        .bind(
            batch
                .iter()
                .map(|event| event.outcome.as_str())
                .collect::<Vec<_>>(),
        )
        .bind(
            batch
                .iter()
                .map(|event| event.input_tokens)
                .collect::<Vec<_>>(),
        )
        .bind(
            batch
                .iter()
                .map(|event| event.output_tokens)
                .collect::<Vec<_>>(),
        )
        .bind(
            batch
                .iter()
                .map(|event| event.saved_tokens)
                .collect::<Vec<_>>(),
        )
        .bind(
            batch
                .iter()
                .map(|event| event.latency_ms)
                .collect::<Vec<_>>(),
        )
        .bind(
            batch
                .iter()
                .map(|event| event.estimated_cost_micros)
                .collect::<Vec<_>>(),
        )
        .bind(
            batch
                .iter()
                .map(|event| event.saved_cost_micros)
                .collect::<Vec<_>>(),
        )
        .execute(&self.pool)
        .await?;
        Ok(())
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
}
