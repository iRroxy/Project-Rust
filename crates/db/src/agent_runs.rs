use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sqlx::{FromRow, PgConnection, PgExecutor, PgPool};
use thiserror::Error;
use uuid::Uuid;

/// Persisted top-level execution run checkpoint row from `agent_runs`.
#[derive(Debug, Clone, Serialize, Deserialize, FromRow)]
pub struct AgentRunRecord {
    pub id: Uuid,
    pub goal: String,
    pub status: String,
    pub state_json: Value,
    pub plan_json: Option<Value>,
    pub final_answer: Option<String>,
    pub error_message: Option<String>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

/// Persisted step execution row from `agent_steps`.
#[derive(Debug, Clone, Serialize, Deserialize, FromRow)]
pub struct AgentStepRecord {
    pub id: Uuid,
    pub run_id: Uuid,
    pub step_id: String,
    pub step_index: i32,
    pub title: String,
    pub tool_name: Option<String>,
    pub arguments_json: Value,
    pub status: String,
    pub output: Option<String>,
    pub duration_ms: i64,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

/// Persisted HITL approval gate row from `agent_approvals`.
#[derive(Debug, Clone, Serialize, Deserialize, FromRow)]
pub struct AgentApprovalRecord {
    pub id: Uuid,
    pub run_id: Uuid,
    pub step_id: String,
    pub tool_name: String,
    pub arguments_json: Value,
    pub reason: String,
    pub status: String,
    pub decision_note: Option<String>,
    pub decided_at: Option<DateTime<Utc>>,
    pub created_at: DateTime<Utc>,
}

/// Combined run snapshot returned by [`AgentRunRepository::get_run_detail`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentRunDetail {
    pub run: AgentRunRecord,
    pub steps: Vec<AgentStepRecord>,
    pub pending_approval: Option<AgentApprovalRecord>,
}

/// Input payload for creating a new row in `agent_runs`.
#[derive(Debug, Clone)]
pub struct NewAgentRun {
    pub goal: String,
    pub status: String,
    pub state_json: Value,
    pub plan_json: Option<Value>,
}

/// Input payload for upserting a step trace row into `agent_steps`.
#[derive(Debug, Clone)]
pub struct NewAgentStep {
    pub run_id: Uuid,
    pub step_id: String,
    pub step_index: i32,
    pub title: String,
    pub tool_name: Option<String>,
    pub arguments_json: Value,
    pub status: String,
    pub output: Option<String>,
    pub duration_ms: i64,
}

/// Input payload for creating a pending approval request in `agent_approvals`.
#[derive(Debug, Clone)]
pub struct NewAgentApproval {
    pub run_id: Uuid,
    pub step_id: String,
    pub tool_name: String,
    pub arguments_json: Value,
    pub reason: String,
}

/// Errors returned by [`AgentRunRepository`].
#[derive(Debug, Error)]
pub enum AgentRunRepoError {
    #[error("invalid agent run input: {0}")]
    InvalidInput(String),

    #[error("{0}")]
    NotFound(String),

    #[error("invalid agent run state transition: {0}")]
    InvalidState(String),

    #[error("database error: {0}")]
    Database(#[from] sqlx::Error),
}

/// PostgreSQL repository managing checkpointed agent runs, steps, and HITL approvals.
pub struct AgentRunRepository;

impl AgentRunRepository {
    pub async fn create_run(
        pool: &PgPool,
        input: NewAgentRun,
    ) -> Result<AgentRunRecord, AgentRunRepoError> {
        let goal = input.goal.trim();
        if goal.is_empty() {
            return Err(AgentRunRepoError::InvalidInput(
                "goal cannot be empty".to_string(),
            ));
        }
        if !input.state_json.is_object() {
            return Err(AgentRunRepoError::InvalidInput(
                "state_json must be a JSON object".to_string(),
            ));
        }
        if let Some(plan) = &input.plan_json
            && !plan.is_object()
        {
            return Err(AgentRunRepoError::InvalidInput(
                "plan_json must be a JSON object when provided".to_string(),
            ));
        }

        let row = sqlx::query_as::<_, AgentRunRecord>(
            r#"
            INSERT INTO agent_runs (goal, status, state_json, plan_json)
            VALUES ($1, $2, $3, $4)
            RETURNING
                id,
                goal,
                status,
                state_json,
                plan_json,
                final_answer,
                error_message,
                created_at,
                updated_at
            "#,
        )
        .bind(goal)
        .bind(input.status.trim())
        .bind(&input.state_json)
        .bind(&input.plan_json)
        .fetch_one(pool)
        .await?;

        Ok(row)
    }

    pub async fn get_run<'e>(
        executor: impl PgExecutor<'e>,
        run_id: Uuid,
    ) -> Result<AgentRunRecord, AgentRunRepoError> {
        sqlx::query_as::<_, AgentRunRecord>(
            r#"
            SELECT
                id,
                goal,
                status,
                state_json,
                plan_json,
                final_answer,
                error_message,
                created_at,
                updated_at
            FROM agent_runs
            WHERE id = $1
            "#,
        )
        .bind(run_id)
        .fetch_optional(executor)
        .await?
        .ok_or_else(|| AgentRunRepoError::NotFound(format!("agent run {run_id} not found")))
    }

    pub async fn list_runs(
        pool: &PgPool,
        limit: i64,
    ) -> Result<Vec<AgentRunRecord>, AgentRunRepoError> {
        let bounded = limit.clamp(1, 200);
        let rows = sqlx::query_as::<_, AgentRunRecord>(
            r#"
            SELECT
                id,
                goal,
                status,
                state_json,
                plan_json,
                final_answer,
                error_message,
                created_at,
                updated_at
            FROM agent_runs
            ORDER BY updated_at DESC, created_at DESC
            LIMIT $1
            "#,
        )
        .bind(bounded)
        .fetch_all(pool)
        .await?;
        Ok(rows)
    }

    pub async fn update_run_state<'e>(
        executor: impl PgExecutor<'e>,
        run_id: Uuid,
        status: &str,
        state_json: &Value,
        plan_json: Option<&Value>,
        final_answer: Option<&str>,
        error_message: Option<&str>,
    ) -> Result<AgentRunRecord, AgentRunRepoError> {
        if !state_json.is_object() {
            return Err(AgentRunRepoError::InvalidInput(
                "state_json must be a JSON object".to_string(),
            ));
        }

        let row = sqlx::query_as::<_, AgentRunRecord>(
            r#"
            UPDATE agent_runs
            SET
                status = $2,
                state_json = $3,
                plan_json = COALESCE($4, plan_json),
                final_answer = COALESCE($5, final_answer),
                error_message = $6,
                updated_at = NOW()
            WHERE id = $1
            RETURNING
                id,
                goal,
                status,
                state_json,
                plan_json,
                final_answer,
                error_message,
                created_at,
                updated_at
            "#,
        )
        .bind(run_id)
        .bind(status.trim())
        .bind(state_json)
        .bind(plan_json)
        .bind(final_answer)
        .bind(error_message)
        .fetch_optional(executor)
        .await?
        .ok_or_else(|| AgentRunRepoError::NotFound(format!("agent run {run_id} not found")))?;

        Ok(row)
    }

    pub async fn upsert_step<'e>(
        executor: impl PgExecutor<'e>,
        input: NewAgentStep,
    ) -> Result<AgentStepRecord, AgentRunRepoError> {
        let step_id = input.step_id.trim();
        if step_id.is_empty() {
            return Err(AgentRunRepoError::InvalidInput(
                "step_id cannot be empty".to_string(),
            ));
        }
        if input.step_index < 0 || input.duration_ms < 0 {
            return Err(AgentRunRepoError::InvalidInput(
                "step_index and duration_ms must be non-negative".to_string(),
            ));
        }

        let row = sqlx::query_as::<_, AgentStepRecord>(
            r#"
            INSERT INTO agent_steps (
                run_id,
                step_id,
                step_index,
                title,
                tool_name,
                arguments_json,
                status,
                output,
                duration_ms
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
            ON CONFLICT (run_id, step_id) DO UPDATE
            SET
                step_index = EXCLUDED.step_index,
                title = EXCLUDED.title,
                tool_name = EXCLUDED.tool_name,
                arguments_json = EXCLUDED.arguments_json,
                status = EXCLUDED.status,
                output = EXCLUDED.output,
                duration_ms = EXCLUDED.duration_ms,
                updated_at = NOW()
            RETURNING
                id,
                run_id,
                step_id,
                step_index,
                title,
                tool_name,
                arguments_json,
                status,
                output,
                duration_ms,
                created_at,
                updated_at
            "#,
        )
        .bind(input.run_id)
        .bind(step_id)
        .bind(input.step_index)
        .bind(input.title.trim())
        .bind(input.tool_name.as_deref())
        .bind(&input.arguments_json)
        .bind(input.status.trim())
        .bind(input.output.as_deref())
        .bind(input.duration_ms)
        .fetch_one(executor)
        .await?;

        Ok(row)
    }

    pub async fn list_steps<'e>(
        executor: impl PgExecutor<'e>,
        run_id: Uuid,
    ) -> Result<Vec<AgentStepRecord>, AgentRunRepoError> {
        let rows = sqlx::query_as::<_, AgentStepRecord>(
            r#"
            SELECT
                id,
                run_id,
                step_id,
                step_index,
                title,
                tool_name,
                arguments_json,
                status,
                output,
                duration_ms,
                created_at,
                updated_at
            FROM agent_steps
            WHERE run_id = $1
            ORDER BY step_index ASC, created_at ASC
            "#,
        )
        .bind(run_id)
        .fetch_all(executor)
        .await?;
        Ok(rows)
    }

    pub async fn create_approval<'e>(
        executor: impl PgExecutor<'e>,
        input: NewAgentApproval,
    ) -> Result<AgentApprovalRecord, AgentRunRepoError> {
        if input.step_id.trim().is_empty() || input.tool_name.trim().is_empty() {
            return Err(AgentRunRepoError::InvalidInput(
                "approval step_id and tool_name cannot be empty".to_string(),
            ));
        }

        let row = sqlx::query_as::<_, AgentApprovalRecord>(
            r#"
            INSERT INTO agent_approvals (run_id, step_id, tool_name, arguments_json, reason)
            VALUES ($1, $2, $3, $4, $5)
            RETURNING
                id,
                run_id,
                step_id,
                tool_name,
                arguments_json,
                reason,
                status,
                decision_note,
                decided_at,
                created_at
            "#,
        )
        .bind(input.run_id)
        .bind(input.step_id.trim())
        .bind(input.tool_name.trim())
        .bind(&input.arguments_json)
        .bind(input.reason.trim())
        .fetch_one(executor)
        .await?;

        Ok(row)
    }

    pub async fn get_pending_approval<'e>(
        executor: impl PgExecutor<'e>,
        run_id: Uuid,
    ) -> Result<Option<AgentApprovalRecord>, AgentRunRepoError> {
        let row = sqlx::query_as::<_, AgentApprovalRecord>(
            r#"
            SELECT
                id,
                run_id,
                step_id,
                tool_name,
                arguments_json,
                reason,
                status,
                decision_note,
                decided_at,
                created_at
            FROM agent_approvals
            WHERE run_id = $1 AND status = 'pending'
            ORDER BY created_at DESC
            LIMIT 1
            "#,
        )
        .bind(run_id)
        .fetch_optional(executor)
        .await?;
        Ok(row)
    }

    /// Atomically transition a `'pending'` approval row to `'approved'` or `'rejected'`.
    ///
    /// Rejects duplicate or stale decisions with [`AgentRunRepoError::InvalidState`] so
    /// high-risk tools cannot be executed more than once.
    pub async fn decide_approval(
        pool: &PgPool,
        run_id: Uuid,
        approval_id: Uuid,
        decision: &str,
        note: Option<&str>,
    ) -> Result<AgentApprovalRecord, AgentRunRepoError> {
        let mut connection = pool.acquire().await?;
        Self::decide_approval_on(&mut connection, run_id, approval_id, decision, note).await
    }

    pub async fn decide_approval_on(
        connection: &mut PgConnection,
        run_id: Uuid,
        approval_id: Uuid,
        decision: &str,
        note: Option<&str>,
    ) -> Result<AgentApprovalRecord, AgentRunRepoError> {
        let decision = decision.trim();
        if decision != "approved" && decision != "rejected" {
            return Err(AgentRunRepoError::InvalidInput(format!(
                "decision must be 'approved' or 'rejected', got '{decision}'"
            )));
        }

        let updated = sqlx::query_as::<_, AgentApprovalRecord>(
            r#"
            UPDATE agent_approvals
            SET
                status = $3,
                decision_note = $4,
                decided_at = NOW()
            WHERE id = $1 AND run_id = $2 AND status = 'pending'
            RETURNING
                id,
                run_id,
                step_id,
                tool_name,
                arguments_json,
                reason,
                status,
                decision_note,
                decided_at,
                created_at
            "#,
        )
        .bind(approval_id)
        .bind(run_id)
        .bind(decision)
        .bind(note)
        .fetch_optional(&mut *connection)
        .await?;

        if let Some(record) = updated {
            return Ok(record);
        }

        let existing_status: Option<String> =
            sqlx::query_scalar("SELECT status FROM agent_approvals WHERE id = $1 AND run_id = $2")
                .bind(approval_id)
                .bind(run_id)
                .fetch_optional(&mut *connection)
                .await?;

        match existing_status {
            None => Err(AgentRunRepoError::NotFound(format!(
                "approval {approval_id} not found for agent run {run_id}"
            ))),
            Some(status) => Err(AgentRunRepoError::InvalidState(format!(
                "approval {approval_id} already finalized with status '{status}'"
            ))),
        }
    }

    pub async fn get_run_detail(
        pool: &PgPool,
        run_id: Uuid,
    ) -> Result<AgentRunDetail, AgentRunRepoError> {
        let mut snapshot = pool.begin().await?;
        sqlx::query("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            .execute(&mut *snapshot)
            .await?;
        let run = Self::get_run(&mut *snapshot, run_id).await?;
        let steps = Self::list_steps(&mut *snapshot, run_id).await?;
        let pending_approval = Self::get_pending_approval(&mut *snapshot, run_id).await?;
        snapshot.commit().await?;
        Ok(AgentRunDetail {
            run,
            steps,
            pending_approval,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MIGRATOR;
    use serde_json::json;

    #[test]
    fn embedded_migrations_include_agent_persistence_tables() {
        let m = MIGRATOR
            .iter()
            .find(|m| m.description.contains("agent runs"))
            .expect("agent runs & approvals migration must be embedded");
        assert!(m.sql.contains("CREATE TABLE IF NOT EXISTS agent_runs"));
        assert!(m.sql.contains("CREATE TABLE IF NOT EXISTS agent_steps"));
        assert!(m.sql.contains("CREATE TABLE IF NOT EXISTS agent_approvals"));
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn agent_run_repository_persists_checkpoints_steps_and_atomic_approvals(pool: PgPool) {
        let run = AgentRunRepository::create_run(
            &pool,
            NewAgentRun {
                goal: "Deploy staging".to_string(),
                status: "planning".to_string(),
                state_json: json!({ "state": "planning", "goal": "Deploy staging", "revision": 0 }),
                plan_json: Some(json!({ "plan_id": "p1", "steps": [] })),
            },
        )
        .await
        .unwrap();
        assert_eq!(run.status, "planning");

        AgentRunRepository::upsert_step(
            &pool,
            NewAgentStep {
                run_id: run.id,
                step_id: "s1".to_string(),
                step_index: 0,
                title: "Run tests".to_string(),
                tool_name: Some("parse_code_symbols".to_string()),
                arguments_json: json!({ "language": "rust" }),
                status: "completed".to_string(),
                output: Some("ok".to_string()),
                duration_ms: 12,
            },
        )
        .await
        .unwrap();

        let approval = AgentRunRepository::create_approval(
            &pool,
            NewAgentApproval {
                run_id: run.id,
                step_id: "s2".to_string(),
                tool_name: "deploy_env".to_string(),
                arguments_json: json!({ "target": "staging" }),
                reason: "Mutates staging".to_string(),
            },
        )
        .await
        .unwrap();
        assert_eq!(approval.status, "pending");

        let paused = AgentRunRepository::update_run_state(
            &pool,
            run.id,
            "awaiting_approval",
            &json!({ "state": "awaiting_approval", "goal": "Deploy staging" }),
            None,
            None,
            None,
        )
        .await
        .unwrap();
        assert_eq!(paused.status, "awaiting_approval");

        let detail = AgentRunRepository::get_run_detail(&pool, run.id)
            .await
            .unwrap();
        assert_eq!(detail.steps.len(), 1);
        assert_eq!(detail.pending_approval.as_ref().unwrap().id, approval.id);

        // Approve once succeeds; second attempt is rejected as InvalidState
        let decided = AgentRunRepository::decide_approval(
            &pool,
            run.id,
            approval.id,
            "approved",
            Some("LGTM"),
        )
        .await
        .unwrap();
        assert_eq!(decided.status, "approved");
        assert!(decided.decided_at.is_some());

        let dup_err =
            AgentRunRepository::decide_approval(&pool, run.id, approval.id, "approved", None)
                .await
                .unwrap_err();
        assert!(matches!(dup_err, AgentRunRepoError::InvalidState(_)));
    }
}
