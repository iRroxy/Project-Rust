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
    #[serde(default)]
    pub tenant_id: Uuid,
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
    pub tenant_id: Uuid,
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
            INSERT INTO agent_runs (tenant_id, goal, status, state_json, plan_json)
            VALUES ($1, $2, $3, $4, $5)
            RETURNING
                id,
                tenant_id,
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
        .bind(input.tenant_id)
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
        tenant_id: Uuid,
        run_id: Uuid,
    ) -> Result<AgentRunRecord, AgentRunRepoError> {
        sqlx::query_as::<_, AgentRunRecord>(
            r#"
            SELECT
                id,
                tenant_id,
                goal,
                status,
                state_json,
                plan_json,
                final_answer,
                error_message,
                created_at,
                updated_at
            FROM agent_runs
            WHERE id = $1 AND tenant_id = $2
            "#,
        )
        .bind(run_id)
        .bind(tenant_id)
        .fetch_optional(executor)
        .await?
        .ok_or_else(|| AgentRunRepoError::NotFound(format!("agent run {run_id} not found")))
    }

    pub async fn list_runs(
        pool: &PgPool,
        tenant_id: Uuid,
        limit: i64,
    ) -> Result<Vec<AgentRunRecord>, AgentRunRepoError> {
        let bounded = limit.clamp(1, 200);
        let rows = sqlx::query_as::<_, AgentRunRecord>(
            r#"
            SELECT
                id,
                tenant_id,
                goal,
                status,
                state_json,
                plan_json,
                final_answer,
                error_message,
                created_at,
                updated_at
            FROM agent_runs
            WHERE tenant_id = $1
            ORDER BY updated_at DESC, created_at DESC
            LIMIT $2
            "#,
        )
        .bind(tenant_id)
        .bind(bounded)
        .fetch_all(pool)
        .await?;
        Ok(rows)
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn update_run_state<'e>(
        executor: impl PgExecutor<'e>,
        tenant_id: Uuid,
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
                status = $3,
                state_json = $4,
                plan_json = COALESCE($5, plan_json),
                final_answer = COALESCE($6, final_answer),
                error_message = $7,
                updated_at = NOW()
            WHERE id = $1 AND tenant_id = $2
            RETURNING
                id,
                tenant_id,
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
        .bind(tenant_id)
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
        tenant_id: Uuid,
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
            SELECT r.id, $3, $4, $5, $6, $7, $8, $9, $10
            FROM agent_runs r
            WHERE r.id = $1 AND r.tenant_id = $2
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
        .bind(tenant_id)
        .bind(step_id)
        .bind(input.step_index)
        .bind(input.title.trim())
        .bind(input.tool_name.as_deref())
        .bind(&input.arguments_json)
        .bind(input.status.trim())
        .bind(input.output.as_deref())
        .bind(input.duration_ms)
        .fetch_optional(executor)
        .await?
        .ok_or_else(|| {
            AgentRunRepoError::NotFound(format!("agent run {} not found", input.run_id))
        })?;

        Ok(row)
    }

    pub async fn list_steps<'e>(
        executor: impl PgExecutor<'e>,
        tenant_id: Uuid,
        run_id: Uuid,
    ) -> Result<Vec<AgentStepRecord>, AgentRunRepoError> {
        let rows = sqlx::query_as::<_, AgentStepRecord>(
            r#"
            SELECT s.*
            FROM agent_steps s
            INNER JOIN agent_runs r ON r.id = s.run_id
            WHERE s.run_id = $1 AND r.tenant_id = $2
            ORDER BY s.step_index ASC, s.created_at ASC
            "#,
        )
        .bind(run_id)
        .bind(tenant_id)
        .fetch_all(executor)
        .await?;
        Ok(rows)
    }

    pub async fn create_approval<'e>(
        executor: impl PgExecutor<'e>,
        tenant_id: Uuid,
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
            SELECT r.id, $3, $4, $5, $6
            FROM agent_runs r
            WHERE r.id = $1 AND r.tenant_id = $2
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
        .bind(tenant_id)
        .bind(input.step_id.trim())
        .bind(input.tool_name.trim())
        .bind(&input.arguments_json)
        .bind(input.reason.trim())
        .fetch_optional(executor)
        .await?
        .ok_or_else(|| {
            AgentRunRepoError::NotFound(format!("agent run {} not found", input.run_id))
        })?;

        Ok(row)
    }

    pub async fn get_pending_approval<'e>(
        executor: impl PgExecutor<'e>,
        tenant_id: Uuid,
        run_id: Uuid,
    ) -> Result<Option<AgentApprovalRecord>, AgentRunRepoError> {
        let row = sqlx::query_as::<_, AgentApprovalRecord>(
            r#"
            SELECT a.*
            FROM agent_approvals a
            INNER JOIN agent_runs r ON r.id = a.run_id
            WHERE a.run_id = $1 AND r.tenant_id = $2 AND a.status = 'pending'
            ORDER BY a.created_at DESC
            LIMIT 1
            "#,
        )
        .bind(run_id)
        .bind(tenant_id)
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
        tenant_id: Uuid,
        run_id: Uuid,
        approval_id: Uuid,
        decision: &str,
        note: Option<&str>,
    ) -> Result<AgentApprovalRecord, AgentRunRepoError> {
        let mut connection = pool.acquire().await?;
        Self::decide_approval_on(
            &mut connection,
            tenant_id,
            run_id,
            approval_id,
            decision,
            note,
        )
        .await
    }

    pub async fn decide_approval_on(
        connection: &mut PgConnection,
        tenant_id: Uuid,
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
            UPDATE agent_approvals a
            SET
                status = $4,
                decision_note = $5,
                decided_at = NOW()
            FROM agent_runs r
            WHERE a.id = $1 AND a.run_id = $2 AND r.id = a.run_id
              AND r.tenant_id = $3 AND a.status = 'pending'
            RETURNING a.*
            "#,
        )
        .bind(approval_id)
        .bind(run_id)
        .bind(tenant_id)
        .bind(decision)
        .bind(note)
        .fetch_optional(&mut *connection)
        .await?;

        if let Some(record) = updated {
            return Ok(record);
        }

        let existing_status: Option<String> = sqlx::query_scalar(
            "SELECT a.status FROM agent_approvals a
             INNER JOIN agent_runs r ON r.id = a.run_id
             WHERE a.id = $1 AND a.run_id = $2 AND r.tenant_id = $3",
        )
        .bind(approval_id)
        .bind(run_id)
        .bind(tenant_id)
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
        tenant_id: Uuid,
        run_id: Uuid,
    ) -> Result<AgentRunDetail, AgentRunRepoError> {
        let mut snapshot = pool.begin().await?;
        sqlx::query("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            .execute(&mut *snapshot)
            .await?;
        let run = Self::get_run(&mut *snapshot, tenant_id, run_id).await?;
        let steps = Self::list_steps(&mut *snapshot, tenant_id, run_id).await?;
        let pending_approval =
            Self::get_pending_approval(&mut *snapshot, tenant_id, run_id).await?;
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
    use crate::{DEFAULT_TENANT_ID, MIGRATOR, tests::create_test_tenant};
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
    async fn agent_runs_are_isolated_by_tenant(pool: PgPool) {
        let tenant_a = DEFAULT_TENANT_ID;
        let tenant_b = create_test_tenant(&pool).await;
        let state = json!({"state": "awaiting_approval"});
        let run = AgentRunRepository::create_run(
            &pool,
            NewAgentRun {
                tenant_id: tenant_a,
                goal: "Deploy staging".into(),
                status: "awaiting_approval".into(),
                state_json: state.clone(),
                plan_json: None,
            },
        )
        .await
        .unwrap();
        assert_eq!(run.tenant_id, tenant_a);
        let step = NewAgentStep {
            run_id: run.id,
            step_id: "deploy".into(),
            step_index: 0,
            title: "Deploy staging".into(),
            tool_name: Some("deploy_env".into()),
            arguments_json: json!({"target": "staging"}),
            status: "awaiting_approval".into(),
            output: None,
            duration_ms: 0,
        };
        let approval = NewAgentApproval {
            run_id: run.id,
            step_id: step.step_id.clone(),
            tool_name: "deploy_env".into(),
            arguments_json: step.arguments_json.clone(),
            reason: "Mutates staging".into(),
        };
        let saved_step = AgentRunRepository::upsert_step(&pool, tenant_a, step.clone())
            .await
            .unwrap();
        let saved_approval = AgentRunRepository::create_approval(&pool, tenant_a, approval.clone())
            .await
            .unwrap();

        assert_eq!(
            AgentRunRepository::list_runs(&pool, tenant_a, 10)
                .await
                .unwrap()[0]
                .id,
            run.id
        );
        assert!(
            AgentRunRepository::list_runs(&pool, tenant_b, 10)
                .await
                .unwrap()
                .is_empty()
        );
        assert!(matches!(
            AgentRunRepository::get_run(&pool, tenant_b, run.id).await,
            Err(AgentRunRepoError::NotFound(_))
        ));
        assert!(matches!(
            AgentRunRepository::get_run_detail(&pool, tenant_b, run.id).await,
            Err(AgentRunRepoError::NotFound(_))
        ));
        assert!(matches!(
            AgentRunRepository::update_run_state(
                &pool,
                tenant_b,
                run.id,
                "failed",
                &json!({"state": "failed"}),
                None,
                None,
                None,
            )
            .await,
            Err(AgentRunRepoError::NotFound(_))
        ));
        assert!(
            AgentRunRepository::list_steps(&pool, tenant_b, run.id)
                .await
                .unwrap()
                .is_empty()
        );
        assert!(matches!(
            AgentRunRepository::upsert_step(
                &pool,
                tenant_b,
                NewAgentStep {
                    title: "foreign edit".into(),
                    ..step
                },
            )
            .await,
            Err(AgentRunRepoError::NotFound(_))
        ));
        assert!(matches!(
            AgentRunRepository::create_approval(&pool, tenant_b, approval).await,
            Err(AgentRunRepoError::NotFound(_))
        ));
        assert!(
            AgentRunRepository::get_pending_approval(&pool, tenant_b, run.id)
                .await
                .unwrap()
                .is_none()
        );
        assert!(matches!(
            AgentRunRepository::decide_approval(
                &pool,
                tenant_b,
                run.id,
                saved_approval.id,
                "rejected",
                None,
            )
            .await,
            Err(AgentRunRepoError::NotFound(_))
        ));

        let detail = AgentRunRepository::get_run_detail(&pool, tenant_a, run.id)
            .await
            .unwrap();
        assert_eq!(detail.run.state_json, state);
        assert_eq!(detail.steps.len(), 1);
        assert_eq!(detail.steps[0].title, saved_step.title);
        assert_eq!(detail.pending_approval.unwrap().id, saved_approval.id);
        AgentRunRepository::decide_approval(
            &pool,
            tenant_a,
            run.id,
            saved_approval.id,
            "approved",
            None,
        )
        .await
        .unwrap();
        assert!(matches!(
            AgentRunRepository::decide_approval(
                &pool,
                tenant_b,
                run.id,
                saved_approval.id,
                "rejected",
                None,
            )
            .await,
            Err(AgentRunRepoError::NotFound(_))
        ));
    }

    #[sqlx::test(migrations = "../../migrations")]
    async fn agent_run_repository_persists_checkpoints_steps_and_atomic_approvals(pool: PgPool) {
        let run = AgentRunRepository::create_run(
            &pool,
            NewAgentRun {
                tenant_id: crate::DEFAULT_TENANT_ID,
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
            crate::DEFAULT_TENANT_ID,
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
            crate::DEFAULT_TENANT_ID,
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
            crate::DEFAULT_TENANT_ID,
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

        let detail = AgentRunRepository::get_run_detail(&pool, crate::DEFAULT_TENANT_ID, run.id)
            .await
            .unwrap();
        assert_eq!(detail.steps.len(), 1);
        assert_eq!(detail.pending_approval.as_ref().unwrap().id, approval.id);

        // Approve once succeeds; second attempt is rejected as InvalidState
        let decided = AgentRunRepository::decide_approval(
            &pool,
            crate::DEFAULT_TENANT_ID,
            run.id,
            approval.id,
            "approved",
            Some("LGTM"),
        )
        .await
        .unwrap();
        assert_eq!(decided.status, "approved");
        assert!(decided.decided_at.is_some());

        let dup_err = AgentRunRepository::decide_approval(
            &pool,
            crate::DEFAULT_TENANT_ID,
            run.id,
            approval.id,
            "approved",
            None,
        )
        .await
        .unwrap_err();
        assert!(matches!(dup_err, AgentRunRepoError::InvalidState(_)));
    }
}
