use crate::parallel::{DEFAULT_PARALLEL_CONCURRENCY, ParallelRunnerConfig, ParallelStepRunner};
use crate::registry::ToolRegistry;
use crate::state_machine::{
    AgentEvent, AgentState, InvalidTransitionError, PendingApproval, StepExecutionStatus,
    StepRecord, step,
};
use crate::tool::ToolRiskLevel;
use ai_core::llm::ChatMessage;
use ai_core::{ModelProvider, ModelProviderExt, ModelSelection};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::time::Instant;
use thiserror::Error;
use tracing::{Instrument, debug, warn};

/// Maximum steps allowed in a single generated [`ExecutionPlan`].
pub const MAX_PLAN_STEPS: usize = 16;

/// Default maximum reflection retries allowed per plan execution.
pub const DEFAULT_MAX_REFLECTIONS: usize = 2;

fn default_read_only() -> bool {
    true
}

/// A single structured step inside an [`ExecutionPlan`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PlanStep {
    pub id: String,
    pub title: String,
    #[serde(default)]
    pub tool_name: Option<String>,
    #[serde(default)]
    pub arguments: Value,
    #[serde(default)]
    pub depends_on: Vec<String>,
    #[serde(default = "default_read_only")]
    pub read_only: bool,
    pub done_criteria: String,
}

impl PlanStep {
    pub(crate) fn tool_arguments(&self) -> Value {
        if self.arguments.is_null() {
            json!({})
        } else {
            self.arguments.clone()
        }
    }
}

/// Directed Acyclic Graph (DAG) plan produced via structured LLM output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ExecutionPlan {
    pub plan_id: String,
    pub goal: String,
    pub steps: Vec<PlanStep>,
}

impl ExecutionPlan {
    /// Validate non-empty identifiers, DAG dependency integrity, and compute deterministic
    /// topological execution order via Kahn's algorithm.
    pub fn validate(&self) -> Result<Vec<usize>, PlannerError> {
        if self.plan_id.trim().is_empty() {
            return Err(PlannerError::InvalidPlan(
                "plan_id cannot be empty".to_string(),
            ));
        }
        if self.steps.is_empty() {
            return Err(PlannerError::InvalidPlan(
                "execution plan must contain at least one step".to_string(),
            ));
        }
        if self.steps.len() > MAX_PLAN_STEPS {
            return Err(PlannerError::InvalidPlan(format!(
                "execution plan contains {} steps, exceeding limit of {MAX_PLAN_STEPS}",
                self.steps.len()
            )));
        }

        let mut index_by_id: HashMap<&str, usize> = HashMap::with_capacity(self.steps.len());
        for (idx, s) in self.steps.iter().enumerate() {
            let id = s.id.trim();
            if id.is_empty() {
                return Err(PlannerError::InvalidPlan(format!(
                    "step at index {idx} has an empty id"
                )));
            }
            if index_by_id.insert(id, idx).is_some() {
                return Err(PlannerError::InvalidPlan(format!(
                    "duplicate step id '{id}'"
                )));
            }
        }

        let n = self.steps.len();
        let mut indegree = vec![0_usize; n];
        let mut dependents: Vec<Vec<usize>> = vec![Vec::new(); n];

        for (idx, s) in self.steps.iter().enumerate() {
            let mut seen_deps: HashSet<usize> = HashSet::new();
            for dep_raw in &s.depends_on {
                let dep_id = dep_raw.trim();
                let &dep_idx = index_by_id.get(dep_id).ok_or_else(|| {
                    PlannerError::InvalidPlan(format!(
                        "step '{}' depends on unknown step '{dep_id}'",
                        s.id
                    ))
                })?;
                if dep_idx == idx {
                    return Err(PlannerError::InvalidPlan(format!(
                        "step '{}' cannot depend on itself",
                        s.id
                    )));
                }
                if seen_deps.insert(dep_idx) {
                    indegree[idx] += 1;
                    dependents[dep_idx].push(idx);
                }
            }
        }

        let mut queue: VecDeque<usize> = (0..n).filter(|&i| indegree[i] == 0).collect();
        let mut order = Vec::with_capacity(n);

        while let Some(u) = queue.pop_front() {
            order.push(u);
            for &v in &dependents[u] {
                indegree[v] -= 1;
                if indegree[v] == 0 {
                    queue.push_back(v);
                }
            }
        }

        if order.len() != n {
            return Err(PlannerError::InvalidPlan(
                "execution plan contains a cyclic dependency".to_string(),
            ));
        }

        Ok(order)
    }
}

/// Recovery strategy selected by the reflection prompt when a step fails.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ReflectionAction {
    RetryWithUpdatedArgs,
    SkipStep,
    Abort,
}

/// Structured reflection output guiding recovery after a step execution failure.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ReflectionDecision {
    pub action: ReflectionAction,
    pub rationale: String,
    #[serde(default)]
    pub updated_arguments: Option<Value>,
    #[serde(default)]
    pub fallback_summary: Option<String>,
}

/// Errors returned by [`PlanAndExecuteEngine`] or [`ExecutionPlan::validate`].
#[derive(Debug, Error)]
pub enum PlannerError {
    #[error("goal cannot be empty")]
    EmptyGoal,

    #[error("invalid execution plan: {0}")]
    InvalidPlan(String),

    #[error("LLM error during planning/reflection: {0}")]
    LlmError(String),

    #[error("state machine error: {0}")]
    StateMachine(#[from] InvalidTransitionError),
}

/// Configuration for [`PlanAndExecuteEngine`].
#[derive(Debug, Clone)]
pub struct PlanExecutionConfig {
    pub max_reflections: usize,
}

impl Default for PlanExecutionConfig {
    fn default() -> Self {
        Self {
            max_reflections: DEFAULT_MAX_REFLECTIONS,
        }
    }
}

impl PlanExecutionConfig {
    pub fn with_max_reflections(mut self, max_reflections: usize) -> Self {
        self.max_reflections = max_reflections;
        self
    }
}

/// Result returned after executing (or pausing for HITL approval of) an [`ExecutionPlan`].
#[derive(Debug, Clone, PartialEq)]
pub struct PlanExecutionOutcome {
    pub state: AgentState,
    pub plan: ExecutionPlan,
    pub answer: Option<String>,
    pub pending_approval: Option<PendingApproval>,
    pub reflections_used: usize,
}

#[derive(Debug)]
pub enum PlanProgress {
    PlanReady(ExecutionPlan),
    StepStarted { step_id: String, parallel: bool },
    StepCompleted(StepRecord),
}

/// Structured Plan-and-Execute + Reflection orchestrator backed by [`AgentState`].
#[derive(Clone)]
pub struct PlanAndExecuteEngine {
    provider: Arc<dyn ModelProvider>,
    registry: ToolRegistry,
    config: PlanExecutionConfig,
}

impl PlanAndExecuteEngine {
    pub fn new(
        provider: Arc<dyn ModelProvider>,
        registry: ToolRegistry,
        config: PlanExecutionConfig,
    ) -> Self {
        Self {
            provider,
            registry,
            config,
        }
    }

    /// Generate a validated [`ExecutionPlan`] for `goal` using structured output.
    pub async fn plan(
        &self,
        goal: &str,
        selection: ModelSelection<'_>,
    ) -> Result<ExecutionPlan, PlannerError> {
        let span = tracing::info_span!(
            "agent.plan",
            agent.plan.operation = "generate",
            agent.plan_id = tracing::field::Empty,
        );
        async move {
            let goal = goal.trim();
            if goal.is_empty() {
                return Err(PlannerError::EmptyGoal);
            }

            let tools_json = serde_json::to_string(&self.registry.openai_tools_json())
                .unwrap_or_else(|_| "[]".to_string());
            let prompt = format!(
                "Create a concise step-by-step ExecutionPlan DAG for the user goal below.\n\
                 Available tools:\n{tools_json}\n\nGoal:\n{goal}"
            );

            let plan: ExecutionPlan = self
                .provider
                .generate_structured(&prompt, selection)
                .await
                .map_err(|err| PlannerError::LlmError(err.to_string()))?;
            plan.validate()?;
            tracing::Span::current().record("agent.plan_id", plan.plan_id.as_str());
            Ok(plan)
        }
        .instrument(span)
        .await
    }

    /// Generate a plan and drive it through [`step`] with bounded reflection retries
    /// and pre-execution risk gating for `ToolRiskLevel::RequiresApproval` tools.
    pub async fn run(
        &self,
        goal: &str,
        selection: ModelSelection<'_>,
    ) -> Result<PlanExecutionOutcome, PlannerError> {
        self.run_with_progress(goal, selection, |_| {}).await
    }

    pub async fn run_with_progress(
        &self,
        goal: &str,
        selection: ModelSelection<'_>,
        mut observe: impl FnMut(PlanProgress),
    ) -> Result<PlanExecutionOutcome, PlannerError> {
        let goal = goal.trim();
        if goal.is_empty() {
            return Err(PlannerError::EmptyGoal);
        }

        let mut state = step(AgentState::idle(goal), AgentEvent::StartPlanning)?.next_state;
        let plan = self.plan(goal, selection).await?;
        let order = plan.validate()?;
        let first_step_id = plan.steps[order[0]].id.clone();

        state = step(
            state,
            AgentEvent::PlanReady {
                plan_id: plan.plan_id.clone(),
                first_step_id,
            },
        )?
        .next_state;

        observe(PlanProgress::PlanReady(plan.clone()));
        self.execute_from_cursor(goal, state, plan, &order, 0, false, selection, &mut observe)
            .await
    }

    /// Resume a paused [`AgentState::AwaitingApproval`] plan execution after an operator approves
    /// `approval_id`, executing the approved step once and continuing through remaining steps.
    pub async fn resume_after_approval(
        &self,
        state: AgentState,
        plan: ExecutionPlan,
        approval_id: &str,
        selection: ModelSelection<'_>,
    ) -> Result<PlanExecutionOutcome, PlannerError> {
        self.resume_after_approval_with_progress(state, plan, approval_id, selection, |_| {})
            .await
    }

    pub async fn resume_after_approval_with_progress(
        &self,
        state: AgentState,
        plan: ExecutionPlan,
        approval_id: &str,
        selection: ModelSelection<'_>,
        mut observe: impl FnMut(PlanProgress),
    ) -> Result<PlanExecutionOutcome, PlannerError> {
        let goal = state.goal().to_string();
        let next_state = step(
            state,
            AgentEvent::Approve {
                approval_id: approval_id.to_string(),
            },
        )?
        .next_state;

        let approved_step_id = match &next_state {
            AgentState::Executing {
                current_step_id, ..
            } => current_step_id.clone(),
            other => {
                return Err(PlannerError::InvalidPlan(format!(
                    "expected executing state after approval, got '{}'",
                    other.label()
                )));
            }
        };

        let order = plan.validate()?;
        let cursor = order
            .iter()
            .position(|&idx| plan.steps[idx].id == approved_step_id)
            .ok_or_else(|| {
                PlannerError::InvalidPlan(format!(
                    "approved step '{approved_step_id}' not found in execution plan"
                ))
            })?;

        self.execute_from_cursor(
            &goal,
            next_state,
            plan,
            &order,
            cursor,
            true,
            selection,
            &mut observe,
        )
        .await
    }

    /// Terminate a paused [`AgentState::AwaitingApproval`] plan execution after an operator rejects
    /// `approval_id`, without executing the gated tool.
    pub fn reject_pending_approval(
        &self,
        state: AgentState,
        plan: ExecutionPlan,
        approval_id: &str,
        reason: &str,
    ) -> Result<PlanExecutionOutcome, PlannerError> {
        let reason_trimmed = reason.trim();
        let final_reason = if reason_trimmed.is_empty() {
            "Rejected by operator".to_string()
        } else {
            reason_trimmed.to_string()
        };
        let reflections_used = match &state {
            AgentState::AwaitingApproval {
                reflections_used, ..
            } => *reflections_used,
            _ => 0,
        };

        let next_state = step(
            state,
            AgentEvent::Reject {
                approval_id: approval_id.to_string(),
                reason: final_reason,
            },
        )?
        .next_state;

        Ok(PlanExecutionOutcome {
            state: next_state,
            plan,
            answer: None,
            pending_approval: None,
            reflections_used,
        })
    }

    #[allow(clippy::too_many_arguments)]
    async fn execute_from_cursor(
        &self,
        goal: &str,
        mut state: AgentState,
        mut plan: ExecutionPlan,
        order: &[usize],
        mut cursor: usize,
        mut skip_approval_for_cursor: bool,
        selection: ModelSelection<'_>,
        observe: &mut impl FnMut(PlanProgress),
    ) -> Result<PlanExecutionOutcome, PlannerError> {
        let plan_span = tracing::info_span!(
            "agent.plan",
            agent.plan.operation = "execute",
            agent.plan_id = %plan.plan_id,
            agent.plan.steps = order.len(),
        );
        async move {
            let mut prefetched = VecDeque::<crate::ParallelStepResult>::new();
            let mut retrying = false;
            while cursor < order.len() {
                let step_idx = order[cursor];
                let step_spec = plan.steps[step_idx].clone();

                // Pre-execution HITL gate for high-risk tools (skipped only for the explicitly approved step)
                if !skip_approval_for_cursor
                    && let Some(tool_name) = step_spec.tool_name.as_deref()
                    && let Some(tool) = self.registry.get(tool_name)
                    && tool.spec().risk_level == ToolRiskLevel::RequiresApproval
                {
                    let reflections_used = match &state {
                        AgentState::Executing {
                            reflections_used, ..
                        } => *reflections_used,
                        _ => 0,
                    };
                    let pending = PendingApproval {
                        approval_id: format!(
                            "appr-{}-{}-{reflections_used}",
                            plan.plan_id, step_spec.id
                        ),
                        step_id: step_spec.id.clone(),
                        tool_name: tool_name.to_string(),
                        arguments: step_spec.tool_arguments(),
                        reason: format!("Tool '{tool_name}' requires human approval before execution"),
                    };
                    state = step(state, AgentEvent::RequestApproval(pending.clone()))?.next_state;
                    return Ok(PlanExecutionOutcome {
                        state,
                        plan,
                        answer: None,
                        pending_approval: Some(pending),
                        reflections_used,
                    });
                }

                if prefetched.is_empty() && !retrying && !skip_approval_for_cursor {
                    let wave = self.ready_tool_wave(&plan, order, cursor);
                    if wave.len() > 1 {
                        for member in &wave {
                            observe(PlanProgress::StepStarted {
                                step_id: member.id.clone(),
                                parallel: true,
                            });
                        }
                        let runner = ParallelStepRunner::new(
                            self.registry.clone(),
                            ParallelRunnerConfig::default(),
                        );
                        let summary = runner
                            .run_wave_with_results(&wave, |result| {
                                if let Ok(output) = &result.outcome {
                                    observe(PlanProgress::StepCompleted(StepRecord {
                                        step_id: result.step_id.clone(),
                                        title: result.title.clone(),
                                        status: StepExecutionStatus::Completed,
                                        output: output.clone(),
                                        duration_ms: result.duration_ms,
                                    }));
                                }
                            })
                            .await
                            .map_err(|err| PlannerError::InvalidPlan(err.to_string()))?;
                        prefetched = summary.results.into();
                    }
                }

                let from_wave = prefetched
                    .front()
                    .is_some_and(|result| result.step_id == step_spec.id);
                let (exec_outcome, duration_ms) = if from_wave {
                    let result = prefetched.pop_front().expect("matching step result");
                    (result.outcome, result.duration_ms)
                } else {
                    observe(PlanProgress::StepStarted {
                        step_id: step_spec.id.clone(),
                        parallel: false,
                    });
                    let step_span = tracing::info_span!(
                        "agent.plan.step",
                        agent.plan_id = %plan.plan_id,
                        agent.step.id = %step_spec.id,
                        agent.step.tool = step_spec.tool_name.as_deref().unwrap_or("reasoning"),
                        agent.step.read_only = step_spec.read_only,
                    );
                    let started = Instant::now();
                    let result = self
                        .execute_plan_step(&step_spec, selection)
                        .instrument(step_span)
                        .await;
                    (result, started.elapsed().as_millis() as u64)
                };

                // Approval covers a single attempt with the reviewed arguments.
                skip_approval_for_cursor = false;
                match exec_outcome {
                    Ok(output) => {
                        let record = StepRecord {
                            step_id: step_spec.id.clone(),
                            title: step_spec.title.clone(),
                            status: StepExecutionStatus::Completed,
                            output,
                            duration_ms,
                        };
                        if !from_wave {
                            observe(PlanProgress::StepCompleted(record.clone()));
                        }
                        let next_step_id = order.get(cursor + 1).map(|&i| plan.steps[i].id.clone());
                        let final_answer = if next_step_id.is_none() {
                            Some(
                                self.synthesize_answer(
                                    goal,
                                    state.completed_steps(),
                                    &record,
                                    selection,
                                )
                                .await?,
                            )
                        } else {
                            None
                        };

                        state = step(
                            state,
                            AgentEvent::StepSucceeded {
                                record,
                                next_step_id,
                                final_answer,
                            },
                        )?
                        .next_state;
                        cursor += 1;
                        retrying = false;
                    }
                    Err(err_msg) => {
                        retrying = true;
                        debug!(step_id = %step_spec.id, error = %err_msg, "Plan step execution failed");
                        state = step(
                            state,
                            AgentEvent::StepFailed {
                                step_id: step_spec.id.clone(),
                                reason: err_msg.clone(),
                                max_reflections: self.config.max_reflections,
                            },
                        )?
                        .next_state;

                        match &state {
                            AgentState::Failed { .. } => {
                                observe(PlanProgress::StepCompleted(StepRecord {
                                    step_id: step_spec.id.clone(),
                                    title: step_spec.title.clone(),
                                    status: StepExecutionStatus::Failed,
                                    output: err_msg,
                                    duration_ms,
                                }));
                                return Ok(PlanExecutionOutcome {
                                    state,
                                    plan,
                                    answer: None,
                                    pending_approval: None,
                                    reflections_used: self.config.max_reflections,
                                });
                            }
                            AgentState::Reflecting {
                                reflections_used, ..
                            } => {
                                let used_so_far = *reflections_used;
                                let decision = self
                                    .reflect_on_failure(goal, &step_spec, &err_msg, selection)
                                    .await?;
                                match decision.action {
                                    ReflectionAction::RetryWithUpdatedArgs => {
                                        if let Some(updated_args) = decision.updated_arguments {
                                            plan.steps[step_idx].arguments = updated_args;
                                        }
                                        state = step(
                                            state,
                                            AgentEvent::ReflectionRevised {
                                                next_step_id: step_spec.id.clone(),
                                            },
                                        )?
                                        .next_state;
                                    }
                                    ReflectionAction::SkipStep => {
                                        let fallback_out =
                                            decision.fallback_summary.unwrap_or_else(|| {
                                                format!("Skipped after failure: {err_msg}")
                                            });
                                        state = step(
                                            state,
                                            AgentEvent::ReflectionRevised {
                                                next_step_id: step_spec.id.clone(),
                                            },
                                        )?
                                        .next_state;
                                        let record = StepRecord {
                                            step_id: step_spec.id.clone(),
                                            title: step_spec.title.clone(),
                                            status: StepExecutionStatus::Failed,
                                            output: fallback_out,
                                            duration_ms,
                                        };
                                        observe(PlanProgress::StepCompleted(record.clone()));
                                        let next_step_id =
                                            order.get(cursor + 1).map(|&i| plan.steps[i].id.clone());
                                        let final_answer = if next_step_id.is_none() {
                                            Some(
                                                self.synthesize_answer(
                                                    goal,
                                                    state.completed_steps(),
                                                    &record,
                                                    selection,
                                                )
                                                .await?,
                                            )
                                        } else {
                                            None
                                        };
                                        state = step(
                                            state,
                                            AgentEvent::StepSucceeded {
                                                record,
                                                next_step_id,
                                                final_answer,
                                            },
                                        )?
                                        .next_state;
                                        cursor += 1;
                                        retrying = false;
                                    }
                                    ReflectionAction::Abort => {
                                        observe(PlanProgress::StepCompleted(StepRecord {
                                            step_id: step_spec.id.clone(),
                                            title: step_spec.title.clone(),
                                            status: StepExecutionStatus::Failed,
                                            output: err_msg,
                                            duration_ms,
                                        }));
                                        warn!(
                                            step_id = %step_spec.id,
                                            rationale = %decision.rationale,
                                            "Reflection aborted plan execution"
                                        );
                                        state = step(
                                            state,
                                            AgentEvent::ReflectionAborted {
                                                reason: decision.rationale,
                                            },
                                        )?
                                        .next_state;
                                        return Ok(PlanExecutionOutcome {
                                            state,
                                            plan,
                                            answer: None,
                                            pending_approval: None,
                                            reflections_used: used_so_far,
                                        });
                                    }
                                }
                            }
                            other => {
                                return Err(PlannerError::InvalidPlan(format!(
                                    "unexpected state '{}' after StepFailed",
                                    other.label()
                                )));
                            }
                        }
                    }
                }
            }

            let (answer, reflections_used) = match &state {
                AgentState::Completed { answer, .. } => (Some(answer.clone()), 0),
                _ => (None, 0),
            };

            Ok(PlanExecutionOutcome {
                state,
                plan,
                answer,
                pending_approval: None,
                reflections_used,
            })
        }
        .instrument(plan_span)
        .await
    }

    fn ready_tool_wave(
        &self,
        plan: &ExecutionPlan,
        order: &[usize],
        cursor: usize,
    ) -> Vec<PlanStep> {
        let finished = &order[..cursor];
        order[cursor..]
            .iter()
            .map(|&index| &plan.steps[index])
            .take(DEFAULT_PARALLEL_CONCURRENCY)
            .take_while(|candidate| {
                candidate.read_only
                    && candidate
                        .tool_name
                        .as_deref()
                        .and_then(|name| self.registry.get(name))
                        .is_some_and(|tool| tool.spec().risk_level == ToolRiskLevel::ReadOnly)
                    && candidate.depends_on.iter().all(|dependency| {
                        finished
                            .iter()
                            .any(|&index| plan.steps[index].id.trim() == dependency.trim())
                    })
            })
            .cloned()
            .collect()
    }

    async fn execute_plan_step(
        &self,
        step_spec: &PlanStep,
        selection: ModelSelection<'_>,
    ) -> Result<String, String> {
        if let Some(tool_name) = step_spec.tool_name.as_deref() {
            let tool_span = tracing::info_span!(
                "agent.tool.execute",
                agent.tool.name = %tool_name,
            );
            self.registry
                .execute(tool_name, step_spec.tool_arguments())
                .instrument(tool_span)
                .await
                .map(|out| out.content)
                .map_err(|err| err.to_string())
        } else {
            let prompt = format!(
                "Execute reasoning step '{}' ({}):\nDone criteria: {}",
                step_spec.title, step_spec.id, step_spec.done_criteria
            );
            let msg = ChatMessage {
                role: "user",
                content: &prompt,
            };
            self.provider
                .chat_completion(&[msg], selection)
                .await
                .map_err(|err| err.to_string())
        }
    }

    async fn reflect_on_failure(
        &self,
        goal: &str,
        failed_step: &PlanStep,
        error: &str,
        selection: ModelSelection<'_>,
    ) -> Result<ReflectionDecision, PlannerError> {
        let prompt = format!(
            "Goal: {goal}\nFailed step '{}' ({}):\nTool: {:?}\nArguments: {}\nError: {error}\n\
             Decide whether to retry_with_updated_args, skip_step, or abort.",
            failed_step.title, failed_step.id, failed_step.tool_name, failed_step.arguments
        );
        self.provider
            .generate_structured(&prompt, selection)
            .await
            .map_err(|err| PlannerError::LlmError(err.to_string()))
    }

    async fn synthesize_answer(
        &self,
        goal: &str,
        prior_steps: &[StepRecord],
        last_step: &StepRecord,
        selection: ModelSelection<'_>,
    ) -> Result<String, PlannerError> {
        let mut trace_lines = Vec::with_capacity(prior_steps.len() + 1);
        for rec in prior_steps.iter().chain(std::iter::once(last_step)) {
            trace_lines.push(format!("[{}] {}: {}", rec.step_id, rec.title, rec.output));
        }
        let prompt = format!(
            "Goal: {goal}\n\nCompleted execution steps:\n{}\n\nProvide the concise final answer.",
            trace_lines.join("\n")
        );
        let msg = ChatMessage {
            role: "user",
            content: &prompt,
        };
        self.provider
            .chat_completion(&[msg], selection)
            .await
            .map_err(|err| PlannerError::LlmError(err.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builtins::register_builtin_knowledge_tools;
    use crate::tool::ToolOutput;
    use ai_core::provider::{BoxFuture, ModelSelectionError, TokenStream};
    use std::collections::VecDeque;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, Ordering};

    struct ScriptedPlannerLlm {
        structured_replies: Mutex<VecDeque<Value>>,
        chat_replies: Mutex<VecDeque<String>>,
    }

    impl ScriptedPlannerLlm {
        fn new(structured: Vec<Value>, chats: Vec<&str>) -> Arc<Self> {
            Arc::new(Self {
                structured_replies: Mutex::new(VecDeque::from(structured)),
                chat_replies: Mutex::new(chats.into_iter().map(str::to_string).collect()),
            })
        }
    }

    impl ModelProvider for ScriptedPlannerLlm {
        fn resolve_model(
            &self,
            _selection: ModelSelection<'_>,
        ) -> Result<String, ModelSelectionError> {
            Ok("scripted-planner".to_string())
        }

        fn chat_completion<'a>(
            &'a self,
            _messages: &'a [ChatMessage<'a>],
            _selection: ModelSelection<'a>,
        ) -> BoxFuture<'a, anyhow::Result<String>> {
            Box::pin(async move {
                self.chat_replies
                    .lock()
                    .unwrap()
                    .pop_front()
                    .ok_or_else(|| anyhow::anyhow!("no chat reply left"))
            })
        }

        fn chat_stream<'a>(
            &'a self,
            _messages: &'a [ChatMessage<'a>],
            _selection: ModelSelection<'a>,
        ) -> BoxFuture<'a, anyhow::Result<TokenStream>> {
            Box::pin(async { anyhow::bail!("unused") })
        }

        fn structured_completion<'a>(
            &'a self,
            _prompt: &'a str,
            _schema: &'a Value,
            _selection: ModelSelection<'a>,
        ) -> BoxFuture<'a, anyhow::Result<Value>> {
            Box::pin(async move {
                self.structured_replies
                    .lock()
                    .unwrap()
                    .pop_front()
                    .ok_or_else(|| anyhow::anyhow!("no structured reply left"))
            })
        }
    }

    #[test]
    fn validate_rejects_duplicate_unknown_and_cyclic_steps() {
        let dup = ExecutionPlan {
            plan_id: "p1".to_string(),
            goal: "g".to_string(),
            steps: vec![
                PlanStep {
                    id: "s1".to_string(),
                    title: "A".to_string(),
                    tool_name: None,
                    arguments: json!({}),
                    depends_on: vec![],
                    read_only: true,
                    done_criteria: "ok".to_string(),
                },
                PlanStep {
                    id: "s1".to_string(),
                    title: "B".to_string(),
                    tool_name: None,
                    arguments: json!({}),
                    depends_on: vec![],
                    read_only: true,
                    done_criteria: "ok".to_string(),
                },
            ],
        };
        assert!(dup.validate().is_err());

        let unknown_dep = ExecutionPlan {
            plan_id: "p2".to_string(),
            goal: "g".to_string(),
            steps: vec![PlanStep {
                id: "s1".to_string(),
                title: "A".to_string(),
                tool_name: None,
                arguments: json!({}),
                depends_on: vec!["missing".to_string()],
                read_only: true,
                done_criteria: "ok".to_string(),
            }],
        };
        assert!(unknown_dep.validate().is_err());

        let cyclic = ExecutionPlan {
            plan_id: "p3".to_string(),
            goal: "g".to_string(),
            steps: vec![
                PlanStep {
                    id: "a".to_string(),
                    title: "A".to_string(),
                    tool_name: None,
                    arguments: json!({}),
                    depends_on: vec!["b".to_string()],
                    read_only: true,
                    done_criteria: "ok".to_string(),
                },
                PlanStep {
                    id: "b".to_string(),
                    title: "B".to_string(),
                    tool_name: None,
                    arguments: json!({}),
                    depends_on: vec!["a".to_string()],
                    read_only: true,
                    done_criteria: "ok".to_string(),
                },
            ],
        };
        assert!(cyclic.validate().is_err());
    }

    #[tokio::test]
    async fn executes_multistep_plan_to_completion() {
        let mut registry = ToolRegistry::new();
        register_builtin_knowledge_tools(&mut registry, None, None).unwrap();

        let plan_json = json!({
            "result": {
                "plan_id": "plan-1",
                "goal": "Analyze Rust symbol",
                "steps": [
                    {
                        "id": "s1",
                        "title": "Parse AST",
                        "tool_name": "parse_code_symbols",
                        "arguments": { "source": "pub fn plan_ok() {}", "language": "rust" },
                        "depends_on": [],
                        "read_only": true,
                        "done_criteria": "AST symbols extracted"
                    },
                    {
                        "id": "s2",
                        "title": "Draft observation",
                        "tool_name": null,
                        "arguments": {},
                        "depends_on": ["s1"],
                        "read_only": true,
                        "done_criteria": "Observation complete"
                    }
                ]
            }
        });

        let llm = ScriptedPlannerLlm::new(
            vec![plan_json],
            vec!["Step 2 noted `plan_ok`.", "Final answer: found `plan_ok`."],
        );
        let engine = PlanAndExecuteEngine::new(llm, registry, PlanExecutionConfig::default());
        let out = engine
            .run("Analyze Rust symbol", ModelSelection::Default)
            .await
            .unwrap();

        assert_eq!(out.state.label(), "completed");
        assert_eq!(out.state.completed_steps().len(), 2);
        assert!(out.state.completed_steps()[0].output.contains("plan_ok"));
        assert_eq!(
            out.answer.as_deref(),
            Some("Final answer: found `plan_ok`.")
        );
    }

    #[tokio::test]
    async fn reflection_retry_recovers_from_tool_argument_failure() {
        let mut registry = ToolRegistry::new();
        register_builtin_knowledge_tools(&mut registry, None, None).unwrap();

        let plan_json = json!({
            "result": {
                "plan_id": "plan-reflect",
                "goal": "Recover invalid AST call",
                "steps": [
                    {
                        "id": "s1",
                        "title": "Parse AST (initially missing source)",
                        "tool_name": "parse_code_symbols",
                        "arguments": { "language": "rust" },
                        "depends_on": [],
                        "read_only": true,
                        "done_criteria": "Extract AST"
                    }
                ]
            }
        });
        let reflection_json = json!({
            "result": {
                "action": "retry_with_updated_args",
                "rationale": "Missing required `source` field",
                "updated_arguments": {
                    "source": "pub struct Recovered;",
                    "language": "rust"
                },
                "fallback_summary": null
            }
        });

        let llm = ScriptedPlannerLlm::new(
            vec![plan_json, reflection_json],
            vec!["Recovered and extracted `Recovered`."],
        );
        let engine = PlanAndExecuteEngine::new(llm, registry, PlanExecutionConfig::default());
        let out = engine
            .run("Recover invalid AST call", ModelSelection::Default)
            .await
            .unwrap();

        assert_eq!(out.state.label(), "completed");
        assert!(out.state.completed_steps()[0].output.contains("Recovered"));
    }

    #[derive(Debug, Deserialize, JsonSchema)]
    #[serde(deny_unknown_fields)]
    struct DeployArgs {
        target: String,
    }

    #[tokio::test]
    async fn approved_tool_retry_requests_fresh_approval_for_revised_arguments() {
        use crate::tool::ToolExecutionError;

        let calls = Arc::new(Mutex::new(Vec::new()));
        let observed_calls = Arc::clone(&calls);
        let mut registry = ToolRegistry::new();
        registry
            .register_typed(
                "deploy_env",
                "Simulate a change",
                ToolRiskLevel::RequiresApproval,
                move |args: DeployArgs| {
                    let calls = Arc::clone(&observed_calls);
                    async move {
                        calls.lock().unwrap().push(args.target.clone());
                        if args.target == "initial" {
                            return Err(ToolExecutionError::Recoverable(
                                "choose another target".to_string(),
                            ));
                        }
                        Ok(ToolOutput::text(args.target))
                    }
                },
            )
            .unwrap();
        let plan = json!({"result": {
            "plan_id": "approved-retry", "goal": "Simulate a change",
            "steps": [{"id": "s1", "title": "Simulate", "tool_name": "deploy_env",
                "arguments": {"target": "initial"}, "done_criteria": "Finished"}]
        }});
        let reflection = json!({"result": {
            "action": "retry_with_updated_args", "rationale": "Use a second test target",
            "updated_arguments": {"target": "revised"}
        }});
        let engine = PlanAndExecuteEngine::new(
            ScriptedPlannerLlm::new(vec![plan, reflection], vec!["Finished."]),
            registry,
            PlanExecutionConfig::default(),
        );
        let initial = engine
            .run("Simulate a change", ModelSelection::Default)
            .await
            .unwrap();
        let first_id = initial.pending_approval.unwrap().approval_id;
        let paused = engine
            .resume_after_approval(
                initial.state,
                initial.plan,
                &first_id,
                ModelSelection::Default,
            )
            .await
            .unwrap();
        let second = paused.pending_approval.unwrap();
        assert_eq!(second.arguments, json!({"target": "revised"}));
        assert_ne!(second.approval_id, first_id);
        assert_eq!(*calls.lock().unwrap(), ["initial"]);
        assert!(
            engine
                .resume_after_approval(
                    paused.state.clone(),
                    paused.plan.clone(),
                    &first_id,
                    ModelSelection::Default
                )
                .await
                .is_err()
        );
        let finished = engine
            .resume_after_approval(
                paused.state,
                paused.plan,
                &second.approval_id,
                ModelSelection::Default,
            )
            .await
            .unwrap();
        assert_eq!(finished.state.label(), "completed");
        assert_eq!(*calls.lock().unwrap(), ["initial", "revised"]);
    }

    #[tokio::test]
    async fn requires_approval_tool_pauses_in_awaiting_approval_without_executing() {
        let executed = Arc::new(AtomicBool::new(false));
        let executed_clone = Arc::clone(&executed);
        let mut registry = ToolRegistry::new();
        registry
            .register_typed(
                "deploy_env",
                "Deploy build to environment",
                ToolRiskLevel::RequiresApproval,
                move |args: DeployArgs| {
                    let executed_clone = Arc::clone(&executed_clone);
                    async move {
                        executed_clone.store(true, Ordering::SeqCst);
                        Ok(ToolOutput::text(args.target))
                    }
                },
            )
            .unwrap();

        let plan_json = json!({
            "result": {
                "plan_id": "plan-hitl",
                "goal": "Deploy staging",
                "steps": [
                    {
                        "id": "s1",
                        "title": "Deploy staging",
                        "tool_name": "deploy_env",
                        "arguments": { "target": "staging" },
                        "depends_on": [],
                        "read_only": false,
                        "done_criteria": "Staging updated"
                    }
                ]
            }
        });

        let llm = ScriptedPlannerLlm::new(vec![plan_json], vec![]);
        let engine = PlanAndExecuteEngine::new(llm, registry, PlanExecutionConfig::default());
        let out = engine
            .run("Deploy staging", ModelSelection::Default)
            .await
            .unwrap();

        assert_eq!(out.state.label(), "awaiting_approval");
        assert!(!executed.load(Ordering::SeqCst));
        let pending = out.pending_approval.expect("pending approval payload");
        assert_eq!(pending.tool_name, "deploy_env");
        assert_eq!(pending.step_id, "s1");

        // Rejection path does not execute the tool and reaches Failed
        let rejected = engine
            .reject_pending_approval(
                out.state.clone(),
                out.plan.clone(),
                &pending.approval_id,
                "Not now",
            )
            .unwrap();
        assert_eq!(rejected.state.label(), "failed");
        assert!(!executed.load(Ordering::SeqCst));

        // Approval path executes the gated tool once and reaches Completed
        let llm_resume = ScriptedPlannerLlm::new(vec![], vec!["Staging deployment finished."]);
        let resume_engine = PlanAndExecuteEngine::new(
            llm_resume,
            engine.registry.clone(),
            PlanExecutionConfig::default(),
        );
        let resumed = resume_engine
            .resume_after_approval(
                out.state,
                out.plan,
                &pending.approval_id,
                ModelSelection::Default,
            )
            .await
            .unwrap();
        assert!(executed.load(Ordering::SeqCst));
        assert_eq!(resumed.state.label(), "completed");
        assert_eq!(
            resumed.answer.as_deref(),
            Some("Staging deployment finished.")
        );
    }
}
