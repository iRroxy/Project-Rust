use crate::planner::{ExecutionPlan, PlanStep, PlannerError};
use crate::registry::ToolRegistry;
use crate::tool::ToolRiskLevel;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};
use thiserror::Error;
use tokio::sync::Semaphore;
use tokio::task::JoinSet;
use tracing::{Instrument, debug, warn};

/// Default maximum concurrent read-only sub-agent step executions.
pub const DEFAULT_PARALLEL_CONCURRENCY: usize = 4;

/// Default timeout per parallel step execution.
pub const DEFAULT_PARALLEL_STEP_TIMEOUT: Duration = Duration::from_secs(10);

/// Concurrency, timeout, and degradation policy for [`ParallelStepRunner`].
#[derive(Debug, Clone)]
pub struct ParallelRunnerConfig {
    pub max_concurrency: usize,
    pub step_timeout: Duration,
    pub allow_partial_degradation: bool,
}

impl Default for ParallelRunnerConfig {
    fn default() -> Self {
        Self {
            max_concurrency: DEFAULT_PARALLEL_CONCURRENCY,
            step_timeout: DEFAULT_PARALLEL_STEP_TIMEOUT,
            allow_partial_degradation: true,
        }
    }
}

impl ParallelRunnerConfig {
    pub fn with_max_concurrency(mut self, max_concurrency: usize) -> Self {
        self.max_concurrency = max_concurrency;
        self
    }

    pub fn with_step_timeout(mut self, step_timeout: Duration) -> Self {
        self.step_timeout = step_timeout;
        self
    }

    pub fn with_partial_degradation(mut self, allow: bool) -> Self {
        self.allow_partial_degradation = allow;
        self
    }
}

/// Errors returned by [`ParallelStepRunner`].
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum ParallelRunError {
    #[error("step '{step_id}' cannot run in parallel: {reason}")]
    NonReadOnlyStep { step_id: String, reason: String },

    #[error("step '{step_id}' does not specify a tool_name")]
    MissingToolName { step_id: String },

    #[error("step '{step_id}' references unknown tool '{tool_name}'")]
    UnknownTool { step_id: String, tool_name: String },

    #[error("parallel step '{step_id}' failed: {reason}")]
    StepFailed { step_id: String, reason: String },
}

/// Per-step execution result collected by [`ParallelStepRunner`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParallelStepResult {
    pub step_id: String,
    pub title: String,
    pub tool_name: String,
    pub outcome: Result<String, String>,
    pub duration_ms: u64,
}

/// Reduced wave output aggregating all concurrent sub-task results and merged context.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParallelWaveSummary {
    pub results: Vec<ParallelStepResult>,
    pub succeeded: usize,
    pub failed: usize,
    pub wall_clock_ms: u64,
    pub reduced_context: String,
}

/// Validate `plan` as a DAG and partition steps into parallel topological execution waves.
///
/// Steps within a wave have zero mutual dependencies and depend strictly on earlier waves.
pub fn partition_plan_waves(plan: &ExecutionPlan) -> Result<Vec<Vec<PlanStep>>, PlannerError> {
    let order = plan.validate()?;
    let idx_by_id: HashMap<&str, usize> = plan
        .steps
        .iter()
        .enumerate()
        .map(|(i, s)| (s.id.trim(), i))
        .collect();

    let mut depth = vec![0_usize; plan.steps.len()];
    let mut max_depth = 0_usize;

    for &idx in &order {
        let mut d = 0_usize;
        for dep in &plan.steps[idx].depends_on {
            if let Some(&dep_idx) = idx_by_id.get(dep.trim()) {
                d = d.max(depth[dep_idx] + 1);
            }
        }
        depth[idx] = d;
        max_depth = max_depth.max(d);
    }

    let mut waves = vec![Vec::new(); max_depth + 1];
    for (idx, s) in plan.steps.iter().enumerate() {
        waves[depth[idx]].push(s.clone());
    }
    Ok(waves)
}

/// Map-Reduce sub-agent runner executing independent read-only [`PlanStep`]s concurrently via
/// `tokio::task::JoinSet` bounded by a [`Semaphore`] and per-step timeout.
#[derive(Clone)]
pub struct ParallelStepRunner {
    registry: ToolRegistry,
    config: ParallelRunnerConfig,
}

impl ParallelStepRunner {
    pub fn new(registry: ToolRegistry, config: ParallelRunnerConfig) -> Self {
        Self { registry, config }
    }

    /// Execute `steps` concurrently if every step is strictly read-only and backed by a
    /// [`ToolRiskLevel::ReadOnly`] tool.
    pub async fn run_wave(
        &self,
        steps: &[PlanStep],
    ) -> Result<ParallelWaveSummary, ParallelRunError> {
        self.run_wave_with_results(steps, |_| {}).await
    }

    pub(crate) async fn run_wave_with_results(
        &self,
        steps: &[PlanStep],
        mut observe: impl FnMut(&ParallelStepResult),
    ) -> Result<ParallelWaveSummary, ParallelRunError> {
        if steps.is_empty() {
            return Ok(ParallelWaveSummary {
                results: Vec::new(),
                succeeded: 0,
                failed: 0,
                wall_clock_ms: 0,
                reduced_context: String::new(),
            });
        }

        // Pre-validate safety invariants before spawning any tasks.
        let mut validated = Vec::with_capacity(steps.len());
        for s in steps {
            if !s.read_only {
                return Err(ParallelRunError::NonReadOnlyStep {
                    step_id: s.id.clone(),
                    reason: "step marked read_only=false".to_string(),
                });
            }
            let Some(tool_name) = s
                .tool_name
                .as_deref()
                .map(str::trim)
                .filter(|n| !n.is_empty())
            else {
                return Err(ParallelRunError::MissingToolName {
                    step_id: s.id.clone(),
                });
            };
            let Some(tool) = self.registry.get(tool_name) else {
                return Err(ParallelRunError::UnknownTool {
                    step_id: s.id.clone(),
                    tool_name: tool_name.to_string(),
                });
            };
            if tool.spec().risk_level != ToolRiskLevel::ReadOnly {
                return Err(ParallelRunError::NonReadOnlyStep {
                    step_id: s.id.clone(),
                    reason: format!("tool '{tool_name}' requires approval"),
                });
            }
            validated.push((s.clone(), tool_name.to_string()));
        }

        let semaphore = Arc::new(Semaphore::new(self.config.max_concurrency.max(1)));
        let step_timeout = self.config.step_timeout;
        let registry = self.registry.clone();
        let wave_started = Instant::now();
        let parent_span = tracing::Span::current();
        let mut join_set = JoinSet::new();

        for (idx, (step_spec, tool_name)) in validated.into_iter().enumerate() {
            let sem = Arc::clone(&semaphore);
            let reg = registry.clone();
            let step_span = tracing::info_span!(
                parent: &parent_span,
                "agent.plan.step",
                agent.step.id = %step_spec.id,
                agent.step.tool = %tool_name,
                agent.step.read_only = step_spec.read_only,
                agent.step.parallel = true,
            );
            join_set.spawn(
                async move {
                    let _permit = sem
                        .acquire_owned()
                        .await
                        .expect("parallel runner semaphore should stay open");
                    let started = Instant::now();
                    let args = step_spec.tool_arguments();
                    let tool_span = tracing::info_span!(
                        "agent.tool.execute",
                        agent.tool.name = %tool_name,
                    );

                    let outcome = match tokio::time::timeout(
                        step_timeout,
                        reg.execute(&tool_name, args).instrument(tool_span),
                    )
                    .await
                    {
                        Ok(Ok(out)) => Ok(out.content),
                        Ok(Err(err)) => Err(err.to_string()),
                        Err(_) => Err(format!(
                            "step timed out after {} ms",
                            step_timeout.as_millis()
                        )),
                    };
                    let duration_ms = started.elapsed().as_millis() as u64;

                    (
                        idx,
                        ParallelStepResult {
                            step_id: step_spec.id,
                            title: step_spec.title,
                            tool_name,
                            outcome,
                            duration_ms,
                        },
                    )
                }
                .instrument(step_span),
            );
        }

        let mut slots: Vec<Option<ParallelStepResult>> = vec![None; steps.len()];
        while let Some(joined) = join_set.join_next().await {
            let (idx, res) = match joined {
                Ok(pair) => pair,
                Err(join_err) => {
                    join_set.abort_all();
                    return Err(ParallelRunError::StepFailed {
                        step_id: "unknown".to_string(),
                        reason: format!("parallel task panicked or cancelled: {join_err}"),
                    });
                }
            };

            if let Err(err_reason) = &res.outcome {
                if !self.config.allow_partial_degradation {
                    join_set.abort_all();
                    return Err(ParallelRunError::StepFailed {
                        step_id: res.step_id,
                        reason: err_reason.clone(),
                    });
                }
                warn!(
                    step_id = %res.step_id,
                    tool = %res.tool_name,
                    error = %err_reason,
                    "Parallel read-only step degraded cleanly"
                );
            }
            observe(&res);
            slots[idx] = Some(res);
        }

        let wall_clock_ms = wave_started.elapsed().as_millis() as u64;
        let results: Vec<ParallelStepResult> = slots.into_iter().flatten().collect();
        let succeeded = results.iter().filter(|r| r.outcome.is_ok()).count();
        let failed = results.len() - succeeded;

        let reduced_context = results
            .iter()
            .map(|r| match &r.outcome {
                Ok(text) => format!("[{} | {} | ok]\n{}", r.step_id, r.title, text),
                Err(err) => format!("[{} | {} | degraded]\nERROR: {}", r.step_id, r.title, err),
            })
            .collect::<Vec<_>>()
            .join("\n\n");

        debug!(
            steps = results.len(),
            succeeded, failed, wall_clock_ms, "Completed JoinSet parallel research wave"
        );

        Ok(ParallelWaveSummary {
            results,
            succeeded,
            failed,
            wall_clock_ms,
            reduced_context,
        })
    }
}
