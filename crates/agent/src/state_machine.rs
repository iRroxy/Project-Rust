use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;

/// Pending human-in-the-loop approval payload captured when an execution step targets a
/// high-risk (`RequiresApproval`) tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingApproval {
    pub approval_id: String,
    pub step_id: String,
    pub tool_name: String,
    pub arguments: Value,
    pub reason: String,
}

/// Terminal outcome of an individual step within a plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepExecutionStatus {
    Completed,
    Failed,
    Rejected,
}

/// Immutable audit record appended after each executed or rejected step.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepRecord {
    pub step_id: String,
    pub title: String,
    pub status: StepExecutionStatus,
    pub output: String,
    pub duration_ms: u64,
}

/// Deterministic, tagged state machine for Plan-and-Execute + Human-in-the-Loop agents.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum AgentState {
    Idle {
        goal: String,
    },
    Planning {
        goal: String,
        revision: usize,
    },
    Executing {
        goal: String,
        plan_id: String,
        current_step_id: String,
        completed_steps: Vec<StepRecord>,
        reflections_used: usize,
    },
    AwaitingApproval {
        goal: String,
        plan_id: String,
        pending: PendingApproval,
        completed_steps: Vec<StepRecord>,
        reflections_used: usize,
    },
    Reflecting {
        goal: String,
        plan_id: String,
        failed_step_id: String,
        failure_reason: String,
        completed_steps: Vec<StepRecord>,
        reflections_used: usize,
    },
    Completed {
        goal: String,
        answer: String,
        completed_steps: Vec<StepRecord>,
    },
    Failed {
        goal: String,
        reason: String,
        completed_steps: Vec<StepRecord>,
    },
    Cancelled {
        goal: String,
        reason: String,
        completed_steps: Vec<StepRecord>,
    },
}

impl AgentState {
    pub fn idle(goal: impl Into<String>) -> Self {
        Self::Idle { goal: goal.into() }
    }

    pub fn is_terminal(&self) -> bool {
        matches!(
            self,
            Self::Completed { .. } | Self::Failed { .. } | Self::Cancelled { .. }
        )
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::Idle { .. } => "idle",
            Self::Planning { .. } => "planning",
            Self::Executing { .. } => "executing",
            Self::AwaitingApproval { .. } => "awaiting_approval",
            Self::Reflecting { .. } => "reflecting",
            Self::Completed { .. } => "completed",
            Self::Failed { .. } => "failed",
            Self::Cancelled { .. } => "cancelled",
        }
    }

    pub fn goal(&self) -> &str {
        match self {
            Self::Idle { goal }
            | Self::Planning { goal, .. }
            | Self::Executing { goal, .. }
            | Self::AwaitingApproval { goal, .. }
            | Self::Reflecting { goal, .. }
            | Self::Completed { goal, .. }
            | Self::Failed { goal, .. }
            | Self::Cancelled { goal, .. } => goal,
        }
    }

    pub fn completed_steps(&self) -> &[StepRecord] {
        match self {
            Self::Idle { .. } | Self::Planning { .. } => &[],
            Self::Executing {
                completed_steps, ..
            }
            | Self::AwaitingApproval {
                completed_steps, ..
            }
            | Self::Reflecting {
                completed_steps, ..
            }
            | Self::Completed {
                completed_steps, ..
            }
            | Self::Failed {
                completed_steps, ..
            }
            | Self::Cancelled {
                completed_steps, ..
            } => completed_steps,
        }
    }
}

/// Inputs driving deterministic [`step`] transitions.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum AgentEvent {
    StartPlanning,
    PlanReady {
        plan_id: String,
        first_step_id: String,
    },
    PlanCompletedImmediately {
        answer: String,
    },
    RequestApproval(PendingApproval),
    Approve {
        approval_id: String,
    },
    Reject {
        approval_id: String,
        reason: String,
    },
    StepSucceeded {
        record: StepRecord,
        next_step_id: Option<String>,
        final_answer: Option<String>,
    },
    StepFailed {
        step_id: String,
        reason: String,
        max_reflections: usize,
    },
    ReflectionRevised {
        next_step_id: String,
    },
    ReflectionAborted {
        reason: String,
    },
    Cancel {
        reason: String,
    },
    Abort {
        reason: String,
    },
}

/// Declarative side-effect produced by a pure [`step`] transition.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "effect", rename_all = "snake_case")]
pub enum AgentEffect {
    None,
    GeneratePlan {
        goal: String,
        revision: usize,
    },
    ExecuteStep {
        step_id: String,
    },
    PauseForApproval(PendingApproval),
    ReflectOnFailure {
        failed_step_id: String,
        reason: String,
    },
    Finalize {
        answer: String,
    },
    Terminate {
        reason: String,
    },
}

/// Pure output pair `(next_state, effect)` returned by [`step`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentTransition {
    pub next_state: AgentState,
    pub effect: AgentEffect,
}

/// Compile-time and runtime transition guard errors.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum InvalidTransitionError {
    #[error("cannot apply event '{event}' in terminal state '{state}'")]
    TerminalState {
        state: &'static str,
        event: &'static str,
    },

    #[error("event '{event}' is not permitted in state '{state}'")]
    Disallowed {
        state: &'static str,
        event: &'static str,
    },

    #[error("approval_id mismatch: expected '{expected}', got '{actual}'")]
    MismatchedApprovalId { expected: String, actual: String },

    #[error("step_id mismatch: expected '{expected}', got '{actual}'")]
    MismatchedStepId { expected: String, actual: String },

    #[error(
        "step transition missing valid continuation (expected either next_step_id or final_answer)"
    )]
    MissingContinuation,
}

fn event_label(event: &AgentEvent) -> &'static str {
    match event {
        AgentEvent::StartPlanning => "start_planning",
        AgentEvent::PlanReady { .. } => "plan_ready",
        AgentEvent::PlanCompletedImmediately { .. } => "plan_completed_immediately",
        AgentEvent::RequestApproval(_) => "request_approval",
        AgentEvent::Approve { .. } => "approve",
        AgentEvent::Reject { .. } => "reject",
        AgentEvent::StepSucceeded { .. } => "step_succeeded",
        AgentEvent::StepFailed { .. } => "step_failed",
        AgentEvent::ReflectionRevised { .. } => "reflection_revised",
        AgentEvent::ReflectionAborted { .. } => "reflection_aborted",
        AgentEvent::Cancel { .. } => "cancel",
        AgentEvent::Abort { .. } => "abort",
    }
}

/// Pure deterministic state transition function `step(state, event) -> Result<AgentTransition, InvalidTransitionError>`.
///
/// Enforces that:
/// - Terminal states (`Completed`, `Failed`, `Cancelled`) reject every event.
/// - `AwaitingApproval` cannot advance to execution, completion, or failure without a matching
///   `Approve` (or terminate via `Reject`/`Cancel`/`Abort`).
/// - Step events must match the active `current_step_id`.
pub fn step(
    state: AgentState,
    event: AgentEvent,
) -> Result<AgentTransition, InvalidTransitionError> {
    let s_label = state.label();
    let e_label = event_label(&event);

    if state.is_terminal() {
        return Err(InvalidTransitionError::TerminalState {
            state: s_label,
            event: e_label,
        });
    }

    match (state, event) {
        // Universal non-terminal cancellation & abort handlers
        (state, AgentEvent::Cancel { reason }) => {
            let goal = state.goal().to_string();
            let completed_steps = state.completed_steps().to_vec();
            Ok(AgentTransition {
                next_state: AgentState::Cancelled {
                    goal,
                    reason: reason.clone(),
                    completed_steps,
                },
                effect: AgentEffect::Terminate { reason },
            })
        }
        (state, AgentEvent::Abort { reason }) => {
            let goal = state.goal().to_string();
            let completed_steps = state.completed_steps().to_vec();
            Ok(AgentTransition {
                next_state: AgentState::Failed {
                    goal,
                    reason: reason.clone(),
                    completed_steps,
                },
                effect: AgentEffect::Terminate { reason },
            })
        }

        // Idle -> Planning
        (AgentState::Idle { goal }, AgentEvent::StartPlanning) => {
            let effect = AgentEffect::GeneratePlan {
                goal: goal.clone(),
                revision: 0,
            };
            Ok(AgentTransition {
                next_state: AgentState::Planning { goal, revision: 0 },
                effect,
            })
        }

        // Planning -> Executing | Completed
        (
            AgentState::Planning { goal, .. },
            AgentEvent::PlanReady {
                plan_id,
                first_step_id,
            },
        ) => {
            if plan_id.trim().is_empty() || first_step_id.trim().is_empty() {
                return Err(InvalidTransitionError::MissingContinuation);
            }
            let effect = AgentEffect::ExecuteStep {
                step_id: first_step_id.clone(),
            };
            Ok(AgentTransition {
                next_state: AgentState::Executing {
                    goal,
                    plan_id,
                    current_step_id: first_step_id,
                    completed_steps: Vec::new(),
                    reflections_used: 0,
                },
                effect,
            })
        }
        (AgentState::Planning { goal, .. }, AgentEvent::PlanCompletedImmediately { answer }) => {
            Ok(AgentTransition {
                next_state: AgentState::Completed {
                    goal,
                    answer: answer.clone(),
                    completed_steps: Vec::new(),
                },
                effect: AgentEffect::Finalize { answer },
            })
        }

        // Executing -> AwaitingApproval | Executing (next step) | Completed | Reflecting | Failed
        (
            AgentState::Executing {
                goal,
                plan_id,
                current_step_id,
                completed_steps,
                reflections_used,
            },
            AgentEvent::RequestApproval(pending),
        ) => {
            if pending.step_id != current_step_id {
                return Err(InvalidTransitionError::MismatchedStepId {
                    expected: current_step_id,
                    actual: pending.step_id,
                });
            }
            let effect = AgentEffect::PauseForApproval(pending.clone());
            Ok(AgentTransition {
                next_state: AgentState::AwaitingApproval {
                    goal,
                    plan_id,
                    pending,
                    completed_steps,
                    reflections_used,
                },
                effect,
            })
        }
        (
            AgentState::Executing {
                goal,
                plan_id,
                current_step_id,
                mut completed_steps,
                reflections_used,
            },
            AgentEvent::StepSucceeded {
                record,
                next_step_id,
                final_answer,
            },
        ) => {
            if record.step_id != current_step_id {
                return Err(InvalidTransitionError::MismatchedStepId {
                    expected: current_step_id,
                    actual: record.step_id,
                });
            }
            completed_steps.push(record);
            match (next_step_id, final_answer) {
                (Some(next_id), None) if !next_id.trim().is_empty() => Ok(AgentTransition {
                    next_state: AgentState::Executing {
                        goal,
                        plan_id,
                        current_step_id: next_id.clone(),
                        completed_steps,
                        reflections_used,
                    },
                    effect: AgentEffect::ExecuteStep { step_id: next_id },
                }),
                (None, Some(answer)) => Ok(AgentTransition {
                    next_state: AgentState::Completed {
                        goal,
                        answer: answer.clone(),
                        completed_steps,
                    },
                    effect: AgentEffect::Finalize { answer },
                }),
                _ => Err(InvalidTransitionError::MissingContinuation),
            }
        }
        (
            AgentState::Executing {
                goal,
                plan_id,
                current_step_id,
                completed_steps,
                reflections_used,
            },
            AgentEvent::StepFailed {
                step_id,
                reason,
                max_reflections,
            },
        ) => {
            if step_id != current_step_id {
                return Err(InvalidTransitionError::MismatchedStepId {
                    expected: current_step_id,
                    actual: step_id,
                });
            }
            if reflections_used < max_reflections {
                let next_reflections = reflections_used + 1;
                Ok(AgentTransition {
                    next_state: AgentState::Reflecting {
                        goal,
                        plan_id,
                        failed_step_id: step_id.clone(),
                        failure_reason: reason.clone(),
                        completed_steps,
                        reflections_used: next_reflections,
                    },
                    effect: AgentEffect::ReflectOnFailure {
                        failed_step_id: step_id,
                        reason,
                    },
                })
            } else {
                Ok(AgentTransition {
                    next_state: AgentState::Failed {
                        goal,
                        reason: reason.clone(),
                        completed_steps,
                    },
                    effect: AgentEffect::Terminate { reason },
                })
            }
        }

        // AwaitingApproval -> Executing (on Approve) | Failed (on Reject)
        (
            AgentState::AwaitingApproval {
                goal,
                plan_id,
                pending,
                completed_steps,
                reflections_used,
            },
            AgentEvent::Approve { approval_id },
        ) => {
            if approval_id != pending.approval_id {
                return Err(InvalidTransitionError::MismatchedApprovalId {
                    expected: pending.approval_id,
                    actual: approval_id,
                });
            }
            let step_id = pending.step_id;
            Ok(AgentTransition {
                next_state: AgentState::Executing {
                    goal,
                    plan_id,
                    current_step_id: step_id.clone(),
                    completed_steps,
                    reflections_used,
                },
                effect: AgentEffect::ExecuteStep { step_id },
            })
        }
        (
            AgentState::AwaitingApproval {
                goal,
                pending,
                mut completed_steps,
                ..
            },
            AgentEvent::Reject {
                approval_id,
                reason,
            },
        ) => {
            if approval_id != pending.approval_id {
                return Err(InvalidTransitionError::MismatchedApprovalId {
                    expected: pending.approval_id,
                    actual: approval_id,
                });
            }
            completed_steps.push(StepRecord {
                step_id: pending.step_id,
                title: format!("Rejected tool {}", pending.tool_name),
                status: StepExecutionStatus::Rejected,
                output: reason.clone(),
                duration_ms: 0,
            });
            Ok(AgentTransition {
                next_state: AgentState::Failed {
                    goal,
                    reason: reason.clone(),
                    completed_steps,
                },
                effect: AgentEffect::Terminate { reason },
            })
        }

        // Reflecting -> Executing | Failed
        (
            AgentState::Reflecting {
                goal,
                plan_id,
                completed_steps,
                reflections_used,
                ..
            },
            AgentEvent::ReflectionRevised { next_step_id },
        ) => {
            if next_step_id.trim().is_empty() {
                return Err(InvalidTransitionError::MissingContinuation);
            }
            Ok(AgentTransition {
                next_state: AgentState::Executing {
                    goal,
                    plan_id,
                    current_step_id: next_step_id.clone(),
                    completed_steps,
                    reflections_used,
                },
                effect: AgentEffect::ExecuteStep {
                    step_id: next_step_id,
                },
            })
        }
        (
            AgentState::Reflecting {
                goal,
                completed_steps,
                ..
            },
            AgentEvent::ReflectionAborted { reason },
        ) => Ok(AgentTransition {
            next_state: AgentState::Failed {
                goal,
                reason: reason.clone(),
                completed_steps,
            },
            effect: AgentEffect::Terminate { reason },
        }),

        // Everything else is statically disallowed
        _ => Err(InvalidTransitionError::Disallowed {
            state: s_label,
            event: e_label,
        }),
    }
}

#[cfg(test)]
mod properties;

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn sample_pending() -> PendingApproval {
        PendingApproval {
            approval_id: "appr-1".to_string(),
            step_id: "step-2".to_string(),
            tool_name: "deploy_release".to_string(),
            arguments: json!({ "env": "staging" }),
            reason: "Mutates staging environment".to_string(),
        }
    }

    #[test]
    fn valid_lifecycle_paths_including_hitl_approval_and_reflection_succeed() {
        // 1. Happy path + HITL approval + completion
        let s0 = AgentState::idle("Deploy validated release");
        let t1 = step(s0, AgentEvent::StartPlanning).unwrap();
        assert_eq!(t1.next_state.label(), "planning");

        let t2 = step(
            t1.next_state,
            AgentEvent::PlanReady {
                plan_id: "plan-1".to_string(),
                first_step_id: "step-1".to_string(),
            },
        )
        .unwrap();
        assert_eq!(
            t2.effect,
            AgentEffect::ExecuteStep {
                step_id: "step-1".to_string()
            }
        );

        let t3 = step(
            t2.next_state,
            AgentEvent::StepSucceeded {
                record: StepRecord {
                    step_id: "step-1".to_string(),
                    title: "Run checks".to_string(),
                    status: StepExecutionStatus::Completed,
                    output: "All checks green".to_string(),
                    duration_ms: 15,
                },
                next_step_id: Some("step-2".to_string()),
                final_answer: None,
            },
        )
        .unwrap();

        let pending = sample_pending();
        let t4 = step(t3.next_state, AgentEvent::RequestApproval(pending.clone())).unwrap();
        assert_eq!(t4.next_state.label(), "awaiting_approval");
        assert_eq!(t4.effect, AgentEffect::PauseForApproval(pending));

        let t5 = step(
            t4.next_state,
            AgentEvent::Approve {
                approval_id: "appr-1".to_string(),
            },
        )
        .unwrap();
        assert_eq!(t5.next_state.label(), "executing");

        let t6 = step(
            t5.next_state,
            AgentEvent::StepSucceeded {
                record: StepRecord {
                    step_id: "step-2".to_string(),
                    title: "Deploy release".to_string(),
                    status: StepExecutionStatus::Completed,
                    output: "Deployed v0.3.0".to_string(),
                    duration_ms: 40,
                },
                next_step_id: None,
                final_answer: Some("Release deployed cleanly.".to_string()),
            },
        )
        .unwrap();
        assert!(t6.next_state.is_terminal());
        assert_eq!(t6.next_state.completed_steps().len(), 2);

        // 2. Reflection retry path
        let exec = AgentState::Executing {
            goal: "Inspect AST".to_string(),
            plan_id: "p2".to_string(),
            current_step_id: "s1".to_string(),
            completed_steps: Vec::new(),
            reflections_used: 0,
        };
        let r1 = step(
            exec,
            AgentEvent::StepFailed {
                step_id: "s1".to_string(),
                reason: "missing language".to_string(),
                max_reflections: 2,
            },
        )
        .unwrap();
        assert_eq!(r1.next_state.label(), "reflecting");

        let r2 = step(
            r1.next_state,
            AgentEvent::ReflectionRevised {
                next_step_id: "s1".to_string(),
            },
        )
        .unwrap();
        assert_eq!(r2.next_state.label(), "executing");
    }

    #[test]
    fn illegal_transitions_terminal_locks_and_id_mismatches_are_rejected() {
        // Cannot execute or succeed while awaiting approval
        let awaiting = AgentState::AwaitingApproval {
            goal: "Run risky action".to_string(),
            plan_id: "p1".to_string(),
            pending: sample_pending(),
            completed_steps: Vec::new(),
            reflections_used: 0,
        };
        let disallowed = step(
            awaiting.clone(),
            AgentEvent::StepSucceeded {
                record: StepRecord {
                    step_id: "step-2".to_string(),
                    title: "Bypass".to_string(),
                    status: StepExecutionStatus::Completed,
                    output: "bypass".to_string(),
                    duration_ms: 1,
                },
                next_step_id: None,
                final_answer: Some("oops".to_string()),
            },
        )
        .unwrap_err();
        assert!(matches!(
            disallowed,
            InvalidTransitionError::Disallowed { .. }
        ));

        // Mismatched approval_id rejected
        let wrong_appr = step(
            awaiting.clone(),
            AgentEvent::Approve {
                approval_id: "wrong-id".to_string(),
            },
        )
        .unwrap_err();
        assert!(matches!(
            wrong_appr,
            InvalidTransitionError::MismatchedApprovalId { .. }
        ));

        // Reject transitions cleanly to terminal Failed, then rejects all future events
        let rejected = step(
            awaiting,
            AgentEvent::Reject {
                approval_id: "appr-1".to_string(),
                reason: "Operator denied".to_string(),
            },
        )
        .unwrap();
        assert!(rejected.next_state.is_terminal());
        assert_eq!(
            rejected.next_state.completed_steps()[0].status,
            StepExecutionStatus::Rejected
        );

        let after_terminal = step(rejected.next_state, AgentEvent::StartPlanning).unwrap_err();
        assert!(matches!(
            after_terminal,
            InvalidTransitionError::TerminalState {
                state: "failed",
                event: "start_planning"
            }
        ));

        // Mismatched step_id rejected
        let executing = AgentState::Executing {
            goal: "Check".to_string(),
            plan_id: "p".to_string(),
            current_step_id: "s1".to_string(),
            completed_steps: Vec::new(),
            reflections_used: 0,
        };
        let bad_step = step(
            executing.clone(),
            AgentEvent::StepFailed {
                step_id: "s99".to_string(),
                reason: "wrong step".to_string(),
                max_reflections: 1,
            },
        )
        .unwrap_err();
        assert!(matches!(
            bad_step,
            InvalidTransitionError::MismatchedStepId { .. }
        ));

        // Exceeding max_reflections goes straight to Failed
        let failed = step(
            executing,
            AgentEvent::StepFailed {
                step_id: "s1".to_string(),
                reason: "no retries left".to_string(),
                max_reflections: 0,
            },
        )
        .unwrap();
        assert_eq!(failed.next_state.label(), "failed");
    }
}
