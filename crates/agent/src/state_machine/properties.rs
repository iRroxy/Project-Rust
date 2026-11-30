use super::*;
use rand::{Rng, SeedableRng, rngs::StdRng};
use std::collections::HashSet;

fn random_event(state: &AgentState, rng: &mut StdRng, index: usize) -> AgentEvent {
    let step_id = match state {
        AgentState::Executing {
            current_step_id, ..
        } => current_step_id.as_str(),
        AgentState::AwaitingApproval { pending, .. } => pending.step_id.as_str(),
        _ => "step-0",
    };
    let approval_id = match state {
        AgentState::AwaitingApproval { pending, .. } => pending.approval_id.as_str(),
        _ => "approval-0",
    };
    let kind = if rng.gen_bool(0.6) {
        match state {
            AgentState::Idle { .. } => 0,
            AgentState::Planning { .. } => 1,
            AgentState::Executing { .. } => [3, 6, 7][rng.gen_range(0..3)],
            AgentState::AwaitingApproval { .. } => [4, 5][rng.gen_range(0..2)],
            AgentState::Reflecting { .. } => 8,
            _ => rng.gen_range(0..12),
        }
    } else {
        rng.gen_range(0..12)
    };
    let step_id = if rng.gen_bool(0.8) {
        step_id
    } else {
        "wrong-step"
    }
    .to_owned();
    let approval_id = if rng.gen_bool(0.8) {
        approval_id
    } else {
        "stale-approval"
    }
    .to_owned();
    let reason = format!("reason-{index}");
    let next_step_id = format!("step-{index}");
    match kind {
        0 => AgentEvent::StartPlanning,
        1 => AgentEvent::PlanReady {
            plan_id: "plan".into(),
            first_step_id: next_step_id,
        },
        2 => AgentEvent::PlanCompletedImmediately {
            answer: "done".into(),
        },
        3 => AgentEvent::RequestApproval(PendingApproval {
            approval_id: format!("approval-{index}"),
            step_id,
            tool_name: "test_tool".into(),
            arguments: serde_json::json!({ "attempt": index }),
            reason,
        }),
        4 => AgentEvent::Approve { approval_id },
        5 => AgentEvent::Reject {
            approval_id,
            reason,
        },
        6 => {
            let (next_step_id, final_answer) = match rng.gen_range(0..4) {
                0 => (None, None),
                1 => (None, Some("done".to_owned())),
                2 => (Some(next_step_id), None),
                _ => (Some(next_step_id), Some("inconsistent".to_owned())),
            };
            AgentEvent::StepSucceeded {
                record: StepRecord {
                    step_id,
                    title: "Test".into(),
                    status: StepExecutionStatus::Completed,
                    output: "ok".into(),
                    duration_ms: 1,
                },
                next_step_id,
                final_answer,
            }
        }
        7 => AgentEvent::StepFailed {
            step_id,
            reason,
            max_reflections: rng.gen_range(0..=3),
        },
        8 => AgentEvent::ReflectionRevised { next_step_id },
        9 => AgentEvent::ReflectionAborted { reason },
        10 => AgentEvent::Cancel { reason },
        _ => AgentEvent::Abort { reason },
    }
}

#[test]
fn randomized_event_sequences_preserve_terminal_states_and_approval_gates() {
    let mut reached = HashSet::new();
    let mut matched_approvals = 0;
    let mut denied_approvals = 0;
    for seed in 0..512 {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut state = AgentState::idle("property test");
        for index in 1..=48 {
            reached.insert(state.label());
            let event = random_event(&state, &mut rng, index);
            let result = step(state.clone(), event.clone());
            let context = format!(
                "seed={seed} index={index} state={} event={}",
                state.label(),
                event_label(&event)
            );
            assert_eq!(result, step(state.clone(), event.clone()), "{context}");
            if state.is_terminal() {
                assert!(
                    matches!(result, Err(InvalidTransitionError::TerminalState { .. })),
                    "{context}"
                );
                continue;
            }

            if let AgentState::AwaitingApproval { pending, .. } = &state {
                match &event {
                    AgentEvent::Approve { approval_id } if approval_id == &pending.approval_id => {
                        assert!(
                            matches!(&result, Ok(transition)
                            if transition.effect == (AgentEffect::ExecuteStep { step_id: pending.step_id.clone() })
                                && transition.next_state.label() == "executing"),
                            "{context}"
                        );
                        matched_approvals += 1;
                    }
                    AgentEvent::Reject { approval_id, .. }
                        if approval_id == &pending.approval_id =>
                    {
                        assert!(
                            matches!(&result, Ok(transition)
                            if transition.next_state.is_terminal() && matches!(transition.effect, AgentEffect::Terminate { .. })
                                && transition.next_state.completed_steps().last().is_some_and(|record| record.status == StepExecutionStatus::Rejected)),
                            "{context}"
                        );
                    }
                    AgentEvent::Cancel { .. } | AgentEvent::Abort { .. } => {
                        assert!(
                            matches!(&result, Ok(transition) if transition.next_state.is_terminal()),
                            "{context}"
                        );
                    }
                    _ => {
                        assert!(result.is_err(), "{context}");
                        denied_approvals += 1;
                    }
                }
            } else if matches!(
                event,
                AgentEvent::Approve { .. } | AgentEvent::Reject { .. }
            ) {
                assert!(result.is_err(), "{context}");
            }

            if let Ok(transition) = result {
                let next = transition.next_state;
                assert_eq!(next.goal(), state.goal(), "{context}");
                assert!(
                    next.completed_steps().starts_with(state.completed_steps()),
                    "{context}"
                );
                state = serde_json::from_value(serde_json::to_value(&next).unwrap()).unwrap();
                assert_eq!(state, next, "{context}");
            }
        }
    }
    assert_eq!(reached.len(), 8, "all state variants must be exercised");
    assert!(matched_approvals > 20 && denied_approvals > 20);
}
