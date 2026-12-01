import { useEffect, useRef, useState } from "react";
import { api, streamAgentRun } from "@/lib/api";
import type {
  AgentApproval,
  AgentApprovalDecision,
  AgentPlan,
  AgentRunEvent,
  AgentRunSnapshot,
  AgentRunStatus,
  AgentRunStep,
  ModelTier,
} from "@/types/api";

type RunOperation = "start" | "refresh" | AgentApprovalDecision;

export interface AgentRunView {
  id?: string;
  goal: string;
  tier: ModelTier;
  status: AgentRunStatus | "disconnected";
  plan?: AgentPlan;
  steps: Record<string, AgentRunStep>;
  approval?: AgentApproval;
  answer: string;
  error?: string;
  operation?: RunOperation;
}

function applyEvent(run: AgentRunView, event: AgentRunEvent): AgentRunView {
  switch (event.type) {
    case "run_started":
      return { ...run, id: event.data.run_id };
    case "plan":
      return { ...run, plan: event.data, status: "executing" };
    case "step_started":
      return setStep(run, { ...event.data, status: "running" });
    case "step_completed":
      return setStep(run, event.data);
    case "approval_required":
      return setStep(
        { ...run, id: event.data.run_id, status: "awaiting_approval", approval: event.data },
        { step_id: event.data.step_id, status: "awaiting_approval" },
      );
    case "delta":
      return { ...run, answer: run.answer + event.data };
    case "done":
      return { ...run, id: event.data.run_id, status: event.data.status, error: event.data.reason };
  }
}

function setStep(run: AgentRunView, step: AgentRunStep): AgentRunView {
  return {
    ...run,
    steps: { ...run.steps, [step.step_id]: { ...run.steps[step.step_id], ...step } },
  };
}

function applySnapshot(current: AgentRunView, snapshot: AgentRunSnapshot): AgentRunView {
  const { run, steps, pending_approval: approval } = snapshot;
  const base = {
    ...current,
    status: run.status,
    plan: run.plan_json ?? current.plan,
    answer: run.final_answer ?? current.answer,
    error: run.error_message ?? undefined,
    approval: approval ? {
      run_id: approval.run_id,
      approval_id: approval.id,
      step_id: approval.step_id,
      tool_name: approval.tool_name,
      arguments: approval.arguments_json,
      reason: approval.reason,
    } : undefined,
  };
  return steps.reduce(setStep, base);
}

function errorText(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

export function useAgentRuns(conversationId: string | null, tenantId: string | undefined, ready: boolean) {
  const key = conversationId ?? "scratch";
  const storageKey = tenantId
    ? `project-rust:agent-run:${tenantId}:${key}`
    : `project-rust:agent-run:${key}`;
  const [runs, setRuns] = useState<Record<string, AgentRunView>>({});
  const requests = useRef(new Map<string, AbortController>());
  const run: AgentRunView | undefined = runs[key];
  const hasRun = Boolean(run);

  useEffect(() => {
    const activeRequests = requests.current;
    return () => {
      for (const request of activeRequests.values()) request.abort();
      activeRequests.clear();
    };
  }, []);

  useEffect(() => {
    if (!ready || hasRun) return;
    let saved: { id?: string; tier?: ModelTier } | null;
    try {
      saved = JSON.parse(sessionStorage.getItem(storageKey) ?? "null");
    } catch {
      return;
    }
    if (!saved?.id || (saved.tier !== "fast" && saved.tier !== "reasoning")) return;
    const { id, tier } = saved;
    const controller = new AbortController();
    void api.getAgentRun(id, controller.signal).then((snapshot) => {
      if (controller.signal.aborted) return;
      setRuns((previous) => previous[key] ? previous : {
        ...previous,
        [key]: applySnapshot({ id, tier, goal: snapshot.run.goal, status: snapshot.run.status, steps: {}, answer: "" }, snapshot),
      });
    }).catch(() => {
      // Session storage may refer to a database that was reset between visits.
    });
    return () => controller.abort();
  }, [hasRun, key, ready, storageKey]);

  function update(change: (previous: AgentRunView) => AgentRunView) {
    setRuns((previous) => previous[key] ? { ...previous, [key]: change(previous[key]) } : previous);
  }

  async function perform(operation: RunOperation, work: (signal: AbortSignal) => Promise<void>) {
    if (requests.current.has(key)) return;
    const controller = new AbortController();
    requests.current.set(key, controller);
    update((current) => ({ ...current, operation, error: undefined }));
    try {
      await work(controller.signal);
    } catch (error) {
      if (!controller.signal.aborted) {
        update((current) => ({ ...current, status: current.id ? "disconnected" : "failed", error: errorText(error) }));
      }
    } finally {
      if (requests.current.get(key) === controller) {
        requests.current.delete(key);
        update((current) => ({ ...current, operation: undefined }));
      }
    }
  }

  async function start(goal: string, tier: ModelTier) {
    if (requests.current.has(key)) return;
    setRuns((previous) => ({
      ...previous,
      [key]: { goal, tier, status: "planning", steps: {}, answer: "", operation: "start" },
    }));
    await perform("start", (signal) => streamAgentRun(goal, tier, signal,
      (event) => {
        if (event.type === "run_started") {
          try {
            sessionStorage.setItem(storageKey, JSON.stringify({ id: event.data.run_id, tier }));
          } catch {
            // In-memory state still supports approval if storage is disabled.
          }
        }
        update((current) => applyEvent(current, event));
      },
      (error) => update((current) => ({
        ...current,
        status: current.id ? "disconnected" : "failed",
        error: error.message,
      })),
    ));
  }

  async function refresh() {
    if (!run?.id) return;
    const id = run.id;
    await perform("refresh", async (signal) => {
      const snapshot = await api.getAgentRun(id, signal);
      update((current) => applySnapshot(current, snapshot));
    });
  }

  async function decide(decision: AgentApprovalDecision) {
    if (!run?.approval || run.status !== "awaiting_approval") return;
    const { run_id, approval_id } = run.approval;
    await perform(decision, async (signal) => {
      try {
        const snapshot = await api.decideAgentRun(run_id, approval_id, decision, run.tier, signal);
        update((current) => applySnapshot(current, snapshot));
      } catch (error) {
        if (signal.aborted) return;
        const snapshot = await api.getAgentRun(run_id, signal);
        update((current) => {
          const next = applySnapshot(current, snapshot);
          return next.approval ? { ...next, error: errorText(error) } : next;
        });
      }
    });
  }

  const blocksNewRun = !!run && Boolean(run.operation || run.status === "awaiting_approval"
    || run.status === "planning" || run.status === "executing" || run.status === "reflecting"
    || (run.status === "disconnected" && run.id));
  return { run, start, refresh, decide, blocksNewRun };
}
