import { useId } from "react";
import { GitBranch, ShieldAlert } from "lucide-react";
import { MarkdownMessage } from "@/components/MarkdownMessage";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import type { AgentRunView } from "@/lib/useAgentRuns";
import type { AgentApprovalDecision, AgentRunStep } from "@/types/api";

const runLabels: Record<AgentRunView["status"], string> = {
  idle: "等待开始",
  planning: "正在生成计划",
  executing: "正在执行",
  reflecting: "正在调整计划",
  awaiting_approval: "等待人工审批",
  completed: "执行完成",
  failed: "执行结束",
  cancelled: "执行已取消",
  disconnected: "连接中断，等待核对",
};

const stepLabels: Record<AgentRunStep["status"], string> = {
  running: "执行中",
  awaiting_approval: "待审批",
  completed: "已完成",
  failed: "失败",
  rejected: "已拒绝",
};

interface Props {
  run: AgentRunView;
  onDecision: (decision: AgentApprovalDecision) => void;
  onRefresh: () => void;
}

export function AgentRunPanel({ run, onDecision, onRefresh }: Props) {
  const titleId = useId();
  const progressId = useId();
  const reasonId = useId();
  const plan = run.plan?.steps ?? [];
  const terminal = run.status === "completed" || run.status === "failed" || run.status === "cancelled";
  const finished = plan.filter(({ id }) => {
    const status = run.steps[id]?.status;
    return status === "completed" || status === "failed" || status === "rejected";
  }).length;
  const approval = run.approval;
  const deciding = run.operation === "approve" || run.operation === "reject";
  const canRefresh = run.id && !terminal && !approval;
  const statusLabel = deciding ? "正在提交审批决定" : runLabels[run.status];

  return (
    <section aria-labelledby={titleId} className="mx-auto min-w-0 max-w-3xl overflow-hidden rounded-xl border bg-card text-sm shadow-xs">
      <div className="border-b bg-muted/25 px-4 py-3 sm:px-5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 id={titleId} className="flex items-center gap-2 font-semibold">
            <GitBranch aria-hidden="true" className="size-4 text-violet-600 dark:text-violet-400" />
            Agent 执行计划
          </h2>
          <p role="status" className="text-xs font-medium text-muted-foreground">{statusLabel}</p>
        </div>
        <p className="mt-2 whitespace-pre-wrap [overflow-wrap:anywhere]">{run.goal}</p>
      </div>

      <div className="space-y-4 px-4 py-3 sm:px-5">
        {(plan.length > 0 || !terminal) && (
          <div className="space-y-1.5">
            <label htmlFor={progressId} className="flex justify-between gap-3 text-xs font-medium">
              <span>步骤进度</span>
              {plan.length > 0 && <span className="tabular-nums">{finished} / {plan.length}</span>}
            </label>
            <progress id={progressId} max={plan.length || 1} value={plan.length ? finished : undefined}
              className="block h-2 w-full accent-violet-600 dark:accent-violet-400" />
          </div>
        )}

        {plan.length > 0 && (
          <ol role="list" className="divide-y rounded-lg border">
            {plan.map((step, index) => {
              const progress = run.steps[step.id];
              const status = progress?.status;
              return (
                <li key={step.id} className="min-w-0 px-3 py-2.5">
                  <div className="flex items-start justify-between gap-3">
                    <div className="min-w-0 [overflow-wrap:anywhere]">
                      <span className="mr-2 text-xs tabular-nums text-muted-foreground">{index + 1}.</span>
                      <span className="font-medium">{step.title}</span>
                      {step.tool_name && <code className="mt-0.5 block text-xs text-muted-foreground">{step.tool_name}</code>}
                    </div>
                    <span className={cn("shrink-0 rounded-md bg-muted px-2 py-1 text-xs font-medium",
                      status === "completed" && "bg-emerald-500/10 text-emerald-700 dark:text-emerald-300",
                      status === "running" && "bg-violet-500/10 text-violet-700 dark:text-violet-300",
                      status === "awaiting_approval" && "bg-amber-500/10 text-amber-800 dark:text-amber-300",
                    )}>
                      {status ? `${progress.parallel ? "并发 · " : ""}${stepLabels[status]}` : terminal ? "未执行" : "未开始"}
                    </span>
                  </div>
                  {progress?.output && status !== "awaiting_approval" && (
                    <details className="mt-1.5 text-xs text-muted-foreground">
                      <summary className="cursor-pointer py-1">步骤结果</summary>
                      <pre className="mt-1 max-h-48 overflow-auto whitespace-pre-wrap [overflow-wrap:anywhere]">{progress.output}</pre>
                    </details>
                  )}
                </li>
              );
            })}
          </ol>
        )}

        {approval && (
          <div className="rounded-lg border border-amber-500/35 bg-amber-500/5 p-3.5">
            <h3 className="flex items-center gap-2 font-semibold">
              <ShieldAlert aria-hidden="true" className="size-4 text-amber-700 dark:text-amber-400" />
              人工审批
            </h3>
            <p id={reasonId} className="mt-1 text-xs text-muted-foreground [overflow-wrap:anywhere]">{approval.reason}</p>
            <dl className="mt-3 space-y-2 text-xs">
              <div><dt className="font-medium">待执行工具</dt><dd className="mt-1 font-mono [overflow-wrap:anywhere]">{approval.tool_name}</dd></div>
              <div>
                <dt className="font-medium">完整参数</dt>
                <dd><pre className="mt-1 max-h-56 overflow-auto whitespace-pre-wrap rounded-md border bg-background p-2.5 [overflow-wrap:anywhere]">{JSON.stringify(approval.arguments, null, 2)}</pre></dd>
              </div>
            </dl>
            <div className="mt-3 flex flex-wrap gap-2">
              <Button type="button" size="sm" variant="outline" disabled={!!run.operation || run.status !== "awaiting_approval"}
                onClick={() => onDecision("reject")}>拒绝并结束</Button>
              <Button type="button" size="sm" aria-describedby={reasonId} disabled={!!run.operation || run.status !== "awaiting_approval"}
                onClick={() => onDecision("approve")}>批准执行</Button>
            </div>
          </div>
        )}

        {run.error && <p role="alert" className="text-xs text-destructive [overflow-wrap:anywhere]">{run.error}</p>}
        {(canRefresh || run.status === "disconnected") && run.id && !terminal && !run.operation && (
          <Button type="button" size="sm" variant="outline" onClick={onRefresh}>刷新执行状态</Button>
        )}
        {run.answer && <MarkdownMessage content={run.answer} />}
      </div>
    </section>
  );
}
