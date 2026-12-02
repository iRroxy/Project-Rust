"use client";

import { useState } from "react";
import Link from "next/link";
import { Activity, Coins, Cpu, Gauge, Sparkles, Wrench } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button, buttonVariants } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { cn } from "@/lib/utils";
import type {
  AnalyticsOverview,
  DailyUsageBucket,
  ModelUsageBreakdown,
  ToolUsageBreakdown,
} from "@/types/api";

type TrendMetric = "requests" | "tokens" | "latency";

const metricTabs: Array<{ id: TrendMetric; label: string }> = [
  { id: "requests", label: "请求与命中" },
  { id: "tokens", label: "Token 与节省" },
  { id: "latency", label: "P95 延迟" },
];

function formatUsd(usd: number): string {
  if (!Number.isFinite(usd) || usd <= 0) return "$0.0000";
  return usd >= 0.01 ? `$${usd.toFixed(4)}` : `$${usd.toFixed(6)}`;
}

function formatMs(ms: number): string {
  if (!Number.isFinite(ms) || ms <= 0) return "0 ms";
  return ms >= 1000 ? `${(ms / 1000).toFixed(2)} s` : `${Math.round(ms)} ms`;
}

function formatPercent(rate: number): string {
  if (!Number.isFinite(rate) || rate <= 0) return "0.0%";
  return `${(rate * 100).toFixed(1)}%`;
}

export function AnalyticsKpiGrid({ overview }: { overview: AnalyticsOverview }) {
  const hitPct = Math.min(100, Math.max(0, overview.cache_hit_rate * 100));

  return (
    <section aria-label="核心可观测性指标" className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
      <Card className="p-4 sm:p-5">
        <div className="flex items-center justify-between gap-2 text-xs text-muted-foreground">
          <span>总请求数（{overview.window_days} 天）</span>
          <Activity aria-hidden="true" className="size-4 text-primary" />
        </div>
        <p className="mt-2 font-mono text-2xl font-semibold tracking-tight tabular-nums">
          {overview.total_requests.toLocaleString("zh-CN")}
        </p>
        <p className="mt-2 text-xs text-muted-foreground tabular-nums">
          成功 {overview.successful_requests.toLocaleString("zh-CN")} · 失败{" "}
          {overview.error_requests.toLocaleString("zh-CN")}
        </p>
      </Card>

      <Card className="p-4 sm:p-5">
        <div className="flex items-center justify-between gap-2 text-xs text-muted-foreground">
          <span>Token 消耗与余额</span>
          <Coins aria-hidden="true" className="size-4 text-primary" />
        </div>
        <p className="mt-2 font-mono text-2xl font-semibold tracking-tight tabular-nums">
          {overview.total_tokens.toLocaleString("zh-CN")}
        </p>
        <div className="mt-2 flex flex-wrap items-center justify-between gap-1 text-xs text-muted-foreground tabular-nums">
          <span>成本 {formatUsd(overview.estimated_cost_usd)}</span>
          <span className="inline-flex items-center gap-1">
            <Badge variant="outline" className="h-5 px-1.5 font-mono text-[10px] uppercase">
              {overview.plan_tier}
            </Badge>
            余额 {overview.current_token_balance.toLocaleString("zh-CN")}
          </span>
        </div>
      </Card>

      <Card className="p-4 sm:p-5">
        <div className="flex items-center justify-between gap-2 text-xs text-muted-foreground">
          <span>语义缓存命中率</span>
          <Sparkles aria-hidden="true" className="size-4 text-emerald-600 dark:text-emerald-400" />
        </div>
        <div className="mt-2 flex items-baseline justify-between gap-2">
          <p className="font-mono text-2xl font-semibold tracking-tight tabular-nums">
            {formatPercent(overview.cache_hit_rate)}
          </p>
          <span className="font-mono text-xs font-medium text-emerald-700 dark:text-emerald-400 tabular-nums">
            省 {overview.saved_tokens.toLocaleString("zh-CN")} tok
          </span>
        </div>
        <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-muted" aria-hidden="true">
          <div
            className="h-full rounded-full bg-emerald-600 transition-[width] dark:bg-emerald-400"
            style={{ width: `${hitPct}%` }}
          />
        </div>
        <p className="mt-1.5 text-xs text-muted-foreground tabular-nums">
          命中 {overview.cache_hits} / {overview.cache_eligible_requests} · 省{" "}
          {formatUsd(overview.estimated_saved_cost_usd)}
        </p>
      </Card>

      <Card className="p-4 sm:p-5">
        <div className="flex items-center justify-between gap-2 text-xs text-muted-foreground">
          <span>P95 请求延迟</span>
          <Gauge aria-hidden="true" className="size-4 text-primary" />
        </div>
        <p className="mt-2 font-mono text-2xl font-semibold tracking-tight tabular-nums">
          {formatMs(overview.p95_latency_ms)}
        </p>
        <p className="mt-2 text-xs text-muted-foreground tabular-nums">
          P50 {formatMs(overview.p50_latency_ms)} · 平均 {formatMs(overview.avg_latency_ms)}
        </p>
      </Card>
    </section>
  );
}

export function DailyTrendChart({ buckets }: { buckets: DailyUsageBucket[] }) {
  const [metric, setMetric] = useState<TrendMetric>("requests");
  const [activeDay, setActiveDay] = useState<string | null>(null);

  const selectedBucket =
    buckets.find((bucket) => bucket.day === activeDay) ?? buckets[buckets.length - 1] ?? null;

  const maxPrimary = Math.max(
    1,
    ...buckets.map((b) => {
      if (metric === "requests") return b.requests;
      if (metric === "tokens") return b.total_tokens + b.saved_tokens;
      return b.p95_latency_ms;
    }),
  );

  return (
    <Card className="p-4 sm:p-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-sm font-semibold">每日用量与缓存节省趋势</h2>
          <p className="text-xs text-muted-foreground">
            按 UTC 自然日聚合请求量、语义缓存命中节省与 P95 延迟
          </p>
        </div>
        <div role="group" aria-label="趋势指标切换" className="flex flex-wrap gap-1 rounded-lg border bg-muted/40 p-1">
          {metricTabs.map((tab) => (
            <Button
              key={tab.id}
              type="button"
              size="sm"
              variant={metric === tab.id ? "default" : "ghost"}
              aria-pressed={metric === tab.id}
              className="h-7 px-2.5 text-xs"
              onClick={() => setMetric(tab.id)}
            >
              {tab.label}
            </Button>
          ))}
        </div>
      </div>

      {buckets.length === 0 ? (
        <div className="mt-4 flex flex-col items-center justify-center gap-3 rounded-lg border border-dashed bg-muted/20 px-4 py-10 text-center">
          <p className="text-sm font-medium">当前时间窗口暂无请求记录</p>
          <p className="max-w-md text-xs text-muted-foreground">
            前往工作台发起一次对话、RAG 检索或 Agent 运行后，此处将实时展示请求量、缓存命中率与延迟分布。
          </p>
          <Link href="/" className={buttonVariants({ size: "sm", variant: "outline" })}>
            前往工作台发起对话
          </Link>
        </div>
      ) : (
        <div className="mt-4 space-y-3">
          {selectedBucket && (
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border bg-muted/30 px-3 py-2 text-xs tabular-nums">
              <span className="font-mono font-medium">{selectedBucket.day}</span>
              <div className="flex flex-wrap items-center gap-3 text-muted-foreground">
                <span>请求 {selectedBucket.requests.toLocaleString("zh-CN")}</span>
                <span>命中 {selectedBucket.cache_hits.toLocaleString("zh-CN")}</span>
                <span>消耗 {selectedBucket.total_tokens.toLocaleString("zh-CN")} tok</span>
                <span className="text-emerald-700 dark:text-emerald-400">
                  节省 {selectedBucket.saved_tokens.toLocaleString("zh-CN")} tok
                </span>
                <span>P95 {formatMs(selectedBucket.p95_latency_ms)}</span>
              </div>
            </div>
          )}

          <div className="w-full overflow-x-auto pb-1">
            <div
              className="flex h-44 min-w-[320px] items-end gap-2 rounded-lg border bg-muted/15 px-3 pt-4 pb-2"
              role="img"
              aria-label="每日用量柱状图"
            >
              {buckets.map((bucket) => {
                const primaryValue =
                  metric === "requests"
                    ? bucket.requests
                    : metric === "tokens"
                      ? bucket.total_tokens + bucket.saved_tokens
                      : bucket.p95_latency_ms;
                const secondaryValue =
                  metric === "requests"
                    ? bucket.cache_hits
                    : metric === "tokens"
                      ? bucket.saved_tokens
                      : 0;
                const totalHeightPct = primaryValue > 0 ? Math.max(6, Math.round((primaryValue / maxPrimary) * 100)) : 0;
                const secondaryHeightPct =
                  primaryValue > 0 ? Math.round((secondaryValue / primaryValue) * 100) : 0;
                const isSelected = selectedBucket?.day === bucket.day;

                return (
                  <button
                    key={bucket.day}
                    type="button"
                    onMouseEnter={() => setActiveDay(bucket.day)}
                    onFocus={() => setActiveDay(bucket.day)}
                    onClick={() => setActiveDay(bucket.day)}
                    className={cn(
                      "group flex h-full flex-1 min-w-8 max-w-16 flex-col items-center justify-end gap-1.5 rounded px-1 py-0.5 text-left transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
                      isSelected ? "bg-accent/70" : "hover:bg-accent/40",
                    )}
                    title={`${bucket.day}: ${bucket.requests} 请求 / ${bucket.cache_hits} 命中 / P95 ${formatMs(bucket.p95_latency_ms)}`}
                  >
                    <div className="flex w-full flex-1 items-end justify-center">
                      <div
                        className="relative w-full max-w-8 overflow-hidden rounded-t bg-primary/80 transition-all"
                        style={{ height: `${totalHeightPct}%` }}
                      >
                        {secondaryHeightPct > 0 && (
                          <div
                            className="absolute inset-x-0 bottom-0 bg-emerald-500"
                            style={{ height: `${Math.min(100, secondaryHeightPct)}%` }}
                          />
                        )}
                      </div>
                    </div>
                    <span className="font-mono text-[10px] text-muted-foreground tabular-nums">
                      {bucket.day.slice(5)}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-4 text-xs text-muted-foreground">
            <span className="inline-flex items-center gap-1.5">
              <span className="inline-block size-2.5 rounded-xs bg-primary/80" aria-hidden="true" />
              {metric === "requests" ? "总请求数" : metric === "tokens" ? "总 Token（含节省）" : "P95 延迟"}
            </span>
            {metric !== "latency" && (
              <span className="inline-flex items-center gap-1.5">
                <span className="inline-block size-2.5 rounded-xs bg-emerald-500" aria-hidden="true" />
                {metric === "requests" ? "语义缓存命中" : "语义缓存节省 Token"}
              </span>
            )}
          </div>
        </div>
      )}
    </Card>
  );
}

export function ModelBreakdownCard({ models }: { models: ModelUsageBreakdown[] }) {
  return (
    <Card className="p-4 sm:p-5">
      <div className="flex items-center justify-between gap-2">
        <div>
          <h2 className="flex items-center gap-2 text-sm font-semibold">
            <Cpu aria-hidden="true" className="size-4 text-primary" />
            按模型与路由层级拆分
          </h2>
          <p className="text-xs text-muted-foreground">对比各模型请求数、缓存命中率、P95 延迟与估算成本</p>
        </div>
        <Badge variant="secondary" className="font-mono tabular-nums">
          {models.length} 项
        </Badge>
      </div>

      {models.length === 0 ? (
        <p className="mt-4 rounded-lg border border-dashed bg-muted/20 px-3 py-6 text-center text-xs text-muted-foreground">
          暂无模型调用明细。
        </p>
      ) : (
        <div className="mt-4 overflow-x-auto rounded-lg border">
          <table className="w-full min-w-[640px] border-collapse text-left text-xs">
            <thead>
              <tr className="border-b bg-muted/40 text-muted-foreground">
                <th className="px-3 py-2 font-medium">模型</th>
                <th className="px-3 py-2 font-medium">层级</th>
                <th className="px-3 py-2 font-medium text-right">请求</th>
                <th className="px-3 py-2 font-medium text-right">命中率</th>
                <th className="px-3 py-2 font-medium text-right">消耗 Tokens</th>
                <th className="px-3 py-2 font-medium text-right">节省 Tokens</th>
                <th className="px-3 py-2 font-medium text-right">P95 延迟</th>
                <th className="px-3 py-2 font-medium text-right">估算成本</th>
              </tr>
            </thead>
            <tbody className="divide-y font-mono tabular-nums">
              {models.map((item) => (
                <tr key={`${item.model}:${item.tier}`} className="hover:bg-muted/25">
                  <td className="px-3 py-2.5 font-medium text-foreground">{item.model}</td>
                  <td className="px-3 py-2.5">
                    <Badge variant="outline" className="text-[10px] uppercase">
                      {item.tier}
                    </Badge>
                  </td>
                  <td className="px-3 py-2.5 text-right">{item.total_requests.toLocaleString("zh-CN")}</td>
                  <td className="px-3 py-2.5 text-right">{formatPercent(item.cache_hit_rate)}</td>
                  <td className="px-3 py-2.5 text-right">{item.total_tokens.toLocaleString("zh-CN")}</td>
                  <td className="px-3 py-2.5 text-right text-emerald-700 dark:text-emerald-400">
                    {item.saved_tokens.toLocaleString("zh-CN")}
                  </td>
                  <td className="px-3 py-2.5 text-right">{formatMs(item.p95_latency_ms)}</td>
                  <td className="px-3 py-2.5 text-right">{formatUsd(item.estimated_cost_usd)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </Card>
  );
}

export function ToolBreakdownCard({ tools }: { tools: ToolUsageBreakdown[] }) {
  return (
    <Card className="p-4 sm:p-5">
      <div className="flex items-center justify-between gap-2">
        <div>
          <h2 className="flex items-center gap-2 text-sm font-semibold">
            <Wrench aria-hidden="true" className="size-4 text-primary" />
            Agent 工具调用统计
          </h2>
          <p className="text-xs text-muted-foreground">按工具维度的调用次数、执行成功率与耗时分布</p>
        </div>
        <Badge variant="secondary" className="font-mono tabular-nums">
          {tools.length} 项
        </Badge>
      </div>

      {tools.length === 0 ? (
        <p className="mt-4 rounded-lg border border-dashed bg-muted/20 px-3 py-6 text-center text-xs text-muted-foreground">
          当前窗口暂无 Agent 工具步骤执行记录。
        </p>
      ) : (
        <div className="mt-4 overflow-x-auto rounded-lg border">
          <table className="w-full min-w-[600px] border-collapse text-left text-xs">
            <thead>
              <tr className="border-b bg-muted/40 text-muted-foreground">
                <th className="px-3 py-2 font-medium">工具名称</th>
                <th className="px-3 py-2 font-medium text-right">总调用</th>
                <th className="px-3 py-2 font-medium text-right">成功</th>
                <th className="px-3 py-2 font-medium text-right">失败 / 拒绝</th>
                <th className="px-3 py-2 font-medium text-right">待审批</th>
                <th className="px-3 py-2 font-medium text-right">成功率</th>
                <th className="px-3 py-2 font-medium text-right">平均 / P95 耗时</th>
              </tr>
            </thead>
            <tbody className="divide-y font-mono tabular-nums">
              {tools.map((tool) => (
                <tr key={tool.tool_name} className="hover:bg-muted/25">
                  <td className="px-3 py-2.5 font-medium text-foreground">{tool.tool_name}</td>
                  <td className="px-3 py-2.5 text-right">{tool.total_calls.toLocaleString("zh-CN")}</td>
                  <td className="px-3 py-2.5 text-right text-emerald-700 dark:text-emerald-400">
                    {tool.completed_calls.toLocaleString("zh-CN")}
                  </td>
                  <td className="px-3 py-2.5 text-right">
                    {(tool.failed_calls + tool.rejected_calls).toLocaleString("zh-CN")}
                  </td>
                  <td className="px-3 py-2.5 text-right">
                    {tool.awaiting_approval_calls.toLocaleString("zh-CN")}
                  </td>
                  <td className="px-3 py-2.5 text-right">{formatPercent(tool.success_rate)}</td>
                  <td className="px-3 py-2.5 text-right">
                    {formatMs(tool.avg_duration_ms)} / {formatMs(tool.p95_duration_ms)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </Card>
  );
}
