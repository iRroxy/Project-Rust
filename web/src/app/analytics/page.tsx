"use client";

import { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import { ArrowLeft, BarChart3, RefreshCw } from "lucide-react";
import {
  AnalyticsKpiGrid,
  DailyTrendChart,
  ModelBreakdownCard,
  ToolBreakdownCard,
} from "@/components/AnalyticsCharts";
import { useAuth } from "@/components/AuthProvider";
import { QuotaBanner } from "@/components/QuotaBanner";
import { WorkspaceAuthBar } from "@/components/WorkspaceAuthBar";
import { Button, buttonVariants } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { api } from "@/lib/api";
import type {
  AnalyticsOverview,
  DailyUsageBucket,
  ModelUsageBreakdown,
  ToolUsageBreakdown,
} from "@/types/api";

const WINDOW_OPTIONS = [7, 14, 30, 90] as const;

interface AnalyticsData {
  loadedWindowDays: number;
  overview: AnalyticsOverview;
  daily: DailyUsageBucket[];
  models: ModelUsageBreakdown[];
  tools: ToolUsageBreakdown[];
}

export default function AnalyticsPage() {
  const { authRevision } = useAuth();
  return <AnalyticsDashboard key={authRevision} />;
}

function AnalyticsDashboard() {
  const { status, isRedirecting } = useAuth();
  const ready = status !== "loading" && !isRedirecting;
  const [windowDays, setWindowDays] = useState<number>(30);
  const [data, setData] = useState<AnalyticsData | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [refreshTick, setRefreshTick] = useState(0);
  const [lastUpdated, setLastUpdated] = useState<string | null>(null);

  const triggerRefresh = useCallback(() => {
    setRefreshTick((tick) => tick + 1);
  }, []);

  useEffect(() => {
    if (!ready) return;
    const controller = new AbortController();
    let cancelled = false;

    async function load() {
      setLoading(true);
      setError(null);
      try {
        const [overview, daily, models, tools] = await Promise.all([
          api.getAnalyticsOverview(windowDays, controller.signal),
          api.getAnalyticsDaily(windowDays, controller.signal),
          api.getAnalyticsModels(windowDays, 20, controller.signal),
          api.getAnalyticsTools(windowDays, 20, controller.signal),
        ]);
        if (cancelled) return;
        setData({ loadedWindowDays: windowDays, overview, daily, models, tools });
        setLastUpdated(
          new Date().toLocaleTimeString("zh-CN", {
            hour12: false,
            hour: "2-digit",
            minute: "2-digit",
            second: "2-digit",
          }),
        );
      } catch (err) {
        if (cancelled || controller.signal.aborted) return;
        setError(err instanceof Error ? err.message : "加载用量统计数据失败，请重试。");
      } finally {
        if (!cancelled) {
          setLoading(false);
        }
      }
    }

    void load();
    return () => {
      cancelled = true;
      controller.abort();
    };
  }, [ready, windowDays, refreshTick]);

  return (
    <div className="min-h-screen bg-background">
      <header className="sticky top-0 z-20 border-b bg-background/95 backdrop-blur">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6">
          <div className="flex min-w-0 items-center gap-3">
            <Link href="/" className={buttonVariants({ size: "sm", variant: "outline" })}>
              <ArrowLeft aria-hidden="true" className="size-3.5" />
              返回工作台
            </Link>
            <div className="min-w-0">
              <h1 className="flex items-center gap-2 text-base font-semibold tracking-tight sm:text-lg">
                <BarChart3 aria-hidden="true" className="size-4 text-primary" />
                <span>用量与缓存分析</span>
              </h1>
              <p className="hidden text-xs text-muted-foreground sm:block">
                租户请求趋势、Token 余额成本与 pgvector 语义缓存命中率监控
              </p>
            </div>
          </div>
          <WorkspaceAuthBar />
        </div>
      </header>

      <main className="mx-auto max-w-6xl space-y-6 px-4 py-6 sm:px-6">
        <QuotaBanner />

        <div className="flex flex-wrap items-center justify-between gap-3">
          <div role="group" aria-label="统计时间窗口" className="flex flex-wrap gap-1 rounded-lg border bg-muted/40 p-1">
            {WINDOW_OPTIONS.map((days) => (
              <Button
                key={days}
                type="button"
                size="sm"
                variant={windowDays === days ? "default" : "ghost"}
                aria-pressed={windowDays === days}
                className="h-7 px-3 text-xs"
                onClick={() => setWindowDays(days)}
              >
                {days} 天
              </Button>
            ))}
          </div>

          <div className="flex items-center gap-3">
            {lastUpdated && (
              <span className="font-mono text-xs text-muted-foreground tabular-nums">
                更新于 {lastUpdated}
              </span>
            )}
            <Button
              type="button"
              size="sm"
              variant="outline"
              disabled={!ready || loading}
              onClick={triggerRefresh}
            >
              <RefreshCw aria-hidden="true" className={loading ? "size-3.5 animate-spin" : "size-3.5"} />
              <span>{loading ? "加载中…" : "刷新"}</span>
            </Button>
          </div>
        </div>

        {error && (
          <Card role="alert" className="border-destructive/30 bg-destructive/5 p-4">
            <div className="flex flex-wrap items-center justify-between gap-3 text-sm text-destructive">
              <span>{error}</span>
              <Button type="button" size="sm" variant="outline" onClick={triggerRefresh}>
                重试
              </Button>
            </div>
          </Card>
        )}

        {loading && !data ? (
          <div className="space-y-6" aria-busy="true" aria-label="正在加载分析数据">
            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
              {[0, 1, 2, 3].map((slot) => (
                <Card key={slot} className="h-28 animate-pulse bg-muted/35 p-4" />
              ))}
            </div>
            <Card className="h-64 animate-pulse bg-muted/35 p-4" />
          </div>
        ) : data ? (
          <>
            <p className="text-sm text-muted-foreground">最近 {data.loadedWindowDays} 天真实数据</p>
            <AnalyticsKpiGrid overview={data.overview} />
            <DailyTrendChart buckets={data.daily} />
            <ModelBreakdownCard models={data.models} />
            <ToolBreakdownCard tools={data.tools} />
          </>
        ) : null}
      </main>
    </div>
  );
}
