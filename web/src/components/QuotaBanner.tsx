"use client";

import { useEffect, useState } from "react";
import { Clock, Wallet, X } from "lucide-react";
import { useAuth } from "@/components/AuthProvider";
import { Button } from "@/components/ui/button";
import type { RateLimitMeta } from "@/types/api";

function remainingSeconds(deadline: number) {
  return Math.max(0, Math.ceil((deadline - Date.now()) / 1000));
}

function Cooldown({ retryAtMs, rateLimit }: { retryAtMs?: number; rateLimit?: RateLimitMeta }) {
  const [seconds, setSeconds] = useState(() => retryAtMs === undefined ? null : remainingSeconds(retryAtMs));

  useEffect(() => {
    if (retryAtMs === undefined || remainingSeconds(retryAtMs) === 0) return;
    const interval = window.setInterval(() => {
      const remaining = remainingSeconds(retryAtMs);
      setSeconds(remaining);
      if (remaining === 0) window.clearInterval(interval);
    }, 1000);
    return () => window.clearInterval(interval);
  }, [retryAtMs]);

  const limit = rateLimit?.limit;
  const remaining = rateLimit?.remaining;
  return (
    <div className="min-w-0 flex-1 space-y-0.5">
      <p role="status" className="font-medium">{seconds === 0 ? "限流冷却已结束，可重试请求" : "请求太频繁，已触发限流"}</p>
      {seconds !== 0 && (
        <p className="leading-relaxed">
          {seconds === null ? "请稍后重试。" : <>请在 <span aria-live="off" className="font-semibold tabular-nums">{seconds}</span> 秒后重试。</>}
          {(limit !== undefined || remaining !== undefined) && (
            <span className="tabular-nums"> 本窗口剩余 {remaining?.toLocaleString() ?? "—"} / {limit?.toLocaleString() ?? "—"} 次。</span>
          )}
        </p>
      )}
    </div>
  );
}

export function QuotaBanner() {
  const { quotaAlert, dismissQuotaAlert, openBillingDrawer } = useAuth();
  if (!quotaAlert) return null;
  return (
    <div className="flex flex-wrap items-center gap-x-3 gap-y-2 rounded-lg border border-amber-600/25 bg-amber-500/10 px-3 py-2 text-xs text-amber-900 dark:text-amber-100">
      {quotaAlert.status === 402 ? (
        <>
          <Wallet aria-hidden="true" className="size-4 shrink-0" />
          <div role="status" className="min-w-0 flex-1 space-y-0.5">
            <p className="font-medium">工作区 Token 配额不足</p>
            <p className="leading-relaxed">当前余额不足以运行此请求。充值或升级到账后可重试。</p>
          </div>
          <Button type="button" size="sm" variant="outline" className="order-last sm:order-none"
            aria-haspopup="dialog" onClick={() => openBillingDrawer()}>
            立即充值 / 升级套餐
          </Button>
        </>
      ) : (
        <>
          <Clock aria-hidden="true" className="size-4 shrink-0" />
          <Cooldown key={quotaAlert.retryAtMs} retryAtMs={quotaAlert.retryAtMs} rateLimit={quotaAlert.rateLimit} />
        </>
      )}
      <Button type="button" size="icon" variant="ghost" className="size-7 shrink-0"
        aria-label="关闭配额提示" onClick={dismissQuotaAlert}>
        <X aria-hidden="true" className="size-3.5" />
      </Button>
    </div>
  );
}
