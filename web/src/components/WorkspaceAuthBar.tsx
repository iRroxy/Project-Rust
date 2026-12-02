"use client";

import Link from "next/link";
import { Wallet } from "lucide-react";
import { useAuth } from "@/components/AuthProvider";
import { Badge } from "@/components/ui/badge";
import { Button, buttonVariants } from "@/components/ui/button";

export function WorkspaceAuthBar() {
  const { status, tenant, user, logout, restoreFailed, refreshSession, openBillingDrawer } = useAuth();

  return (
    <div role="group" className="flex min-w-0 flex-wrap items-center gap-1.5" aria-label="工作区账户">
      <Link href="/pricing" className={buttonVariants({ size: "sm", variant: "ghost" })}>
        产品与套餐
      </Link>
      {status === "authenticated" && tenant ? (
        <>
          <span className="max-w-40 truncate px-1 text-xs font-medium" title={tenant.name}>
            {tenant.name}
          </span>
          <Button type="button" variant="outline" size="sm" aria-haspopup="dialog" onClick={() => openBillingDrawer()}>
            <Wallet aria-hidden="true" className="size-3.5" />
            <span className="sr-only">账单与配额</span>
            <span className="uppercase">{tenant.plan_tier}</span>
            <span className="font-mono tabular-nums">{tenant.token_balance.toLocaleString("zh-CN")} tokens</span>
          </Button>
          <Link href="/analytics" className={buttonVariants({ size: "sm", variant: "ghost" })}>
            用量分析
          </Link>
          <Link href="/settings/api-keys" className={buttonVariants({ size: "sm", variant: "ghost" })}>
            API Keys
          </Link>
          <Button size="sm" variant="outline" onClick={logout} title={user ? `${user.email} · ${user.role}` : undefined}>
            退出
          </Button>
        </>
      ) : (
        <>
          <Badge variant="secondary">Dev Workspace</Badge>
          <Link href="/login" className={buttonVariants({ size: "sm", variant: "outline" })}>
            登录 / 注册
          </Link>
          {restoreFailed && (
            <Button size="sm" variant="outline" onClick={() => void refreshSession()}>
              会话验证失败，重试
            </Button>
          )}
        </>
      )}
    </div>
  );
}
