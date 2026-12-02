"use client";

import { useCallback, useEffect, useRef, useState, type FormEvent } from "react";
import Link from "next/link";
import { ArrowLeft, KeyRound } from "lucide-react";
import { useAuth } from "@/components/AuthProvider";
import { QuotaBanner } from "@/components/QuotaBanner";
import { WorkspaceAuthBar } from "@/components/WorkspaceAuthBar";
import { Badge } from "@/components/ui/badge";
import { Button, buttonVariants } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { API_BASE, api } from "@/lib/api";
import { getAccessToken } from "@/lib/auth-storage";
import type { ApiKeyRecord, TenantRecord, UserRecord } from "@/types/api";

const alertClass = "rounded-lg border border-destructive/20 bg-destructive/10 px-3 py-2 text-sm text-destructive";
const cellClass = "px-3 py-2.5";

function errorMessage(error: unknown, fallback: string) {
  return error instanceof Error ? error.message : fallback;
}

function WorkspaceQuota({ tenant, user, refreshSession }: {
  tenant: TenantRecord;
  user: UserRecord | null;
  refreshSession: () => Promise<void>;
}) {
  const { openBillingDrawer } = useAuth();
  const [refreshing, setRefreshing] = useState(false);
  const [feedback, setFeedback] = useState<{ message: string; failed?: boolean } | null>(null);

  async function handleRefresh() {
    setRefreshing(true);
    setFeedback(null);
    try {
      await refreshSession();
      setFeedback({ message: "工作区状态已刷新。" });
    } catch (error) {
      setFeedback({ message: errorMessage(error, "刷新状态失败。"), failed: true });
    } finally {
      setRefreshing(false);
    }
  }

  return (
    <Card className="p-4 sm:p-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-sm font-semibold">工作区与配额</h2>
        <div className="flex flex-wrap gap-2">
          <Button type="button" size="sm" aria-haspopup="dialog" onClick={() => openBillingDrawer()}>账单与配额</Button>
          <Button type="button" variant="outline" size="sm" disabled={refreshing} onClick={() => void handleRefresh()}>
            {refreshing ? "刷新中…" : "刷新状态"}
          </Button>
        </div>
      </div>
      <dl className="grid gap-4 text-sm sm:grid-cols-2 lg:grid-cols-3">
        <div className="min-w-0">
          <dt className="text-xs text-muted-foreground">工作区</dt>
          <dd className="mt-1 wrap-anywhere font-medium">{tenant.name}</dd>
        </div>
        <div className="min-w-0">
          <dt className="text-xs text-muted-foreground">Slug</dt>
          <dd className="mt-1 font-mono wrap-anywhere">{tenant.slug}</dd>
        </div>
        <div>
          <dt className="text-xs text-muted-foreground">套餐</dt>
          <dd className="mt-1"><Badge variant="secondary">{tenant.plan_tier.toUpperCase()}</Badge></dd>
        </div>
        <div className="min-w-0">
          <dt className="text-xs text-muted-foreground">当前用户</dt>
          <dd className="mt-1 flex flex-wrap items-center gap-1.5">
            <span className="wrap-anywhere">{user?.email ?? "—"}</span>
            {user && <Badge variant="outline" className="capitalize">{user.role}</Badge>}
          </dd>
        </div>
        <div>
          <dt className="text-xs text-muted-foreground">剩余 Tokens</dt>
          <dd className="mt-1 font-mono tabular-nums">{tenant.token_balance.toLocaleString()} tokens</dd>
        </div>
        <div>
          <dt className="text-xs text-muted-foreground">每分钟请求上限</dt>
          <dd className="mt-1 font-mono tabular-nums">{tenant.rpm_limit.toLocaleString()} RPM</dd>
        </div>
      </dl>
      {feedback && (
        <p role={feedback.failed ? "alert" : "status"} className={feedback.failed ? alertClass : "text-xs text-muted-foreground"}>
          {feedback.message}
        </p>
      )}
    </Card>
  );
}

function NewKeySecret({ secret, dismiss }: { secret: string; dismiss: () => void }) {
  const [copied, setCopied] = useState<"key" | "curl" | null>(null);
  const [copyFailed, setCopyFailed] = useState(false);
  const curl = `curl -H "X-API-Key: ${secret}" "${API_BASE}/api/auth/me"`;

  async function copy(kind: "key" | "curl", value: string) {
    setCopied(null);
    setCopyFailed(false);
    try {
      await navigator.clipboard.writeText(value);
      setCopied(kind);
    } catch {
      setCopyFailed(true);
    }
  }

  return (
    <Card className="border border-primary/30 bg-muted/35 p-4 sm:p-5">
      <div className="space-y-1">
        <h2 className="flex items-center gap-2 text-sm font-semibold">
          <KeyRound aria-hidden="true" className="size-4 text-primary" />
          API Key 已生成
        </h2>
        <p role="status" className="text-sm text-muted-foreground">完整密钥仅显示这一次，请立即复制并妥善保存。</p>
      </div>
      <div className="flex flex-wrap items-start gap-2">
        <code className="min-w-0 flex-1 rounded-lg border bg-background px-3 py-2 font-mono break-all">{secret}</code>
        <Button type="button" size="sm" variant="outline" onClick={() => void copy("key", secret)}>
          {copied === "key" ? "已复制" : "复制密钥"}
        </Button>
      </div>
      <div className="space-y-1.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-xs font-medium text-muted-foreground">curl 示例</h3>
          <Button type="button" size="sm" variant="outline" onClick={() => void copy("curl", curl)}>
            {copied === "curl" ? "已复制" : "复制 curl"}
          </Button>
        </div>
        <pre className="rounded-lg border bg-background px-3 py-2 font-mono text-xs break-all whitespace-pre-wrap"><code>{curl}</code></pre>
      </div>
      {copyFailed && <p role="alert" className={alertClass}>无法访问剪贴板，请手动选中并复制。</p>}
      <Button type="button" className="self-start" onClick={dismiss}>我已保存，关闭</Button>
    </Card>
  );
}

function KeyDate({ value }: { value: string | null }) {
  return value ? <time dateTime={value}>{new Date(value).toLocaleString()}</time> : <>—</>;
}

function ApiKeysConsole({ token }: { token: string | null }) {
  const [keys, setKeys] = useState<ApiKeyRecord[]>([]);
  const [loading, setLoading] = useState(true);
  const [listError, setListError] = useState<string | null>(null);
  const [actionError, setActionError] = useState<{ action: "create" | "revoke"; message: string } | null>(null);
  const [name, setName] = useState("");
  const [secret, setSecret] = useState<string | null>(null);
  const [creating, setCreating] = useState(false);
  const [confirmId, setConfirmId] = useState<string | null>(null);
  const [revoking, setRevoking] = useState(false);
  const requestRef = useRef<AbortController | null>(null);
  const busy = loading || creating || revoking;

  const loadKeys = useCallback(async (signal: AbortSignal) => {
    if (signal.aborted || getAccessToken() !== token) return;
    setLoading(true);
    setListError(null);
    try {
      const list = await api.listApiKeys(signal);
      if (!signal.aborted && getAccessToken() === token) setKeys(list);
    } catch (error) {
      if (!signal.aborted) setListError(errorMessage(error, "加载 API Keys 失败。"));
    } finally {
      if (!signal.aborted) setLoading(false);
    }
  }, [token]);

  useEffect(() => {
    const controller = new AbortController();
    requestRef.current = controller;
    void loadKeys(controller.signal);
    return () => controller.abort();
  }, [loadKeys]);

  async function handleCreate(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const signal = requestRef.current?.signal;
    if (!signal || signal.aborted || getAccessToken() !== token || busy || secret) return;
    const trimmed = name.trim();
    if (!trimmed) {
      setActionError({ action: "create", message: "请输入 API Key 名称。" });
      return;
    }
    setActionError(null);
    setCreating(true);
    try {
      const result = await api.createApiKey(trimmed, signal);
      if (signal.aborted || getAccessToken() !== token) return;
      setSecret(result.api_key);
      setName("");
      setKeys((previous) => [result.key, ...previous]);
      await loadKeys(signal);
    } catch (error) {
      if (!signal.aborted) setActionError({ action: "create", message: errorMessage(error, "生成 API Key 失败。") });
    } finally {
      if (!signal.aborted) setCreating(false);
    }
  }

  async function handleRevoke(id: string) {
    const signal = requestRef.current?.signal;
    if (!signal || signal.aborted || getAccessToken() !== token || busy || confirmId !== id) return;
    setActionError(null);
    setRevoking(true);
    try {
      await api.revokeApiKey(id, signal);
      if (signal.aborted || getAccessToken() !== token) return;
      const revokedAt = new Date().toISOString();
      setKeys((previous) => previous.map((key) => key.id === id ? { ...key, revoked_at: revokedAt } : key));
      setConfirmId(null);
      await loadKeys(signal);
    } catch (error) {
      if (!signal.aborted) setActionError({ action: "revoke", message: errorMessage(error, "吊销 API Key 失败。") });
    } finally {
      if (!signal.aborted) setRevoking(false);
    }
  }

  return (
    <>
      <Card className="p-4 sm:p-5">
        <h2 className="text-sm font-semibold">生成 API Key</h2>
        <form noValidate onSubmit={handleCreate} className="flex flex-wrap items-end gap-2">
          <div className="w-full max-w-sm space-y-1.5">
            <label htmlFor="key-name" className="text-xs font-medium">名称</label>
            <Input
              id="key-name"
              name="name"
              autoComplete="off"
              value={name}
              onChange={(event) => setName(event.target.value)}
              maxLength={100}
              required
              disabled={creating || secret !== null}
            />
          </div>
          <Button type="submit" size="sm" disabled={busy || secret !== null}>
            {creating ? "生成中…" : "生成 API Key"}
          </Button>
        </form>
        {actionError?.action === "create" && <p role="alert" className={alertClass}>{actionError.message}</p>}
      </Card>
      {secret && <NewKeySecret secret={secret} dismiss={() => setSecret(null)} />}
      <Card className="p-4 sm:p-5">
        <h2 id="api-key-list" className="text-sm font-semibold">工作区 API Keys</h2>
        {actionError?.action === "revoke" && <p role="alert" className={alertClass}>{actionError.message}</p>}
        {listError && (
          <div className="flex flex-wrap items-center gap-2">
            <p role="alert" className={alertClass}>{listError}</p>
            <Button type="button" variant="outline" size="sm" disabled={busy} onClick={() => {
              if (requestRef.current) void loadKeys(requestRef.current.signal);
            }}>
              重试加载
            </Button>
          </div>
        )}
        {loading && <p role="status" className="text-sm text-muted-foreground">正在加载 API Keys…</p>}
        {!loading && !listError && keys.length === 0 && <p className="text-sm text-muted-foreground">此工作区暂无 API Key。</p>}
        {keys.length > 0 && (
          <div
            role="region"
            aria-labelledby="api-key-list"
            tabIndex={0}
            className="max-h-[min(32rem,70vh)] overflow-auto rounded-lg border focus-visible:outline-2 focus-visible:outline-ring"
          >
            <table className="w-full min-w-max border-separate border-spacing-0 text-left text-xs">
              <thead className="sticky top-0 z-10 bg-card text-muted-foreground">
                <tr>
                  {["名称", "密钥前缀", "状态", "创建时间", "最后使用", "操作"].map((heading) => (
                    <th key={heading} scope="col" className={`${cellClass} border-b font-medium`}>{heading}</th>
                  ))}
                </tr>
              </thead>
              <tbody className="[&_tr:not(:last-child)>*]:border-b">
                {keys.map((key) => (
                  <tr key={key.id}>
                    <th scope="row" className={`${cellClass} sticky left-0 max-w-48 bg-card wrap-anywhere font-medium`}>{key.name}</th>
                    <td className={`${cellClass} font-mono`}>{key.key_prefix}...</td>
                    <td className={cellClass}>
                      <Badge variant={key.revoked_at ? "outline" : "secondary"}>{key.revoked_at ? "已吊销" : "生效中"}</Badge>
                    </td>
                    <td className={`${cellClass} whitespace-nowrap tabular-nums`}><KeyDate value={key.created_at} /></td>
                    <td className={`${cellClass} whitespace-nowrap tabular-nums`}><KeyDate value={key.last_used_at} /></td>
                    <td className={cellClass}>
                      {!key.revoked_at && (
                        <div className="flex items-center gap-1">
                          <Button
                            type="button"
                            variant={confirmId === key.id ? "destructive" : "ghost"}
                            size="sm"
                            disabled={busy}
                            onClick={() => {
                              if (confirmId === key.id) {
                                void handleRevoke(key.id);
                              } else {
                                setActionError(null);
                                setConfirmId(key.id);
                              }
                            }}
                          >
                            {confirmId === key.id ? (revoking ? "吊销中…" : "确认吊销") : "吊销"}
                          </Button>
                          {confirmId === key.id && (
                            <Button type="button" variant="ghost" size="sm" disabled={revoking} onClick={() => setConfirmId(null)}>取消</Button>
                          )}
                        </div>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>
    </>
  );
}

export default function ApiKeysPage() {
  const auth = useAuth();
  const canManage = auth.user?.role === "owner" || auth.user?.role === "admin";

  return (
    <div className="flex min-h-screen flex-col bg-background text-foreground">
      <header className="flex min-h-13 flex-wrap items-center justify-between gap-2 border-b px-4 py-1.5">
        <div className="flex flex-wrap items-center gap-2">
          <Link href="/" className={buttonVariants({ variant: "ghost", size: "sm" })}>
            <ArrowLeft aria-hidden="true" className="size-3.5" />
            返回工作台
          </Link>
          <h1 className="text-sm font-semibold">Settings · API Keys</h1>
        </div>
        <WorkspaceAuthBar />
      </header>

      <main className="mx-auto w-full max-w-5xl space-y-4 px-4 py-6 sm:px-6">
        <QuotaBanner />
        {auth.status === "loading" || auth.isRedirecting ? (
          <p role="status" className="text-sm text-muted-foreground">
            {auth.isRedirecting && "正在前往登录页面…"}
            {!auth.isRedirecting && (auth.restoreFailed ? "暂时无法验证会话，请重试。" : "正在验证会话…")}
          </p>
        ) : auth.status === "authenticated" && auth.tenant ? (
          <>
            <WorkspaceQuota
              key={`quota-${auth.authRevision}`}
              tenant={auth.tenant}
              user={auth.user}
              refreshSession={auth.refreshSession}
            />
            {canManage ? (
              <ApiKeysConsole key={`keys-${auth.authRevision}`} token={auth.token} />
            ) : (
              <Card className="p-4 sm:p-5">
                <h2 className="text-sm font-semibold">API Key 管理权限</h2>
                <p className="text-sm text-muted-foreground">仅工作区 Owner 或 Admin 可以生成、查看和吊销 API Keys。</p>
              </Card>
            )}
          </>
        ) : (
          <Card className="items-start p-4 sm:p-5">
            <h2 className="text-sm font-semibold">登录后管理 API Keys</h2>
            <p className="text-sm text-muted-foreground">请登录以查看工作区配额和管理 API Keys。</p>
            <Link href="/login?next=/settings/api-keys" className={buttonVariants({ size: "sm" })}>
              登录 / 注册
            </Link>
          </Card>
        )}
      </main>
    </div>
  );
}
