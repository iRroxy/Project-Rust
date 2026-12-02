"use client";

import { useEffect, useRef, useState } from "react";
import { ChevronLeft, ChevronRight, FlaskConical, RefreshCw, Wallet, X } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { api, isDevBillingWebhookAvailable } from "@/lib/api";
import { getAccessToken } from "@/lib/auth-storage";
import type {
  BillingIntentRecord,
  BillingSummaryResponse,
  TokenLedgerEntryType,
  TokenLedgerPage,
} from "@/types/api";

const PAGE_SIZE = 10;
const entryTypes = ["purchase", "commit", "reserve", "refund", "grant", "adjustment"] as const;
const packageNames: Record<string, string> = {
  topup_100k: "Token 充值包",
  pro_monthly: "Pro 套餐",
  enterprise_pack: "Enterprise 套餐",
};
const intentStatuses: Record<string, string> = { pending: "待到账", completed: "已到账" };
const number = new Intl.NumberFormat("zh-CN");
const signedNumber = new Intl.NumberFormat("zh-CN", { signDisplay: "exceptZero" });
const date = new Intl.DateTimeFormat("zh-CN", { dateStyle: "medium", timeStyle: "short" });
const errorStyle = "rounded-lg border border-destructive/25 bg-destructive/10 px-3 py-2 text-sm text-destructive";

type ReadResult<T> = { value: T; error?: never } | { value?: never; error: string };

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : "请稍后重试。";
}

function read<T>(request: Promise<T>): Promise<ReadResult<T>> {
  return request.then((value) => ({ value }), (error: unknown) => ({ error: errorMessage(error) }));
}

function price(amountCents: number, currency: string): string {
  return new Intl.NumberFormat("zh-CN", {
    style: "currency",
    currency: currency.toUpperCase(),
    currencyDisplay: "code",
  }).format(amountCents / 100);
}

function BillingOverview({ summary }: { summary: BillingSummaryResponse }) {
  const { ledger_summary: ledger } = summary;
  const metrics = [
    { label: "累计赠送", value: ledger.total_granted },
    { label: "累计充值", value: ledger.total_purchased },
    { label: "累计消耗", value: ledger.total_spent },
    { label: "总流水数", value: ledger.total_entries },
  ];
  return (
    <section aria-label="当前配额" className="overflow-hidden rounded-xl border bg-card">
      <div className="flex flex-wrap items-start justify-between gap-x-5 gap-y-3 bg-muted/35 p-4 sm:p-5">
        <div className="min-w-0 space-y-2">
          <div className="flex flex-wrap items-center gap-2">
            <h3 className="wrap-anywhere text-sm font-medium">{summary.name}</h3>
            <Badge variant="secondary" className="uppercase">{summary.plan_tier}</Badge>
          </div>
          <div className="text-xs text-muted-foreground">可用余额</div>
          <p className="flex flex-wrap items-baseline gap-x-2">
            <span className="text-3xl font-semibold tracking-tight tabular-nums">{number.format(summary.token_balance)}</span>
            <span className="text-xs text-muted-foreground">Tokens</span>
          </p>
        </div>
        <div className="space-y-2 sm:text-right">
          <Badge variant="outline" className={summary.reconciled
            ? "border-emerald-600/25 text-emerald-700 dark:text-emerald-300"
            : "border-amber-600/30 text-amber-800 dark:text-amber-300"}>
            {summary.reconciled ? "账实一致" : "余额待核对"}
          </Badge>
          <p className="text-xs text-muted-foreground tabular-nums">
            {number.format(summary.rpm_limit)} RPM · {number.format(summary.rate_limit_window_secs)} 秒窗口
          </p>
        </div>
      </div>
      <dl className="grid grid-cols-2 gap-3 border-t p-4 sm:grid-cols-4 sm:p-5">
        {metrics.map(({ label, value }) => (
          <div key={label} className="space-y-1">
            <dt className="text-xs text-muted-foreground">{label}</dt>
            <dd className="wrap-anywhere text-sm font-medium tabular-nums">{number.format(value)}</dd>
          </div>
        ))}
      </dl>
    </section>
  );
}

interface BillingDrawerProps {
  open: boolean;
  selectedPackageId?: string;
  onClose: () => void;
  token: string | null;
  canManage: boolean;
  billingRevision: number;
  refreshBilling: (creditConfirmed?: boolean) => Promise<void>;
}

export function BillingDrawer({
  open, selectedPackageId, onClose, token, canManage, billingRevision, refreshBilling,
}: BillingDrawerProps) {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const pointerOnBackdrop = useRef(false);
  const actionController = useRef<AbortController | null>(null);
  const intentKeys = useRef(new Map<string, string>());
  const [overview, setOverview] = useState<{
    revision: number;
    summary: ReadResult<BillingSummaryResponse>;
    intents: ReadResult<BillingIntentRecord[]>;
  } | null>(null);
  const [ledgerResult, setLedgerResult] = useState<{
    query: string;
    result: ReadResult<TokenLedgerPage>;
  } | null>(null);
  const [filter, setFilter] = useState<TokenLedgerEntryType | "">("");
  const [offset, setOffset] = useState(0);
  const [busy, setBusy] = useState<string | null>(null);
  const [notice, setNotice] = useState<{ message: string; failed?: boolean } | null>(null);

  const query = `${billingRevision}:${filter}:${offset}`;
  const ledger = ledgerResult?.query === query ? ledgerResult.result : null;
  const overviewLoading = overview?.revision !== billingRevision;
  const summary = overview?.summary.value;
  const intents = canManage ? overview?.intents.value : undefined;
  const demoAvailable = isDevBillingWebhookAvailable();
  const plans = summary?.plans ?? [];
  const selectedPlan = plans.find((plan) => plan.package_id === selectedPackageId);
  const displayedPlans = selectedPlan ? [selectedPlan, ...plans.filter((plan) => plan !== selectedPlan)] : plans;

  useEffect(() => {
    if (!open) return;
    const dialog = dialogRef.current;
    dialog?.showModal();
    return () => dialog?.close();
  }, [open]);

  useEffect(() => () => actionController.current?.abort(), []);

  useEffect(() => {
    if (!open || token !== getAccessToken()) return;
    const controller = new AbortController();
    const { signal } = controller;
    void Promise.all([
      read(api.getBillingSummary(signal)),
      canManage ? read(api.listBillingIntents(20, signal)) : Promise.resolve({ value: [] }),
    ]).then(([summary, intents]) => {
      if (!signal.aborted && token === getAccessToken()) {
        setOverview({ revision: billingRevision, summary, intents });
      }
    });
    return () => controller.abort();
  }, [open, token, canManage, billingRevision]);

  useEffect(() => {
    if (!open || token !== getAccessToken()) return;
    const controller = new AbortController();
    const { signal } = controller;
    void read(api.getBillingLedger({ limit: PAGE_SIZE, offset, entry_type: filter || undefined }, signal))
      .then((result) => {
        if (!signal.aborted && token === getAccessToken()) setLedgerResult({ query, result });
      });
    return () => controller.abort();
  }, [open, token, filter, offset, query]);

  async function runAction(id: string, action: (signal: AbortSignal) => Promise<void>) {
    if (actionController.current || token !== getAccessToken()) return;
    const controller = new AbortController();
    actionController.current = controller;
    setBusy(id);
    setNotice(null);
    try {
      await action(controller.signal);
    } catch (error) {
      if (!controller.signal.aborted && token === getAccessToken()) {
        setNotice({ message: errorMessage(error), failed: true });
      }
    } finally {
      actionController.current = null;
      if (!controller.signal.aborted) setBusy(null);
    }
  }

  function createIntent(packageId: string) {
    if (!canManage) return;
    void runAction(packageId, async (signal) => {
      const key = intentKeys.current.get(packageId) ?? crypto.randomUUID();
      intentKeys.current.set(packageId, key);
      const { intent, replayed } = await api.createBillingIntent(packageId, key, signal);
      if (signal.aborted || token !== getAccessToken()) return;
      intentKeys.current.delete(packageId);
      setOverview((current) => current && {
        ...current,
        intents: { value: [intent, ...(current.intents.value ?? []).filter((item) => item.id !== intent.id)].slice(0, 20) },
      });
      setNotice({ message: replayed ? "已取回此笔计费意图。" : "计费意图已创建。请在近期意图中查看到账状态。" });
    });
  }

  function simulateWebhook(intent: BillingIntentRecord) {
    if (!canManage || !demoAvailable || intent.status !== "pending") return;
    void runAction(intent.id, async (signal) => {
      const result = await api.simulateDevBillingWebhook(intent, signal);
      if (signal.aborted || token !== getAccessToken()) return;
      const credited = result.intent_status === "completed";
      await refreshBilling(credited);
      if (signal.aborted || token !== getAccessToken()) return;
      setNotice({ message: result.duplicate ? "此笔到账事件已处理，账单已刷新。" : "模拟到账完成，工作区配额已刷新。" });
    });
  }

  return (
    <dialog
      ref={dialogRef}
      aria-labelledby="billing-drawer-title"
      onCancel={(event) => {
        event.preventDefault();
        onClose();
      }}
      onPointerDown={(event) => { pointerOnBackdrop.current = event.target === event.currentTarget; }}
      onClick={(event) => {
        if (pointerOnBackdrop.current && event.target === event.currentTarget) onClose();
        pointerOnBackdrop.current = false;
      }}
      className="fixed inset-y-0 right-0 left-auto m-0 h-dvh max-h-none w-full max-w-none overflow-hidden border-l bg-background p-0 text-foreground shadow-2xl backdrop:bg-black/40 backdrop:backdrop-blur-[1px] sm:max-w-[44rem] motion-safe:open:animate-in motion-safe:open:slide-in-from-right motion-safe:open:duration-200"
    >
      <div className="flex h-full min-h-0 flex-col">
        <header className="flex shrink-0 items-center justify-between gap-3 border-b bg-muted/30 px-4 py-3 sm:px-6">
          <h2 id="billing-drawer-title" className="flex items-center gap-2 text-base font-semibold">
            <Wallet aria-hidden="true" className="size-4 text-primary" />
            账单与配额
          </h2>
          <Button type="button" size="icon" variant="ghost" aria-label="关闭账单抽屉" onClick={onClose}>
            <X aria-hidden="true" className="size-4" />
          </Button>
        </header>
        <div className="min-h-0 flex-1 space-y-6 overflow-y-auto overscroll-contain p-4 sm:p-6">
          <div className="flex flex-wrap items-center justify-between gap-2">
            {overviewLoading && <p role="status" className="text-xs text-muted-foreground">正在加载账单…</p>}
            <Button type="button" variant="outline" size="sm" className="ml-auto" disabled={busy !== null} onClick={() => {
              void runAction("refresh", () => refreshBilling());
            }}>
              <RefreshCw aria-hidden="true" className="size-3.5" />
              {busy === "refresh" ? "正在刷新…" : "刷新到账状态"}
            </Button>
          </div>
          {notice && <p role={notice.failed ? "alert" : "status"} className={notice.failed ? errorStyle : "text-sm text-muted-foreground"}>{notice.message}</p>}
          {!overviewLoading && overview?.summary.error && <p role="alert" className={errorStyle}>加载账单失败。{overview.summary.error}</p>}
          {summary && <BillingOverview summary={summary} />}

          <section aria-labelledby="billing-plans" className="space-y-3">
            <h3 id="billing-plans" className="text-sm font-semibold">充值与升级</h3>
            {!canManage && <p className="text-sm text-muted-foreground">仅工作区所有者（Owner）或管理员（Admin）可创建计费意图。请联系他们办理充值或升级。</p>}
            {!demoAvailable && (
              <p className="rounded-lg border bg-muted/35 px-3 py-2 text-sm">
                创建意图只会登记待到账记录。请联系销售安排付款，支付服务商的签名 Webhook 确认后才会入账或升级。
              </p>
            )}
            {summary && (
              <div className="grid gap-2 sm:grid-cols-3">
                {displayedPlans.map((plan) => (
                  <article key={plan.package_id} className={`flex flex-col gap-3 rounded-xl border bg-card p-3.5 ${plan === selectedPlan ? "border-primary bg-primary/5" : ""}`}>
                    <h4 className="text-xs font-medium">{packageNames[plan.package_id] ?? plan.name}</h4>
                    {plan === selectedPlan && <Badge variant="secondary">已选套餐</Badge>}
                    <p className="text-lg font-semibold tracking-tight tabular-nums">{price(plan.amount_cents, plan.currency)}</p>
                    <p className="text-xs leading-5 text-muted-foreground tabular-nums">
                      +{number.format(plan.tokens_to_grant)} Tokens<br />
                      {number.format(plan.rpm_limit)} RPM
                    </p>
                    {canManage && (
                      <Button type="button" size="sm" variant="outline" className="mt-auto"
                        aria-label={`为${packageNames[plan.package_id] ?? plan.name}创建计费意图`}
                        disabled={busy !== null || overviewLoading} onClick={() => createIntent(plan.package_id)}>
                        {busy === plan.package_id ? "正在创建…" : plan.package_id === "topup_100k" ? "创建充值意图" : "创建升级意图"}
                      </Button>
                    )}
                  </article>
                ))}
              </div>
            )}
          </section>

          {canManage && (
            <section aria-labelledby="billing-intents" className="space-y-3">
              <h3 id="billing-intents" className="text-sm font-semibold">近期计费意图</h3>
              {!overviewLoading && overview?.intents.error && <p role="alert" className={errorStyle}>加载计费意图失败。{overview.intents.error}</p>}
              {intents?.length === 0 && <p className="text-sm text-muted-foreground">暂无计费意图。</p>}
              {demoAvailable && intents?.some((intent) => intent.status === "pending") && (
                <p className="text-xs text-muted-foreground">Dev 模拟仅用于本地演示，不会发起实际付款。</p>
              )}
              {intents && intents.length > 0 && (
                <ul className="divide-y rounded-xl border bg-card">
                  {intents.map((intent) => (
                    <li key={intent.id} className="flex flex-wrap items-center justify-between gap-2.5 p-3">
                      <div className="min-w-0 space-y-1.5">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="text-sm font-medium">{packageNames[intent.package_id] ?? intent.package_id}</span>
                          <Badge variant={intent.status === "pending" ? "outline" : "secondary"}>
                            {intentStatuses[intent.status] ?? intent.status}
                          </Badge>
                        </div>
                        <p className="text-xs text-muted-foreground tabular-nums">
                          {price(intent.amount_cents, intent.currency)} · <time dateTime={intent.created_at}>{date.format(new Date(intent.created_at))}</time>
                        </p>
                      </div>
                      {demoAvailable && intent.status === "pending" && (
                        <Button type="button" size="sm" variant="secondary" disabled={busy !== null || overviewLoading}
                          onClick={() => simulateWebhook(intent)}>
                          <FlaskConical aria-hidden="true" className="size-3.5" />
                          {busy === intent.id ? "正在模拟…" : "模拟 Webhook 入账 (Dev)"}
                        </Button>
                      )}
                    </li>
                  ))}
                </ul>
              )}
            </section>
          )}

          <section aria-labelledby="billing-ledger" className="space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 id="billing-ledger" className="text-sm font-semibold">Token 账本</h3>
              <label className="flex items-center gap-2 text-xs text-muted-foreground">
                流水类型
                <select value={filter} className="h-8 rounded-md border bg-background px-2 text-foreground focus-visible:outline-2 focus-visible:outline-ring"
                  onChange={(event) => {
                    const value = event.target.value;
                    setFilter(entryTypes.find((type) => type === value) ?? "");
                    setOffset(0);
                  }}>
                  <option value="">全部</option>
                  {entryTypes.map((type) => <option key={type}>{type}</option>)}
                </select>
              </label>
            </div>
            {!ledger && <p role="status" className="text-sm text-muted-foreground">正在加载流水…</p>}
            {ledger?.error && <p role="alert" className={errorStyle}>加载流水失败。{ledger.error}</p>}
            {ledger?.value && <BillingLedger page={ledger.value} onPageChange={setOffset} />}
          </section>
        </div>
      </div>
    </dialog>
  );
}

function BillingLedger({ page, onPageChange }: { page: TokenLedgerPage; onPageChange: (offset: number) => void }) {
  return (
    <>
      {page.items.length > 0 ? (
        <div role="region" aria-label="Token 流水明细" tabIndex={0}
          className="overflow-x-auto rounded-lg border focus-visible:outline-2 focus-visible:outline-ring">
          <table className="w-full text-left text-xs tabular-nums [&_td]:px-2.5 [&_td]:py-2">
            <thead className="border-b bg-muted/50 text-muted-foreground">
              <tr>
                {["类型", "变动", "余额", "关联 ID", "时间"].map((label) => (
                  <th key={label} scope="col" className="px-2.5 py-2 font-medium whitespace-nowrap">{label}</th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y">
              {page.items.map((entry) => (
                <tr key={entry.id}>
                  <td><Badge variant="outline" className="font-mono">{entry.entry_type}</Badge></td>
                  <td className={entry.delta > 0 ? "text-emerald-700 dark:text-emerald-300" : ""}>{signedNumber.format(entry.delta)}</td>
                  <td>{number.format(entry.balance_after)}</td>
                  <td className="min-w-28 font-mono wrap-anywhere text-muted-foreground">{entry.reference_id ?? "—"}</td>
                  <td className="min-w-24 text-muted-foreground">
                    <time dateTime={entry.created_at}>{date.format(new Date(entry.created_at))}</time>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : <p className="text-sm text-muted-foreground">当前筛选条件下暂无流水。</p>}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <p className="text-xs text-muted-foreground tabular-nums">
          {page.items.length > 0 ? `${page.offset + 1}–${page.offset + page.items.length} / ` : ""}
          共 {number.format(page.total)} 条
        </p>
        <div className="flex gap-2">
          <Button type="button" size="sm" variant="outline" disabled={page.offset === 0}
            onClick={() => onPageChange(Math.max(0, page.offset - page.limit))}>
            <ChevronLeft aria-hidden="true" className="size-3.5" /> 上一页
          </Button>
          <Button type="button" size="sm" variant="outline" disabled={!page.has_more} onClick={() => onPageChange(page.offset + page.limit)}>
            下一页 <ChevronRight aria-hidden="true" className="size-3.5" />
          </Button>
        </div>
      </div>
    </>
  );
}
