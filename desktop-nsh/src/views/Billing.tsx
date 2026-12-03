import { computed, List, signal, Text, View } from "nsh";
import { Badge, Button, Card, Filter } from "../ui/controls";
import { FadeIn } from "../ui/motion";
import { ledgerTypes, tokens, topUpTokens, upgradeTokens, type Workspace } from "../workspace";

const allTypes = { value: "all", title: "全部类型" };
const demoFilters = [
  allTypes,
  ...Object.entries(ledgerTypes).map(([value, title]) => ({ value, title })),
];
const saasLedgerTypes: Record<string, string> = {
  grant: "发放", reserve: "预留", commit: "扣费", refund: "退款", purchase: "购买", adjustment: "调整",
};
const saasFilters = [
  allTypes,
  ...Object.entries(saasLedgerTypes).map(([value, title]) => ({ value, title })),
];

function Metric(props: { label: string; value: string; testID?: string }) {
  return (
    <View class="min-w-0 flex-1">
      <Card>
        <Text class="text-xs font-medium text-muted-foreground">{props.label}</Text>
        <Text testID={props.testID} class="font-mono text-2xl font-semibold text-foreground">{props.value}</Text>
      </Card>
    </View>
  );
}

export function Billing(props: { workspace: Workspace }) {
  const workspace = props.workspace;
  const demoFilter = signal("all");
  const filter = () => workspace.authenticated() ? workspace.ledgerFilter() : demoFilter();
  const changeFilter = (value: string) => {
    if (workspace.authenticated()) void workspace.filterLedger(value);
    else demoFilter.set(value);
  };
  const typeLabel = (type: string) => (workspace.authenticated() ? saasLedgerTypes[type] : ledgerTypes[type as keyof typeof ledgerTypes]) ?? type;
  const entries = computed(() => {
    const { ledger } = workspace.account();
    return workspace.authenticated() || demoFilter() === "all" ? ledger : ledger.filter((entry) => entry.type === demoFilter());
  });
  const page = () => workspace.account().ledgerPage;
  const ledgerCount = () => {
    const pagination = page();
    const visible = entries().length;
    if (!pagination) return `显示 ${visible} 笔 · 共 ${workspace.account().ledger.length} 笔`;
    if (!visible) return "0 笔记录";
    return `第 ${pagination.offset + 1}–${pagination.offset + visible} 笔 · 共 ${pagination.total} 笔`;
  };
  const reconciliationLabel = () => workspace.reconciled() === undefined ? "等待对账数据"
    : workspace.reconciled() ? "账实一致" : "账实不一致";
  const pending = () => workspace.intent()?.status === "pending";
  return (
    <View class="min-h-0 flex-1 gap-3">
      <View class="shrink-0 flex-row gap-3">
        <Metric label="工作区套餐" value={workspace.account().tier} testID="tier" />
        <Metric label="Token 余额" value={tokens(workspace.account().balance)} testID="billing-balance" />
        <Metric label="每分钟请求上限" value={`${workspace.rpm()} RPM`} testID="rpm" />
      </View>
      <View class="shrink-0 flex-row gap-3">
        <View class="min-w-0 flex-1">
          <Card>
            <Text role="header" class="text-base font-semibold text-foreground">Token 充值包</Text>
            <Text class="text-xs text-muted-foreground">{workspace.authenticated() ? "创建充值意向，等待后端结算。" : "增加可用额度，保留当前套餐和 RPM。"}</Text>
            <View class="self-start"><Button label={workspace.authenticated() ? "充值 100,000 Token" : `模拟充值 +${tokens(topUpTokens)}`} icon="plus" variant="outline" size="compact" onPress={workspace.topUp} disabled={workspace.busy()} /></View>
          </Card>
        </View>
        <View class="min-w-0 flex-1">
          <Card variant="accent">
            <Text role="header" class="text-base font-semibold text-foreground">PRO 套餐</Text>
            <Text class="text-xs text-foreground">{workspace.authenticated() ? "创建 PRO 套餐意向，等待后端结算。" : `增加 ${tokens(upgradeTokens)} Token，请求上限提高到 120 RPM。`}</Text>
            <View class="self-start"><Button label={workspace.account().tier === "PRO" ? "已升级 PRO" : "升级 PRO"} variant="primary" size="compact" disabled={workspace.busy() || workspace.account().tier === "PRO"} onPress={workspace.upgrade} /></View>
          </Card>
        </View>
      </View>
      <If when={workspace.intent()}>
        <Text class="text-sm text-foreground">{`intent_id ${workspace.intent()?.id} · ${workspace.intent()?.status}`}</Text>
        <If when={pending()}>
          <Text class="text-xs text-muted-foreground">等待支付渠道通过 /api/webhooks/billing 结算，结算后可刷新账本。</Text>
        </If>
      </If>
      <If when={workspace.billingError()}>
        <Text role="alert" class="text-sm text-destructive">{workspace.billingError()}</Text>
      </If>
      <View class="min-h-0 flex-1 overflow-hidden rounded-(--radius-panel) border border-border bg-card">
        <View class="shrink-0 flex-row items-end justify-between gap-3 border-b border-border px-4 py-3">
          <View class="gap-1">
            <View class="flex-row items-center gap-2">
              <Text role="header" class="text-base font-semibold text-foreground">Token 账本</Text>
              <Badge label={reconciliationLabel()} tone={workspace.reconciled() === undefined ? "neutral" : workspace.reconciled() ? "positive" : "caution"} dot />
            </View>
            <Text class="text-xs text-muted-foreground">{ledgerCount()}</Text>
          </View>
          <If when={workspace.authenticated()}>
            <Button label="刷新账本" icon="refresh" size="compact" variant="outline" disabled={workspace.busy()} onPress={workspace.refreshBilling} />
          </If>
          <Filter label="账本类型" items={workspace.authenticated() ? saasFilters : demoFilters} value={filter()} onChange={changeFilter} disabled={workspace.authenticated() && workspace.busy()} />
        </View>
        <FadeIn revision={`${filter()}|${page()?.offset ?? 0}|${entries().length}`}>
          <List
            class="min-h-0 flex-1"
            testID="ledger"
            each={entries()}
            keyExtractor={(entry) => entry.id}
            estimatedItemSize={64}
            empty={<Text class="p-5 text-sm text-muted-foreground">该类型暂无记录。</Text>}
          >
            {(entry) => (
              <View class="min-h-16 flex-row items-center gap-3 border-b border-border px-4 py-2">
                <View class="w-24 items-start"><Badge label={typeLabel(entry().type)} tone={entry().delta > 0 ? "positive" : "neutral"} /></View>
                <View class="min-w-0 flex-1 gap-0.5">
                  <Text class="text-sm font-medium text-foreground">{entry().label}</Text>
                  <Text class="font-mono text-xs text-muted-foreground">{entry().time}</Text>
                </View>
                <View class="w-36 items-end gap-0.5">
                  <Text class={entry().delta > 0 ? "font-mono text-sm font-semibold text-positive" : "font-mono text-sm font-semibold text-foreground"}>
                    {`${entry().delta > 0 ? "+" : ""}${tokens(entry().delta)}`}
                  </Text>
                  <Text class="text-xs text-muted-foreground">{`余额 ${tokens(entry().balance)}`}</Text>
                </View>
              </View>
            )}
          </List>
        </FadeIn>
        <If when={(page()?.offset ?? 0) > 0 || page()?.hasMore}>
          <View class="shrink-0 flex-row justify-end gap-2 border-t border-border px-4 py-2">
            <Button label="上一页" size="compact" variant="outline" disabled={workspace.busy() || !page()?.offset} onPress={() => workspace.changeLedgerPage(-1)} />
            <Button label="下一页" size="compact" variant="outline" disabled={workspace.busy() || !page()?.hasMore} onPress={() => workspace.changeLedgerPage(1)} />
          </View>
        </If>
      </View>
    </View>
  );
}
