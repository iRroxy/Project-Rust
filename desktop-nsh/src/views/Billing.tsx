import { computed, List, signal, Text, View } from "nsh";
import { Badge, Button, Card, Filter } from "../ui/controls";
import { FadeIn } from "../ui/motion";
import { ledgerTypes, tokens, topUpTokens, upgradeTokens, type Workspace } from "../workspace";

const filters = [
  { value: "all", title: "全部类型" },
  ...Object.entries(ledgerTypes).map(([value, title]) => ({ value, title })),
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
  const filter = signal("all");
  const entries = computed(() => workspace.account().ledger.filter((entry) => filter() === "all" || entry.type === filter()));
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
            <Text class="text-xs text-muted-foreground">增加可用额度，保留当前套餐和 RPM。</Text>
            <View class="self-start"><Button label={`模拟充值 +${tokens(topUpTokens)}`} icon="plus" variant="outline" size="compact" onPress={workspace.topUp} /></View>
          </Card>
        </View>
        <View class="min-w-0 flex-1">
          <Card variant="accent">
            <Text role="header" class="text-base font-semibold text-foreground">PRO 套餐</Text>
            <Text class="text-xs text-foreground">{`增加 ${tokens(upgradeTokens)} Token，请求上限提高到 120 RPM。`}</Text>
            <View class="self-start"><Button label={workspace.account().tier === "PRO" ? "已升级 PRO" : "升级 PRO"} variant="primary" size="compact" disabled={workspace.account().tier === "PRO"} onPress={workspace.upgrade} /></View>
          </Card>
        </View>
      </View>
      <View class="min-h-0 flex-1 overflow-hidden rounded-(--radius-panel) border border-border bg-card">
        <View class="shrink-0 flex-row items-end justify-between gap-3 border-b border-border px-4 py-3">
          <View class="gap-1">
            <View class="flex-row items-center gap-2">
              <Text role="header" class="text-base font-semibold text-foreground">Token 账本</Text>
              <Badge label={workspace.reconciled() ? "账实一致" : "账实不一致"} tone={workspace.reconciled() ? "positive" : "caution"} dot />
            </View>
            <Text class="text-xs text-muted-foreground">{`显示 ${entries().length} 笔 · 共 ${workspace.account().ledger.length} 笔`}</Text>
          </View>
          <Filter label="账本类型" items={filters} value={filter()} onChange={filter.set} />
        </View>
        <FadeIn revision={`${filter()}|${workspace.account().ledger.length}`}>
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
                <View class="w-24 items-start"><Badge label={ledgerTypes[entry().type]} tone={entry().delta > 0 ? "positive" : "neutral"} /></View>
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
      </View>
    </View>
  );
}
