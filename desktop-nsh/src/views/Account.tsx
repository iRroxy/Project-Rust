import { Scroll, signal, Text, View } from "nsh";
import type { BackendStatus } from "../backend";
import { Badge, Button, Card, Input, Segmented } from "../ui/controls";
import type { Workspace } from "../workspace";

const modes = ["邮箱登录", "注册工作区", "API Key 连接"] as const;

export function Account(props: { workspace: Workspace; status: BackendStatus }) {
  const workspace = props.workspace;
  const mode = signal<typeof modes[number]>(modes[0]);
  const email = signal("");
  const password = signal("");
  const tenantName = signal("");
  const apiKey = signal("");
  const isKey = () => mode() === "API Key 连接";
  const isRegistration = () => mode() === "注册工作区";
  const me = workspace.identity;
  const canConnect = () => !workspace.busy() && (isKey()
    ? !!apiKey().trim()
    : !!email().trim() && !!password() && (!isRegistration() || !!tenantName().trim()));

  function changeMode(value: typeof modes[number]) {
    mode.set(value);
    password.set("");
    apiKey.set("");
    workspace.connectionError.set(null);
  }

  function connect() {
    if (!canConnect()) return;
    if (isKey()) {
      void workspace.connect({ mode: "key", key: apiKey().trim() });
    } else if (isRegistration()) {
      void workspace.connect({ mode: "register", email: email().trim(), password: password(), tenantName: tenantName().trim() });
    } else {
      void workspace.connect({ mode: "login", email: email().trim(), password: password() });
    }
    password.set("");
    apiKey.set("");
  }

  return (
    <Scroll class="min-h-0 flex-1" contentClass="gap-3">
      <Card>
        <View class="flex-row items-center justify-between gap-3">
          <Text role="header" class="text-base font-semibold text-foreground">本地 SaaS 后端</Text>
          <Badge
            label={props.status === "checking" ? "检查中" : props.status === "online" ? "在线" : "不可达"}
            tone={props.status === "online" ? "positive" : props.status === "offline" ? "caution" : "neutral"}
            dot
          />
        </View>
        <Text class="font-mono text-sm text-muted-foreground">http://127.0.0.1:3000</Text>
      </Card>
      <If when={!workspace.authenticated()}>
        <Card>
          <View class="self-start"><Segmented options={modes} value={mode()} onChange={changeMode} /></View>
          <If when={!isKey()}>
            <Input label="邮箱" placeholder="you@example.com" value={email()} onChange={email.set} readonly={workspace.busy()} />
            <Input label="密码" placeholder="输入密码" value={password()} onChange={password.set} masked readonly={workspace.busy()} onSubmit={connect} />
          </If>
          <If when={isRegistration()}>
            <Input label="工作区名称" placeholder="输入工作区名称" value={tenantName()} onChange={tenantName.set} readonly={workspace.busy()} onSubmit={connect} />
          </If>
          <If when={isKey()}>
            <Input label="API Key" placeholder="输入工作区 API Key" value={apiKey()} onChange={apiKey.set} masked readonly={workspace.busy()} onSubmit={connect} />
          </If>
          <View class="self-start">
            <Button label={workspace.busy() ? "正在连接…" : "连接"} testID="connect" variant="primary" onPress={connect} disabled={!canConnect()} busy={workspace.busy()} />
          </View>
        </Card>
      </If>
      <If when={workspace.authenticated()}>
        <Card>
          <View class="flex-row items-center gap-2">
            <Text role="header" class="text-base font-semibold text-foreground">{me()?.tenant.name}</Text>
            <Badge label={workspace.account().tier} tone="accent" />
          </View>
          <Text class="font-mono text-sm text-muted-foreground">{`工作区 ID ${me()?.tenant.id ?? ""}`}</Text>
          <Text class="text-sm text-foreground">{`凭据 ${workspace.credentialKind() ?? ""}`}</Text>
          <If when={me()?.user}>
            <Text class="text-sm text-foreground">{`邮箱 ${me()?.user?.email}`}</Text>
            <Text class="text-sm text-foreground">{`角色 ${me()?.user?.role}`}</Text>
          </If>
          <View class="flex-row gap-2">
            <Button label="同步工作区" icon="refresh" variant="outline" disabled={workspace.busy()} onPress={workspace.sync} />
            <Button label="退出登录" onPress={workspace.signOut} />
          </View>
        </Card>
      </If>
      <If when={workspace.connectionError()}>
        <Text role="alert" class="text-sm text-destructive">{workspace.connectionError()}</Text>
      </If>
    </Scroll>
  );
}
