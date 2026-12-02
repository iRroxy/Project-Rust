import { cleanup, colorScheme, mount, setColorScheme, signal, Text, View } from "nsh";
import { currentWindow, isAvailable, Menu, Window, type MenuItem } from "nsh/desktop";
import type { ViewRef } from "nsh";
import { probeBackend, type BackendStatus } from "./src/backend";
import { Chat } from "./src/views/Chat";
import { Documents } from "./src/views/Documents";
import { Billing } from "./src/views/Billing";
import { Account } from "./src/views/Account";
import { Badge, Button, SidebarItem } from "./src/ui/controls";
import { Icon } from "./src/ui/Icon";
import { FadeIn, motion, transition } from "./src/ui/motion";
import { createWorkspace, tokens } from "./src/workspace";

const windowTitle = "Project Rust — Native Shell";
const titleBarHeight = 48;
const views = [
  { id: "chat", label: "AI 对话", description: "在工作区中检索资料，或为复杂问题拟定执行计划。", icon: "chat" },
  { id: "documents", label: "知识库文档", description: "查看工作区资料、索引进度和可检索的片段。", icon: "documents" },
  { id: "billing", label: "配额与账本", description: "查看工作区额度、套餐和 Token 变动。", icon: "quota" },
  { id: "account", label: "账号与连接", description: "连接本地 SaaS 后端并同步工作区。", icon: "account" },
] as const;
type ViewId = typeof views[number]["id"];

function NativeMenuButton(props: { label: string; items: () => MenuItem[] }) {
  let trigger: ViewRef | undefined;
  const open = signal(false);
  async function show() {
    if (!isAvailable || open()) return;
    open.set(true);
    try {
      const frame = await trigger?.measure();
      await Menu.popup(props.items(), frame ? { x: frame.pagePosition.x, y: frame.pagePosition.y + frame.bounds.size.height } : undefined);
    } finally {
      open.set(false);
    }
  }
  return <Button label={props.label} size="compact" selected={open()} ref={(node) => { trigger = node; }} onPress={() => { void show(); }} />;
}

function TitleBar(props: { status: BackendStatus; authenticated: boolean; refresh: () => void; navigate: (view: ViewId) => void; upload: () => void }) {
  const win = currentWindow();
  const dark = () => colorScheme() === "dark";
  const toggle = () => setColorScheme(dark() ? "light" : "dark");
  const statusLabel = () => props.status === "online"
    ? (props.authenticated ? "SaaS 已连接" : "本地后端在线")
    : props.status === "offline" ? "离线演示模式" : "正在检查后端";
  const statusTone = () => props.status === "online" ? "positive" : props.status === "offline" ? "caution" : "neutral";
  return (
    <View class="shrink-0 flex-row items-center gap-2 border-b border-border bg-chrome" style={{
      ...transition("background-color, border-color", motion.navigation),
      height: titleBarHeight,
      paddingLeft: win.titleBar().left + 14,
      paddingRight: win.titleBar().right + 10,
    }}>
      <View desktop={{ windowDrag: true }} class="h-full flex-row items-center gap-2 pr-3">
        <Icon name="workspace" size={18} tone="accent-foreground" />
        <Text class="text-sm font-semibold text-foreground">{windowTitle}</Text>
      </View>
      <View class="h-5 w-px bg-border" />
      <NativeMenuButton label="File" items={() => [
        { label: props.authenticated ? "打开知识库文档" : "模拟上传文档", onSelect: () => { props.upload(); props.navigate("documents"); } },
        { label: "刷新后端状态", onSelect: props.refresh },
        { type: "separator" },
        { label: "关闭窗口", onSelect: () => win.close() },
      ]} />
      <NativeMenuButton label="View" items={() => [
        ...views.map((view) => ({ label: view.label, onSelect: () => props.navigate(view.id) })),
        { type: "separator" },
        { label: "浅色主题", checked: !dark(), onSelect: () => setColorScheme("light") },
        { label: "深色主题", checked: dark(), onSelect: () => setColorScheme("dark") },
      ]} />
      <NativeMenuButton label="Window" items={() => [
        { label: "最小化", onSelect: () => win.minimize() },
        { label: "最大化", disabled: win.state()?.mode === "maximized", onSelect: () => win.setMode("maximized") },
        { label: "还原", disabled: win.state()?.mode !== "maximized", onSelect: () => win.setMode("normal") },
      ]} />
      <View desktop={{ windowDrag: true }} class="h-full min-w-4 flex-1" />
      <View class="flex-row items-center gap-1.5">
        <Badge label={statusLabel()} tone={statusTone()} dot />
        <Button label="刷新后端状态" size="compact" icon="refresh" iconOnly onPress={props.refresh} />
      </View>
      <View class="h-5 w-px bg-border" />
      <Button label={dark() ? "浅色主题" : "深色主题"} size="compact" icon={dark() ? "sun" : "moon"} iconOnly onPress={toggle} />
    </View>
  );
}

function Workbench() {
  const active = signal<ViewId>("chat");
  const status = signal<BackendStatus>("checking");
  let probe: AbortController | undefined;
  const workspace = createWorkspace(status, (online) => {
    probe?.abort();
    status.set(online ? "online" : "offline");
  });
  async function refresh() {
    probe?.abort();
    const controller = new AbortController();
    probe = controller;
    status.set("checking");
    try {
      const health = await probeBackend(controller.signal);
      if (!controller.signal.aborted) status.set(health.status === "ok" ? "online" : "offline");
    } catch {
      if (!controller.signal.aborted) status.set("offline");
    }
  }
  cleanup(() => probe?.abort());
  void refresh();
  const current = () => views.find((view) => view.id === active()) ?? views[0];
  const navStep = 48;

  return (
    <View testID="workbench" class="flex-1 bg-background" style={transition("background-color", motion.navigation)}>
      <TitleBar status={status()} authenticated={workspace.authenticated()} refresh={refresh} navigate={active.set} upload={workspace.uploadDemo} />
      <View class="min-h-0 flex-1 flex-row">
        <View class="w-52 shrink-0 border-r border-border bg-sidebar p-3" style={transition("background-color, border-color", motion.navigation)}>
          <View class="px-3 pb-6 pt-3">
            <Text class="text-lg font-semibold text-foreground">Project Rust</Text>
            <Text class="text-xs text-muted-foreground">{workspace.identity()?.tenant.name ?? "本地工作区"}</Text>
          </View>
          <View class="relative gap-1">
            <Each of={views} key={(view) => view.id}>
              {(view) => <SidebarItem
                label={view().label}
                icon={view().icon}
                onPress={() => active.set(view().id)}
                selected={active() === view().id}
                testID={`nav-${view().id}`}
              />}
            </Each>
            <View
              class="absolute left-0 top-2.5 h-6 w-0.5 rounded-full bg-primary"
              style={{ ...transition("transform", motion.navigation), pointerEvents: "none", translate: [0, views.indexOf(current()) * navStep] }}
            />
          </View>
          <View class="flex-1" />
          <View class="gap-2 rounded-(--radius-panel) border border-border bg-card p-3">
            <View class="flex-row items-center justify-between gap-2">
              <Text class="text-xs font-medium text-muted-foreground">Token 余额</Text>
              <Badge label={workspace.account().tier} tone="accent" />
            </View>
            <Text testID="sidebar-balance" class="font-mono text-xl font-semibold text-foreground">{tokens(workspace.account().balance)}</Text>
          </View>
        </View>
        <View class="min-h-0 min-w-0 flex-1 gap-4 px-6 pb-5 pt-5">
          <View class="shrink-0 gap-1">
            <Text role="header" class="text-2xl font-semibold text-foreground">{current().label}</Text>
            <Text class="text-sm text-muted-foreground">{current().description}</Text>
          </View>
          <If when={active() === "chat"}><FadeIn><Chat workspace={workspace} /></FadeIn></If>
          <If when={active() === "documents"}><FadeIn><Documents workspace={workspace} /></FadeIn></If>
          <If when={active() === "billing"}><FadeIn><Billing workspace={workspace} /></FadeIn></If>
          <If when={active() === "account"}><FadeIn><Account workspace={workspace} status={status()} /></FadeIn></If>
        </View>
      </View>
    </View>
  );
}

mount(() => (
  <Window
    id="main"
    title={windowTitle}
    titleBar={{ style: "hidden", height: titleBarHeight }}
    defaultSize={{ width: 1180, height: 780 }}
    minSize={{ width: 930, height: 620 }}
    defaultPosition="center"
  >
    <Workbench />
  </Window>
));
