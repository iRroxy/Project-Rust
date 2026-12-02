import { effect, reduceMotion, Scroll, Text, View, type ViewRef } from "nsh";
import { Badge, Button, Input, Segmented, SidebarItem } from "../ui/controls";
import { Icon } from "../ui/Icon";
import { modes, type Message, type Workspace } from "../workspace";

function MessageBubble(props: { message: Message }) {
  const assistant = () => props.message.role === "assistant";
  const sourceLabel = () => props.message.source === "backend" ? "本地后端" : "离线演示";
  return (
    <View class={`flex-row gap-2.5 pb-4 ${assistant() ? "justify-start" : "justify-end"}`}>
      <If when={assistant()}>
        <View class="size-8 shrink-0 items-center justify-center rounded-(--radius) bg-accent">
          <Icon name="spark" tone="accent-foreground" />
        </View>
      </If>
      <View class={`min-w-0 max-w-[86%] gap-2 rounded-(--radius-panel) border px-4 py-3 ${assistant() ? "border-border bg-card" : "border-transparent bg-accent"}`}>
        <View class="flex-row items-center gap-2">
          <Text class="text-xs font-semibold text-foreground">{assistant() ? "工作区助手" : "你"}</Text>
          <If when={props.message.source}><Badge label={sourceLabel()} /></If>
          <If when={props.message.pending}><Text class="text-xs text-muted-foreground">生成中…</Text></If>
        </View>
        <If when={props.message.text}>
          <View selectable>
            <Text class="text-sm leading-6 text-foreground">{props.message.text}</Text>
          </View>
        </If>
        <If when={props.message.citations?.length}>
          <View class="flex-row flex-wrap items-center gap-1.5">
            <Text class="text-xs text-muted-foreground">引用</Text>
            <Each of={props.message.citations ?? []}>
              {(citation) => <Badge label={citation()} tone="accent" />}
            </Each>
          </View>
        </If>
      </View>
    </View>
  );
}

export function Chat(props: { workspace: Workspace }) {
  const workspace = props.workspace;
  const messages = () => workspace.conversation()?.messages ?? [];
  const disabled = () => workspace.authenticated() && (workspace.busy() || !workspace.conversation());
  let end: ViewRef | undefined;

  effect(() => {
    if (messages().length > 2) end?.reveal({ vertical: "end", animated: !reduceMotion() });
  });

  return (
    <View class="min-h-0 flex-1 flex-row overflow-hidden rounded-(--radius-panel) border border-border bg-card">
      <Scroll class="w-48 shrink-0 border-r border-border bg-chrome" contentClass="gap-2 p-3">
        <Text role="header" class="px-2 pb-1 pt-1 text-xs font-semibold text-muted-foreground">会话</Text>
        <If when={workspace.authenticated()}>
          <Button label="新建会话" icon="plus" size="compact" variant="outline" onPress={workspace.newConversation} disabled={workspace.busy()} />
        </If>
        <Each of={workspace.conversations()} key={(conversation) => conversation.id}>
          {(conversation) => <SidebarItem
            label={conversation().title}
            icon="chat"
            selected={workspace.conversation()?.id === conversation().id}
            onPress={() => workspace.selectConversation(conversation().id)}
            testID={`conversation-${conversation().id}`}
          />}
        </Each>
      </Scroll>
      <View class="min-h-0 min-w-0 flex-1">
        <View class="shrink-0 flex-row items-center justify-between gap-3 border-b border-border px-5 py-3">
          <View class="min-w-0 flex-1 gap-0.5">
            <Text role="header" class="text-base font-semibold text-foreground">{workspace.conversation()?.title ?? "选择或新建会话"}</Text>
            <Text class="text-xs text-muted-foreground">{workspace.conversation()?.topic}</Text>
          </View>
          <Segmented options={modes} value={workspace.mode()} onChange={workspace.mode.set} />
        </View>
        <Scroll
          testID="transcript"
          class="min-h-0 flex-1 bg-background"
          contentClass="px-5 pt-5"
        >
          <Each of={messages()} key={(message) => message.id}>
            {(message) => <MessageBubble message={message()} />}
          </Each>
          <View class="h-px" ref={(node) => { end = node; }} />
        </Scroll>
        <View class="shrink-0 gap-2 border-t border-border px-5 py-3">
          <View class="flex-row items-end gap-3">
            <Input label="消息" placeholder="例如，如何验证引用命中？" value={workspace.draft()} onChange={workspace.setDraft} onSubmit={workspace.send} maxLength={2000} readonly={disabled()} />
            <Button
              label={workspace.pendingConversation() ? "生成中…" : "发送"}
              variant="primary"
              icon="send"
              onPress={workspace.send}
              disabled={disabled() || !workspace.draft().trim() || !!workspace.pendingConversation()}
              busy={!!workspace.pendingConversation()}
              testID="send"
            />
          </View>
          <Text class={workspace.chatError() ? "text-xs text-destructive" : "text-xs text-muted-foreground"}>
            {workspace.chatError() ?? (workspace.authenticated() ? "Enter 发送" : `Enter 发送 · 每轮消耗 ${workspace.mode() === "RAG" ? "256" : "512"} 演示 Token`)}
          </Text>
        </View>
      </View>
    </View>
  );
}
