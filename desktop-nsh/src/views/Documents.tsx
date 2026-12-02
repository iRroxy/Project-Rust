import { computed, List, signal, Text, View } from "nsh";
import { Badge, Button, Filter, Input } from "../ui/controls";
import { Icon } from "../ui/Icon";
import { FadeIn } from "../ui/motion";
import { documentStatuses, type Document, type Workspace } from "../workspace";

const statuses = [
  { value: "all", title: "全部状态" },
  ...Object.entries(documentStatuses).map(([value, status]) => ({ value, title: status.label })),
];

function DocumentRow(props: { document: Document }) {
  return (
    <View class="min-h-14 flex-row items-center gap-3 border-b border-border px-4 py-2">
      <View class="size-9 shrink-0 items-center justify-center rounded-(--radius) bg-muted">
        <Icon name="document" size={18} />
      </View>
      <View class="min-w-0 flex-1 gap-0.5">
        <Text class="text-sm font-medium text-foreground">{props.document.name}</Text>
        <Text class="text-xs text-muted-foreground">{props.document.type}</Text>
      </View>
      <View class="w-24 items-start"><Badge label={documentStatuses[props.document.status].label} tone={documentStatuses[props.document.status].tone} dot /></View>
      <Text class="w-16 text-right font-mono text-sm text-foreground">{props.document.chunks}</Text>
      <Text class="w-28 text-right font-mono text-xs text-muted-foreground">{props.document.updated}</Text>
    </View>
  );
}

export function Documents(props: { workspace: Workspace }) {
  const workspace = props.workspace;
  const query = signal("");
  const status = signal("all");
  const filename = signal("");
  const content = signal("");
  const canIngest = () => !workspace.busy() && !!filename().trim() && !!content().trim();
  function ingest() {
    if (canIngest()) void workspace.ingest({ filename: filename().trim(), content: content() });
  }
  const indexed = computed(() => workspace.documents().filter((document) => document.status === "ready").length);
  const filtered = computed(() => {
    const keyword = query().trim().toLowerCase();
    return workspace.documents().filter((document) =>
      document.name.toLowerCase().includes(keyword) && (status() === "all" || document.status === status()),
    );
  });
  return (
    <View class="min-h-0 flex-1 gap-3">
      <If when={workspace.authenticated()}>
        <View class="shrink-0 gap-2">
          <Input label="文档路径或名称" placeholder="例如，notes/architecture.md" value={filename()} onChange={filename.set} readonly={workspace.busy()} />
          <Input label="文档内容" placeholder="粘贴要索引的文本" value={content()} onChange={content.set} multiline readonly={workspace.busy()} />
          <View class="flex-row items-center gap-2">
            <Button label="入库到知识库" variant="primary" icon="plus" onPress={ingest} disabled={!canIngest()} busy={workspace.busy()} />
            <Text class="text-xs text-muted-foreground">此处显示本次连接内入库的文档。</Text>
          </View>
          <If when={workspace.documentError()}>
            <Text role="alert" class="text-sm text-destructive">{workspace.documentError()}</Text>
          </If>
        </View>
      </If>
      <View class="shrink-0 flex-row items-end gap-3">
        <Input label="搜索文档" placeholder="输入文档名称" value={query()} onChange={query.set} />
        <Filter label="索引状态" items={statuses} value={status()} onChange={status.set} />
        <If when={!workspace.authenticated()}>
          <Button label="模拟上传" icon="plus" variant="primary" onPress={workspace.uploadDemo} />
        </If>
      </View>
      <View class="shrink-0 flex-row items-center gap-2">
        <Badge label={`${workspace.documents().length} 篇文档`} />
        <Badge label={`${indexed()} 篇已索引`} tone="positive" />
        <Text class="text-xs text-muted-foreground">{`显示 ${filtered().length} 篇`}</Text>
      </View>
      <View class="min-h-0 flex-1 overflow-hidden rounded-(--radius-panel) border border-border bg-card">
        <View class="shrink-0 flex-row items-center gap-3 border-b border-border bg-muted px-4 py-2.5">
          <Text class="min-w-0 flex-1 text-xs font-semibold text-muted-foreground">文档</Text>
          <Text class="w-24 text-xs font-semibold text-muted-foreground">索引状态</Text>
          <Text class="w-16 text-right text-xs font-semibold text-muted-foreground">片段</Text>
          <Text class="w-28 text-right text-xs font-semibold text-muted-foreground">更新时间</Text>
        </View>
        <FadeIn revision={`${query()}|${status()}|${workspace.documents().length}`}>
          <List
            class="min-h-0 flex-1"
            each={filtered()}
            keyExtractor={(document) => document.id}
            estimatedItemSize={56}
            empty={<Text class="p-5 text-sm text-muted-foreground">没有符合条件的文档。</Text>}
          >
            {(document) => <DocumentRow document={document()} />}
          </List>
        </FadeIn>
      </View>
    </View>
  );
}
