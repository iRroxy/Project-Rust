import { batch, cleanup, signal } from "nsh";
import {
  BackendError, createBillingIntent, createConversation, fetchBillingLedger, fetchBillingSummary, fetchMe,
  ingestDocument, listConversations, listMessages, login, register, sendConversationChat, startAgentRun,
  type AuthSession, type BillingIntent, type BillingPackageId, type ConversationRecord, type Identity,
  type IngestPayload, type MessageRecord,
} from "./backend";
import type { Account, Conversation, Document, Message } from "./workspace";

export type Connection =
  | { mode: "login"; email: string; password: string }
  | { mode: "register"; email: string; password: string; tenantName: string }
  | { mode: "key"; key: string };

function conversationRow(item: ConversationRecord): Conversation {
  return { id: item.id, title: item.title ?? "未命名会话", topic: "SaaS 工作区", messages: [] };
}

function messageRow(item: MessageRecord): Message {
  const citations = item.citations
    ?.filter((citation) => !item.referenced_citations?.length || item.referenced_citations.includes(citation.index))
    .map((citation) => {
      const location = citation.line_start == null ? `片段 ${citation.chunk_index}`
        : `L${citation.line_start}${citation.line_end === undefined ? "" : `–${citation.line_end}`}`;
      return `[${citation.index}] ${citation.title || citation.file_path} · ${location}`;
    });
  return {
    id: item.id, role: item.role === "user" ? "user" : "assistant", text: item.content,
    source: item.role === "assistant" ? "backend" : undefined, citations, createdAt: Date.parse(item.created_at),
  };
}

export function createSaasWorkspace(reachable: (online: boolean) => void) {
  const session = signal<AuthSession | null>(null);
  const identity = signal<Identity | null>(null);
  const account = signal<Account | null>(null);
  const documents = signal<Document[]>([]);
  const conversations = signal<Conversation[]>([]);
  const selected = signal("");
  const drafts = signal<Record<string, string>>({});
  const busy = signal(false);
  const pendingConversation = signal<string | null>(null);
  const connectionError = signal<string | null>(null);
  const chatError = signal<string | null>(null);
  const documentError = signal<string | null>(null);
  const billingError = signal<string | null>(null);
  const intent = signal<BillingIntent | null>(null);

  const agentMessages = new Map<string, Message[]>();
  const intentKeys = new Map<BillingPackageId, string>();
  let generation = 0;
  let sequence = 0;
  cleanup(() => { generation++; });

  // Serialize remote actions and ignore completions from a signed-out session.
  async function run(
    error: typeof connectionError,
    action: (current: () => boolean) => Promise<void>,
  ) {
    if (busy()) return;
    const attempt = generation;
    const current = () => generation === attempt;
    batch(() => { busy.set(true); error.set(null); });
    try {
      await action(current);
      if (current()) reachable(true);
    } catch (failure) {
      if (!current()) return;
      if (failure instanceof BackendError) {
        if (failure.kind === "network" || failure.kind === "timeout") reachable(false);
        if (failure.kind === "http") reachable(true);
      }
      error.set(failure instanceof Error ? failure.message : "请求失败");
    } finally {
      if (current()) batch(() => { busy.set(false); pendingConversation.set(null); });
    }
  }

  async function readBilling(auth: AuthSession): Promise<Account> {
    const [summary, ledger] = await Promise.all([fetchBillingSummary(auth), fetchBillingLedger(auth)]);
    return {
      tier: summary.plan_tier.toUpperCase(),
      balance: summary.token_balance,
      rpm: summary.rpm_limit,
      reconciled: summary.reconciled,
      ledgerTotal: ledger.total,
      ledger: ledger.items.map((item) => ({
        id: item.id, type: item.entry_type, label: item.reference_id ?? item.entry_type,
        delta: item.delta, balance: item.balance_after, time: item.created_at,
      })),
    };
  }

  async function readMessages(auth: AuthSession, id: string) {
    const saved = await listMessages(auth, id);
    return [...saved.map(messageRow), ...(agentMessages.get(id) ?? [])]
      .sort((left, right) => (left.createdAt ?? 0) - (right.createdAt ?? 0));
  }

  async function sync(auth: AuthSession, current: () => boolean, me: Identity) {
    const [records, billing] = await Promise.all([listConversations(auth), readBilling(auth)]);
    if (!current()) return;
    const items = records.map(conversationRow);
    const active = items.find((item) => item.id === selected()) ?? items[0];
    if (active) active.messages = await readMessages(auth, active.id);
    if (!current()) return;
    batch(() => {
      reachable(true);
      identity.set(me);
      account.set(billing);
      conversations.set(items);
      selected.set(active?.id ?? "");
      session.set(auth);
    });
  }

  function connect(connection: Connection) {
    return run(connectionError, async (current) => {
      let auth: AuthSession;
      if (connection.mode === "key") {
        auth = { kind: "API Key", key: connection.key };
      } else {
        const response = connection.mode === "login"
          ? await login(connection.email, connection.password)
          : await register(connection.email, connection.password, connection.tenantName);
        auth = { kind: "JWT", token: response.access_token };
      }
      if (!current()) return;
      const me = await fetchMe(auth);
      if (!current()) return;
      // Once credentials are verified, stay in SaaS mode even if another endpoint fails.
      batch(() => {
        reachable(true);
        identity.set(me);
        account.set({
          tier: me.tenant.plan_tier.toUpperCase(), balance: me.tenant.token_balance,
          rpm: me.tenant.rpm_limit, ledger: [],
        });
        session.set(auth);
      });
      await sync(auth, current, me);
    });
  }

  function signOut() {
    generation++;
    agentMessages.clear();
    intentKeys.clear();
    batch(() => {
      session.set(null);
      identity.set(null);
      account.set(null);
      documents.set([]);
      conversations.set([]);
      selected.set("");
      drafts.set({});
      intent.set(null);
      pendingConversation.set(null);
      busy.set(false);
      for (const error of [connectionError, chatError, documentError, billingError]) error.set(null);
    });
  }

  function authenticated(
    error: typeof connectionError,
    action: (auth: AuthSession, current: () => boolean) => Promise<void>,
  ) {
    const auth = session();
    if (auth) return run(error, (current) => action(auth, current));
  }

  function updateMessages(id: string, update: (messages: Message[]) => Message[]) {
    conversations.update((items) => items.map((item) => item.id === id ? { ...item, messages: update(item.messages) } : item));
  }

  function selectConversation(id: string) {
    return authenticated(chatError, async (auth, current) => {
      selected.set(id);
      const messages = await readMessages(auth, id);
      if (current()) updateMessages(id, () => messages);
    });
  }

  function newConversation() {
    return authenticated(chatError, async (auth, current) => {
      const created = conversationRow(await createConversation(auth, "新会话"));
      if (current()) batch(() => {
        conversations.update((items) => [created, ...items]);
        selected.set(created.id);
      });
    });
  }

  function setDraft(value: string) {
    drafts.update((items) => ({ ...items, [selected()]: value }));
  }

  async function refreshBilling(auth: AuthSession, current: () => boolean) {
    const result = await readBilling(auth);
    if (current()) {
      account.set(result);
      billingError.set(null);
    }
  }

  function send(mode: "RAG" | "Agent") {
    const id = selected();
    const prompt = drafts()[id]?.trim();
    if (!id || !prompt) return;
    return authenticated(chatError, async (auth, current) => {
      const started = Date.now();
      const question: Message = { id: `saas-turn-${++sequence}`, role: "user", text: prompt, createdAt: started };
      pendingConversation.set(id);
      try {
        let answer: Message;
        if (mode === "RAG") {
          answer = messageRow(await sendConversationChat(auth, id, prompt, true));
        } else {
          const { run, pending_approval } = await startAgentRun(auth, prompt);
          if (!current()) return;
          const output = pending_approval
            ? `等待审批 · ${pending_approval.tool_name}\n${pending_approval.reason}\n运行 ID ${run.id} · 审批 ID ${pending_approval.id}`
            : run.final_answer || run.error_message || `Agent 状态 ${run.status} · 运行 ID ${run.id}`;
          answer = { id: run.id, role: "assistant", text: output, source: "backend", createdAt: started };
          agentMessages.set(id, [...agentMessages.get(id) ?? [], question, answer]);
        }
        if (!current()) return;
        batch(() => {
          // Leave edits made during the request in the composer.
          if (drafts()[id]?.trim() === prompt) setDraft("");
          updateMessages(id, (messages) => [...messages, question, answer]);
        });
      } finally {
        // Reservations and refunds can affect billing even when a turn fails.
        if (current()) {
          try {
            await refreshBilling(auth, current);
          } catch (error) {
            if (current()) billingError.set(error instanceof Error ? error.message : "账本刷新失败");
          }
        }
      }
    });
  }

  return {
    session, identity, account, documents, conversations, busy, pendingConversation,
    connectionError, chatError, documentError, billingError, intent,
    conversation: () => conversations().find((item) => item.id === selected()),
    draft: () => drafts()[selected()] ?? "",
    setDraft, connect, signOut, selectConversation, newConversation, send,
    sync: () => authenticated(connectionError, async (auth, current) => {
      const me = await fetchMe(auth);
      if (current()) await sync(auth, current, me);
    }),
    ingest: (payload: IngestPayload) => authenticated(documentError, async (auth, current) => {
      const result = await ingestDocument(auth, payload);
      if (!current()) return;
      documents.update((items) => [{
        id: result.document_id, name: result.filename, type: "知识库文档",
        status: "ready", chunks: result.total_chunks, updated: new Date().toISOString(),
      }, ...items.filter((item) => item.id !== result.document_id)]);
    }),
    refreshBilling: () => authenticated(billingError, refreshBilling),
    purchase: (packageId: BillingPackageId) => authenticated(billingError, async (auth, current) => {
      // Reuse the key on a retry so a lost response cannot create a second intent.
      const key = intentKeys.get(packageId) ?? crypto.randomUUID();
      intentKeys.set(packageId, key);
      const result = await createBillingIntent(auth, packageId, key);
      if (current()) {
        intentKeys.delete(packageId);
        intent.set(result.intent);
      }
    }),
  };
}
