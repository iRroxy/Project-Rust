import { batch, cleanup, reduceMotion, signal } from "nsh";
import { requestReply, type BackendStatus } from "./backend";
import { createSaasWorkspace } from "./saas-workspace";
import { motion } from "./ui/motion";

export const modes = ["RAG", "Agent"] as const;
type ChatMode = typeof modes[number];
type Tier = "FREE" | "PRO";
export type DocumentStatus = "ready" | "queued" | "failed";
export type LedgerType = "grant" | "usage" | "topup" | "upgrade";

export type Document = { id: string; name: string; type: string; status: DocumentStatus; chunks: number; updated: string };
export type Message = {
  id: string;
  role: "user" | "assistant";
  text: string;
  source?: "demo" | "backend";
  citations?: string[];
  pending?: boolean;
  createdAt?: number;
  clientMessageId?: string;
};

type LedgerEntry = { id: string; type: string; label: string; delta: number; balance: number; time: string };
type LedgerPage = { total: number; offset: number; limit: number; hasMore: boolean };
export type Account = { tier: string; balance: number; ledger: LedgerEntry[]; rpm?: number; reconciled?: boolean; ledgerPage?: LedgerPage };
export type Conversation = { id: string; title: string; topic: string; messages: Message[] };

export const documentStatuses = {
  ready: { label: "已索引", tone: "positive" },
  queued: { label: "待索引", tone: "caution" },
  failed: { label: "索引失败", tone: "caution" },
} as const;

export const ledgerTypes: Record<LedgerType, string> = {
  grant: "初始发放",
  usage: "对话消耗",
  topup: "模拟充值",
  upgrade: "套餐升级",
};

export const topUpTokens = 100_000;
export const upgradeTokens = 1_000_000;
const initialBalance = 100_000;

const initialDocuments: Document[] = [
  { id: "architecture", name: "系统架构.md", type: "Markdown", status: "ready", chunks: 24, updated: "11-30 15:42" },
  { id: "retrieval", name: "RAG 检索指南.md", type: "Markdown", status: "ready", chunks: 18, updated: "11-30 13:18" },
  { id: "billing", name: "API 配额说明.pdf", type: "PDF", status: "ready", chunks: 12, updated: "11-29 10:26" },
  { id: "agent", name: "Agent 工作流.md", type: "Markdown", status: "queued", chunks: 0, updated: "11-29 09:04" },
  { id: "benchmark", name: "检索评测记录.pdf", type: "PDF", status: "failed", chunks: 0, updated: "11-28 16:50" },
];

const initialConversations: Conversation[] = [
  {
    id: "architecture", title: "系统架构咨询", topic: "服务边界与调用链",
    messages: [
      { id: "architecture-question", role: "user", text: "Project Rust 的请求从入口到知识库，经过哪些模块？" },
      {
        id: "architecture-answer", role: "assistant", source: "demo",
        text: "1. API 层接收请求，解析工作区身份并应用 RPM 限流。\n2. 检索层在知识库中召回相关片段，将来源和问题一起交给模型。\n3. 模型返回回答后，额度服务记录本轮 Token 消耗，便于对账。",
        citations: ["系统架构.md § 2", "API 配额说明.pdf § 1"],
      },
    ],
  },
  {
    id: "retrieval", title: "RAG 检索测试", topic: "召回、排序与引用",
    messages: [
      { id: "retrieval-question", role: "user", text: "怎样判断一条 RAG 引用是否支持回答？" },
      {
        id: "retrieval-answer", role: "assistant", source: "demo",
        text: "先记录召回片段的文档名与段落位置，再逐条检查引用能否支持回答中的关键结论。证据不足时，明确指出还缺哪段信息。",
        citations: ["RAG 检索指南.md § 3"],
      },
    ],
  },
];

export function tokens(amount: number): string {
  return String(amount).replace(/\B(?=(\d{3})+(?!\d))/g, ",");
}

function timestamp(): string {
  const now = new Date();
  return `${String(now.getMonth() + 1).padStart(2, "0")}-${String(now.getDate()).padStart(2, "0")} ${String(now.getHours()).padStart(2, "0")}:${String(now.getMinutes()).padStart(2, "0")}`;
}

function demoReply(prompt: string, mode: ChatMode, conversationId: string) {
  const subject = Array.from(prompt).slice(0, 64).join("");
  const topic = /额度|账本|配额|token|rpm/i.test(prompt)
    ? "billing"
    : /召回|检索|rag|引用/i.test(prompt) ? "retrieval" : conversationId;
  const evidence = {
    architecture: {
      check: "按 API、检索和模型三段梳理调用链，再确认工作区身份与限流配置。",
      verify: "用同一条请求记录每段耗时，并核对账本是否只产生一次消耗。",
      citation: "系统架构.md § 2",
    },
    retrieval: {
      check: "用原始问题做一次关键词召回和向量召回，比较前五个结果的重合情况。",
      verify: "记录命中文档和具体段落，逐项核对关键结论是否有引用支持。",
      citation: "RAG 检索指南.md § 3",
    },
    billing: {
      check: "读取工作区套餐、RPM 上限和当前余额，再汇总发放、充值与消耗记录。",
      verify: "比较账本净额和余额，用一次对话请求验证消耗只记一笔。",
      citation: "API 配额说明.pdf § 1",
    },
  };
  const reference = topic === "billing" ? evidence.billing : topic === "retrieval" ? evidence.retrieval : evidence.architecture;
  const steps = mode === "Agent"
    ? [
      `1. 澄清目标。围绕「${subject}」确认预期结果和需要读取的工作区信息。`,
      `2. 拟定执行步骤。${reference.check}`,
      `3. 设置验收标准。${reference.verify}`,
    ]
    : [
      `1. 定位证据。围绕「${subject}」先查阅 ${reference.citation}。`,
      `2. 对照文档。${reference.check}`,
      `3. 验证结论。${reference.verify}`,
    ];
  return { steps, citations: [reference.citation] };
}

function createDemoWorkspace(backendStatus: () => BackendStatus) {
  const account = signal<Account>({
    tier: "FREE",
    balance: initialBalance,
    ledger: [{ id: "starter", type: "grant", label: "FREE 工作区初始额度", delta: initialBalance, balance: initialBalance, time: "11-28 09:00" }],
  });
  const documents = signal(initialDocuments);
  const conversations = signal(initialConversations);
  const selected = signal(initialConversations[0].id);
  const drafts = signal<Record<string, string>>({});
  const mode = signal<ChatMode>("RAG");
  const pendingConversation = signal<string | null>(null);
  const chatError = signal<string | null>(null);
  let sequence = 0;
  let replyTimer: ReturnType<typeof setTimeout> | undefined;
  let replyRequest: AbortController | undefined;

  cleanup(() => {
    replyRequest?.abort();
    clearTimeout(replyTimer);
  });

  function record(type: LedgerType, label: string, delta: number, tier?: Tier) {
    account.update((current) => {
      const balance = current.balance + delta;
      const entry = { id: `ledger-${++sequence}`, type, label, delta, balance, time: timestamp() };
      return { tier: tier ?? current.tier, balance, ledger: [entry, ...current.ledger] };
    });
  }

  function uploadDemo() {
    const id = `upload-${++sequence}`;
    const number = documents().length - initialDocuments.length + 1;
    documents.update((items) => [
      { id, name: `工作区笔记 ${String(number).padStart(2, "0")}.md`, type: "Markdown", status: "queued", chunks: 0, updated: timestamp() },
      ...items,
    ]);
  }

  function updateMessages(id: string, update: (messages: Message[]) => Message[]) {
    conversations.update((items) => items.map((item) => item.id === id ? { ...item, messages: update(item.messages) } : item));
  }

  const conversation = () => conversations().find((item) => item.id === selected()) ?? conversations()[0];
  const draft = () => drafts()[selected()] ?? "";
  const setDraft = (value: string) => {
    drafts.update((current) => ({ ...current, [selected()]: value }));
    if (chatError()) chatError.set(null);
  };

  async function send() {
    const prompt = draft().trim();
    if (!prompt || pendingConversation()) return;

    const conversationId = selected();
    const selectedMode = mode();
    const cost = selectedMode === "RAG" ? 256 : 512;
    if (account().balance < cost) {
      chatError.set("Token 余额不足。请在配额与账本中充值。");
      return;
    }

    const turnId = `turn-${++sequence}`;
    const answerId = `${turnId}-answer`;
    const updateAnswer = (answer: Omit<Message, "id" | "role">) => {
      updateMessages(conversationId, (messages) => messages.map((message) =>
        message.id === answerId ? { id: answerId, role: "assistant", ...answer } : message,
      ));
    };

    batch(() => {
      pendingConversation.set(conversationId);
      setDraft("");
      updateMessages(conversationId, (messages) => [
        ...messages,
        { id: turnId, role: "user", text: prompt },
        { id: answerId, role: "assistant", text: "", pending: true },
      ]);
      record("usage", `${selectedMode} · ${conversation().title}`, -cost);
    });

    if (backendStatus() === "online") {
      const controller = new AbortController();
      replyRequest = controller;
      const reply = await requestReply(prompt, controller.signal);
      if (controller.signal.aborted) return;
      replyRequest = undefined;
      if (reply) {
        batch(() => {
          updateAnswer({ text: reply, source: "backend" });
          pendingConversation.set(null);
        });
        return;
      }
    }

    const { steps, citations } = demoReply(prompt, selectedMode, conversationId);
    function reveal(step: number) {
      const done = step === steps.length;
      batch(() => {
        updateAnswer({ text: steps.slice(0, step).join("\n"), source: "demo", pending: !done, citations: done ? citations : undefined });
        if (done) pendingConversation.set(null);
      });
      if (!done) replyTimer = setTimeout(() => reveal(step + 1), motion.replyStep);
    }
    reveal(reduceMotion() ? steps.length : 1);
  }

  return {
    account,
    rpm: () => account().tier === "PRO" ? 120 : 30,
    reconciled: () => {
      const { ledger, balance } = account();
      let running = balance;
      for (const entry of ledger) {
        if (entry.balance !== running) return false;
        running -= entry.delta;
      }
      return running === 0;
    },
    topUp: () => record("topup", "Token 充值包", topUpTokens),
    upgrade: () => { if (account().tier === "FREE") record("upgrade", "PRO 套餐额度", upgradeTokens, "PRO"); },
    documents,
    uploadDemo,
    conversations,
    conversation,
    selectConversation: (id: string) => batch(() => { selected.set(id); chatError.set(null); }),
    draft,
    setDraft,
    mode,
    pendingConversation,
    chatError,
    send,
  };
}

export function createWorkspace(backendStatus: () => BackendStatus, reachable: (online: boolean) => void) {
  const demo = createDemoWorkspace(backendStatus);
  const saas = createSaasWorkspace(reachable);
  const authenticated = () => saas.session() !== null;
  return {
    ...demo,
    authenticated,
    credentialKind: () => saas.session()?.kind,
    identity: saas.identity,
    busy: saas.busy,
    connectionError: saas.connectionError,
    documentError: saas.documentError,
    billingError: saas.billingError,
    intent: saas.intent,
    connect: saas.connect,
    signOut: saas.signOut,
    sync: saas.sync,
    newConversation: saas.newConversation,
    ingest: saas.ingest,
    refreshBilling: saas.refreshBilling,
    ledgerFilter: saas.ledgerFilter,
    filterLedger: saas.filterLedger,
    changeLedgerPage: saas.changeLedgerPage,
    account: () => saas.account() ?? demo.account(),
    rpm: () => saas.account()?.rpm ?? demo.rpm(),
    reconciled: () => authenticated() ? saas.account()?.reconciled : demo.reconciled(),
    topUp: () => authenticated() ? saas.purchase("topup_100k") : demo.topUp(),
    upgrade: () => authenticated() ? saas.purchase("pro_monthly") : demo.upgrade(),
    documents: () => authenticated() ? saas.documents() : demo.documents(),
    uploadDemo: () => { if (!authenticated()) demo.uploadDemo(); },
    conversations: () => authenticated() ? saas.conversations() : demo.conversations(),
    conversation: () => authenticated() ? saas.conversation() : demo.conversation(),
    selectConversation: (id: string) => authenticated() ? saas.selectConversation(id) : demo.selectConversation(id),
    draft: () => authenticated() ? saas.draft() : demo.draft(),
    setDraft: (value: string) => authenticated() ? saas.setDraft(value) : demo.setDraft(value),
    pendingConversation: () => authenticated() ? saas.pendingConversation() : demo.pendingConversation(),
    chatError: () => authenticated() ? saas.chatError() : demo.chatError(),
    send: () => authenticated() ? saas.send(demo.mode()) : demo.send(),
  };
}

export type Workspace = ReturnType<typeof createWorkspace>;
