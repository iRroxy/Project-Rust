import { expect, open, test, type OpenOptions } from "nsh/test";

const health = "http://127.0.0.1:3000/api/health";
const chat = "POST http://127.0.0.1:3000/api/chat";

const desktop: OpenOptions = {
  platform: "windows",
  width: 1180,
  height: 780,
  clock: {},
  colorScheme: "light",
  network: { [health]: { error: "Connection refused" } },
};

test("opens the workbench and switches between all four views", async () => {
  const app = await open("./App.tsx", desktop);
  await app.waitFor("离线演示模式");
  expect(app.texts()).toContain("Project Rust — Native Shell");
  expect(app.texts()).toContain("系统架构咨询");
  expect(app.texts()).toContain("100,000");
  expect(app.layout("Project Rust 的请求从入口到知识库，经过哪些模块？")?.clipped).toBe(false);

  await app.press("id:nav-documents");
  await app.waitFor("系统架构.md");
  await app.press("id:nav-billing");
  await app.waitFor("账实一致");
  expect(app.texts()).toContain("30 RPM");
  await app.press("id:nav-account");
  await app.waitFor("邮箱登录");
  await app.press("id:nav-chat");
  await app.press("id:conversation-retrieval");
  await app.waitFor("RAG 检索指南.md § 3");
});

test("streams a demo turn and records one matching Token debit", async () => {
  const app = await open("./App.tsx", desktop);
  await app.waitFor("离线演示模式");
  await app.press("Agent");
  const prompt = "如何核对 API 配额？";
  await app.type("label:消息", prompt);
  await app.press("id:send");
  await app.waitFor(prompt);
  expect(app.texts()).toContain("99,488");
  expect(app.texts()).toContain("生成中…");
  await app.clock!.runFor(500);
  expect(app.texts().some((text) => text.includes("3. 设置验收标准。"))).toBe(true);
  expect(app.texts().filter((text) => text === "API 配额说明.pdf § 1")).toHaveLength(2);
  await app.press("id:nav-billing");
  await app.waitFor("账实一致");
  expect(app.texts()).toContain("-512");
  expect(app.texts()).toContain("余额 99,488");
});

test("toggles the applied light and dark palette", async () => {
  const app = await open("./App.tsx", desktop);
  const color = () => app.viewStyle("id:workbench")?.backgroundColor;
  expect(color()).toBe("#f2f5f7ff");
  await app.press("label:深色主题");
  await app.waitFor("label:浅色主题");
  expect(color()).toBe("#141e25ff");
  await app.press("label:浅色主题");
  await app.waitFor("label:深色主题");
  expect(color()).toBe("#f2f5f7ff");
});

test("uploads a demo document and combines keyword and status filters", async () => {
  const app = await open("./App.tsx", desktop);
  await app.press("id:nav-documents");
  await app.press("模拟上传");
  await app.waitFor("工作区笔记 01.md");
  expect(app.texts()).toContain("6 篇文档");
  await app.press("label:索引状态");
  await app.press("待索引");
  await app.waitFor("显示 2 篇");
  await app.type("label:搜索文档", "笔记");
  await app.waitFor("显示 1 篇");
  expect(app.texts()).toContain("工作区笔记 01.md");
  expect(app.texts()).not.toContain("Agent 工作流.md");
});

test("adds a top-up and a one-time PRO upgrade to the filtered ledger", async () => {
  const app = await open("./App.tsx", desktop);
  await app.press("id:nav-billing");
  await app.press("模拟充值 +100,000");
  await app.waitFor("200,000");
  expect(app.texts()).toContain("30 RPM");
  expect(app.texts()).toContain("+100,000");
  await app.press("升级 PRO");
  await app.waitFor("120 RPM");
  expect(app.texts()).toContain("1,200,000");
  expect(app.texts()).toContain("+1,000,000");
  expect(app.texts()).toContain("账实一致");
  await expect(app.press("已升级 PRO")).rejects.toMatchObject({ code: "ERR_NSH_TEST_DISABLED" });
  await app.press("label:账本类型");
  await app.press("套餐升级");
  await app.waitFor("显示 1 笔 · 共 3 笔");
  expect(app.texts()).not.toContain("FREE 工作区初始额度");
  expect(app.texts()).toContain("余额 1,200,000");
});

test("reprobes health and sends the prompt to the local backend", async () => {
  let probes = 0;
  let requestBody = "";
  const app = await open("./App.tsx", {
    ...desktop,
    network: {
      [health]: () => ++probes === 1 ? { status: 503 } : { body: { status: "ok" } },
      [chat]: (request) => {
        requestBody = request.body ?? "";
        return { body: { reply: "来自本地后端的测试回答。" } };
      },
    },
  });
  await app.waitFor("离线演示模式");
  await app.press("label:刷新后端状态");
  await app.waitFor("本地后端在线");
  await app.type("label:消息", "检查后端");
  await app.press("id:send");
  await app.waitFor("来自本地后端的测试回答。");
  expect(JSON.parse(requestBody)).toEqual({ prompt: "检查后端" });
  expect(probes).toBe(2);
  expect(app.texts()).toContain("本地后端");
  expect(app.texts()).toContain("99,744");
});

test("falls back to a demo reply when an online backend requires credentials", async () => {
  const app = await open("./App.tsx", {
    ...desktop,
    reducedMotion: true,
    network: { [health]: { body: { status: "ok" } }, [chat]: { status: 401 } },
  });
  await app.waitFor("本地后端在线");
  await app.type("label:消息", "如何检查召回？");
  await app.press("id:send");
  await app.waitFor("RAG 检索指南.md § 3");
  expect(app.texts()).toContain("99,744");
});

test("runs native File, View and Window menu commands", async () => {
  const app = await open("./App.tsx", desktop);
  await app.press("File");
  await app.chooseMenuItem("模拟上传文档");
  await app.waitFor("6 篇文档");
  await app.press("View");
  await app.chooseMenuItem("配额与账本");
  await app.waitFor("账实一致");
  await app.press("Window");
  await app.chooseMenuItem("最大化");
  expect(app.window("main").state()?.mode).toBe("maximized");
  await app.press("Window");
  await app.chooseMenuItem("还原");
  expect(app.window("main").state()?.mode).toBe("normal");
});

const api = "http://127.0.0.1:3000/api";
const time = "2026-12-02T01:00:00Z";
const tenant = {
  id: "tenant-1", slug: "example", name: "测试工作区", plan_tier: "free",
  token_balance: 8217, rpm_limit: 45, kb_epoch: 0, created_at: time, updated_at: time,
};
const user = { id: "user-1", tenant_id: tenant.id, email: "member@example.com", role: "owner", created_at: time, updated_at: time };
const credentials = { access_token: "test-jwt", token_type: "Bearer", expires_in: 3600, tenant, user };
const conversation = { id: "saved-thread", tenant_id: tenant.id, title: "真实会话", created_at: time };
const conversationUrl = `${api}/conversations/${conversation.id}`;
const savedMessage = {
  id: "saved-message", conversation_id: conversation.id, role: "assistant",
  content: "服务器保存的历史消息", token_count: 20, created_at: time,
};
type Routes = Exclude<OpenOptions["network"], "live" | null | undefined>;
type TestApp = Awaited<ReturnType<typeof open>>;

function workspaceRoutes(authMethod = "jwt") {
  const routes: Routes = {
    [health]: { body: { status: "ok" } },
    [`POST ${api}/auth/login`]: { body: credentials },
    [`${api}/auth/me`]: { body: { auth_method: authMethod, tenant, user } },
    [`${api}/conversations`]: { body: [conversation] },
    [`${conversationUrl}/messages`]: { body: [savedMessage] },
  };
  let balance = tenant.token_balance;
  let reference = "initial-grant";
  routes[`${api}/billing/summary`] = () => ({ body: {
    tenant_id: tenant.id, slug: tenant.slug, name: tenant.name, plan_tier: "free",
    token_balance: balance, rpm_limit: tenant.rpm_limit, rate_limit_window_secs: 60,
    ledger_summary: { ledger_balance_sum: balance }, reconciled: true, plans: [],
  } });
  routes[`${api}/billing/ledger`] = () => ({ body: {
    items: [{
      id: "ledger-1", tenant_id: tenant.id, user_id: user.id, entry_type: reference === "initial-grant" ? "grant" : "usage",
      delta: reference === "initial-grant" ? balance : -200, balance_after: balance,
      reference_id: reference, metadata: {}, created_at: time,
    }],
    total: 1, limit: 50, offset: 0, has_more: false,
  } });
  return {
    routes,
    charge() { balance -= 200; reference = "real-turn-charge"; },
  };
}

async function enterCredentials(app: TestApp) {
  await app.type("label:邮箱", user.email);
  await app.type("label:密码", "test-password");
}

async function connectWithJwt(app: TestApp) {
  await app.press("id:nav-account");
  await enterCredentials(app);
  await app.press("id:connect");
  await app.waitFor("SaaS 已连接");
}

function header(request: ReturnType<TestApp["requests"]>[number] | undefined, name: string) {
  return Object.entries(request?.headers ?? {}).find(([key]) => key.toLowerCase() === name)?.[1];
}

test("JWT login syncs identity, conversation history, balance, tier and ledger", async () => {
  const { routes } = workspaceRoutes();
  const app = await open("./App.tsx", { ...desktop, network: routes });
  await connectWithJwt(app);
  await app.waitFor("8,217");
  expect(app.texts()).toContain("FREE");
  expect(app.texts()).toContain("凭据 JWT");
  expect(app.texts()).toContain("角色 owner");
  expect(app.texts()).toContain("工作区 ID tenant-1");
  await app.press("id:nav-chat");
  await app.waitFor(savedMessage.content);
  expect(app.texts()).not.toContain("系统架构咨询");
  for (const path of ["/auth/me", "/conversations", "/conversations/saved-thread/messages", "/billing/summary", "/billing/ledger"]) {
    const request = app.requests().find((request) => request.method === "GET" && request.url === api + path);
    expect(header(request, "authorization")).toBe("Bearer test-jwt");
  }
  const request = app.requests().find((item) => item.url === `${api}/auth/login`);
  expect(JSON.parse(request?.body ?? "")).toEqual({ email: user.email, password: "test-password" });
  await app.press("id:nav-billing");
  await app.waitFor("45 RPM");
  await app.waitFor("initial-grant");
  await app.waitFor("账实一致");
});

test("scoped API Key connects using X-API-Key and loads the workspace", async () => {
  const { routes } = workspaceRoutes("api_key");
  const app = await open("./App.tsx", { ...desktop, network: routes });
  await app.press("id:nav-account");
  await app.press("API Key 连接");
  await app.type("label:API Key", "sk_live_test");
  await app.press("id:connect");
  await app.waitFor("凭据 API Key");
  await app.waitFor("8,217");
  await app.press("id:nav-chat");
  await app.waitFor(savedMessage.content);
  const requests = app.requests().filter((request) => request.url !== health);
  expect(requests).toHaveLength(5);
  for (const request of requests) {
    expect(header(request, "x-api-key")).toBe("sk_live_test");
    expect(header(request, "authorization")).toBe(undefined);
  }
});

test("registration sends workspace_name and can create a real conversation from an empty workspace", async () => {
  const { routes } = workspaceRoutes();
  const registration = `${api}/auth/register`;
  routes[`POST ${registration}`] = { status: 201, body: credentials };
  routes[`${api}/conversations`] = { body: [] };
  routes[`POST ${api}/conversations`] = { status: 201, body: conversation };
  const app = await open("./App.tsx", { ...desktop, network: routes });
  await app.press("id:nav-account");
  await app.press("注册工作区");
  await enterCredentials(app);
  await app.type("label:工作区名称", tenant.name);
  await app.press("id:connect");
  await app.waitFor("SaaS 已连接");
  await app.press("id:nav-chat");
  await app.waitFor("选择或新建会话");
  await app.press("新建会话");
  await app.waitFor(conversation.title);
  expect(JSON.parse(app.requests().find((request) => request.url === registration)?.body ?? "")).toEqual({
    email: user.email, password: "test-password", workspace_name: tenant.name,
  });
  expect(header(app.requests().find((request) => request.url === `${api}/conversations` && request.method === "POST"), "authorization")).toBe("Bearer test-jwt");
});

test("authenticated RAG renders the server reply and citations and refreshes billing", async () => {
  const { routes, charge } = workspaceRoutes();
  const endpoint = `${conversationUrl}/chat`;
  routes[`POST ${endpoint}`] = () => {
    charge();
    return { body: {
      ...savedMessage, id: "rag-answer", content: "检索到服务器资料 [^1]",
      citations: [
        { index: 1, title: "架构说明", file_path: "arch.md", line_start: 4, line_end: 7 },
        { index: 2, title: "未引用资料", file_path: "other.md", chunk_index: 1 },
      ],
      referenced_citations: [1],
    } };
  };
  const app = await open("./App.tsx", { ...desktop, network: routes });
  await connectWithJwt(app);
  await app.press("id:nav-chat");
  await app.waitFor(savedMessage.content);
  await app.type("label:消息", "查找架构");
  await app.press("id:send");
  await app.waitFor("检索到服务器资料 [^1]");
  await app.waitFor("[1] 架构说明 · L4–7");
  expect(app.texts()).not.toContain("[2] 未引用资料 · 片段 1");
  await app.waitFor("8,017");
  const request = app.requests().find((item) => item.url === endpoint);
  expect(request?.method).toBe("POST");
  expect(header(request, "authorization")).toBe("Bearer test-jwt");
  const body = JSON.parse(request?.body ?? "");
  expect(body).toEqual({ prompt: "查找架构", use_rag: true, client_message_id: body.client_message_id });
  expect(typeof body.client_message_id).toBe("string");
  await app.press("id:nav-billing");
  await app.waitFor("real-turn-charge");
  expect(app.requests().filter((item) => item.url === `${api}/billing/ledger`)).toHaveLength(2);
});

test("a saved RAG question can retry generation without adding a duplicate", async () => {
  const { routes } = workspaceRoutes();
  const prompt = "检查保存后的失败";
  const ids: string[] = [];
  let historyReads = 0;
  routes[`POST ${conversationUrl}/chat`] = (request) => {
    ids.push(JSON.parse(request.body ?? "").client_message_id);
    if (ids.length === 1) return { status: 500, body: { error: { message: "provider failed" } } };
    if (ids.length === 2) return { status: 409, body: { error: { message: "reply is already being generated" } } };
    return { body: { ...savedMessage, id: "retried-answer", client_message_id: ids[0], content: "重试后得到回复" } };
  };
  routes[`${conversationUrl}/messages`] = () => {
    historyReads++;
    if (historyReads === 1) return { body: [savedMessage] };
    if (historyReads === 2) return { status: 503 };
    return { body: [savedMessage, { ...savedMessage, id: "saved-question", client_message_id: ids[0], role: "user", content: prompt }] };
  };
  const app = await open("./App.tsx", { ...desktop, network: routes });
  await connectWithJwt(app);
  await app.press("id:nav-chat");
  await app.waitFor(savedMessage.content);
  await app.type("label:消息", prompt);
  await app.press("id:send");
  await app.waitFor("HTTP 500 · 后端服务错误 · provider failed");
  await app.press("id:send");
  await app.waitFor("HTTP 409 · 请求已提交或发生冲突 · reply is already being generated · 提问已保存，可重试生成");
  await app.press("id:send");
  await app.waitFor("重试后得到回复");
  expect(ids).toEqual([ids[0], ids[0], ids[0]]);
  expect(app.texts().filter((text) => text === prompt)).toHaveLength(1);
  await expect(app.press("id:send")).rejects.toMatchObject({ code: "ERR_NSH_TEST_DISABLED" });
});

test("a lost RAG response recovers the reply from history", async () => {
  const { routes } = workspaceRoutes();
  const prompt = "确认已保存的回复";
  let clientId: string | undefined;
  routes[`POST ${conversationUrl}/chat`] = (request) => {
    clientId = JSON.parse(request.body ?? "").client_message_id;
    return { error: "Connection lost" };
  };
  routes[`${conversationUrl}/messages`] = () => ({ body: clientId ? [
    savedMessage,
    { ...savedMessage, id: "stored-user", role: "user", content: prompt, client_message_id: clientId },
    { ...savedMessage, id: "stored-reply", content: "已保存的本轮回复", client_message_id: clientId },
  ] : [savedMessage] });
  const app = await open("./App.tsx", { ...desktop, network: routes });
  await connectWithJwt(app);
  await app.press("id:nav-chat");
  await app.waitFor(savedMessage.content);
  await app.type("label:消息", prompt);
  await app.press("id:send");
  await app.waitFor("已保存的本轮回复");
  expect(app.texts().filter((text) => text === prompt)).toHaveLength(1);
  await expect(app.press("id:send")).rejects.toMatchObject({ code: "ERR_NSH_TEST_DISABLED" });
});

test("authenticated Agent displays a final answer and a later pending approval", async () => {
  const { routes } = workspaceRoutes();
  const endpoint = `${api}/agent/runs`;
  const approval = { id: "approval-2", tool_name: "write_document", reason: "需要人工确认" };
  routes[`POST ${endpoint}`] = (request) => JSON.parse(request.body ?? "").goal === "运行计划"
    ? { body: { run: { id: "run-1", status: "completed", final_answer: "Agent 已完成计划" }, steps: [], pending_approval: null } }
    : { body: { run: { id: "run-2", status: "awaiting_approval" }, steps: [], pending_approval: approval } };
  const app = await open("./App.tsx", { ...desktop, network: routes });
  await connectWithJwt(app);
  await app.press("id:nav-chat");
  await app.waitFor(savedMessage.content);
  await app.press("Agent");
  await app.type("label:消息", "运行计划");
  await app.press("id:send");
  await app.waitFor("Agent 已完成计划");
  await app.waitUntil(() => !app.texts().includes("生成中…"));
  await app.type("label:消息", "需要审批的步骤");
  await app.press("id:send");
  await app.waitFor("等待审批 · write_document\n需要人工确认\n运行 ID run-2 · 审批 ID approval-2");
  const requests = app.requests().filter((item) => item.url === endpoint);
  expect(requests).toHaveLength(2);
  expect(header(requests[0], "authorization")).toBe("Bearer test-jwt");
  expect(JSON.parse(requests[0].body ?? "")).toEqual({ goal: "运行计划" });
});

test("authenticated ingestion sends filename and content and lists the returned chunk count", async () => {
  const { routes } = workspaceRoutes();
  const endpoint = `${api}/documents/ingest`;
  routes[`POST ${endpoint}`] = { body: { document_id: "kb-1", filename: "notes/design.md", total_chunks: 7 } };
  const app = await open("./App.tsx", { ...desktop, network: routes });
  await connectWithJwt(app);
  await app.press("id:nav-documents");
  await app.type("label:文档路径或名称", "notes/design.md");
  await app.type("label:文档内容", "实际索引文本");
  await app.press("入库到知识库");
  await app.waitFor("notes/design.md");
  await app.waitFor("7");
  expect(app.texts()).toContain("1 篇已索引");
  expect(app.texts()).not.toContain("系统架构.md");
  const request = app.requests().find((item) => item.url === endpoint);
  expect(header(request, "authorization")).toBe("Bearer test-jwt");
  expect(JSON.parse(request?.body ?? "")).toEqual({ filename: "notes/design.md", content: "实际索引文本" });
});

test("authenticated top-up and PRO create pending intents without credit or upgrade", async () => {
  const { routes } = workspaceRoutes();
  const endpoint = `${api}/billing/intents`;
  let settled = false;
  let ledgerUnavailable = false;
  const ledgerUrl = `${api}/billing/ledger`;
  routes[ledgerUrl] = () => ledgerUnavailable
    ? { status: 503, body: { error: { message: "temporary ledger failure" } } }
    : { body: {
      items: [{ id: "ledger-1", entry_type: "grant", delta: 8217, balance_after: 8217, reference_id: "initial-grant", created_at: time }],
      total: 1, offset: 0, limit: 20, has_more: false,
    } };
  routes[`${api}/billing/summary`] = () => ({ body: {
    plan_tier: settled ? "pro" : "free", token_balance: settled ? 1_008_217 : 8217,
    rpm_limit: settled ? 120 : 45, reconciled: true,
  } });
  routes[`POST ${endpoint}`] = (request) => ({ status: 201, body: {
    intent: { id: `intent-${JSON.parse(request.body ?? "").package_id}`, status: "pending" },
    replayed: false,
  } });
  const currentIntent = `${endpoint}/intent-pro_monthly`;
  routes[currentIntent] = () => ({ body: { id: "intent-pro_monthly", status: settled ? "completed" : "pending" } });
  const app = await open("./App.tsx", { ...desktop, network: routes });
  await connectWithJwt(app);
  await app.press("id:nav-billing");
  await app.waitFor("initial-grant");
  await app.press("充值 100,000 Token");
  await app.waitFor("intent_id intent-topup_100k · pending");
  await app.waitFor("等待支付渠道通过 /api/webhooks/billing 结算，结算后可刷新账本。");
  await app.press("升级 PRO");
  await app.waitFor("intent_id intent-pro_monthly · pending");
  expect(app.texts()).toContain("8,217");
  expect(app.texts()).toContain("FREE");
  expect(app.texts()).not.toContain("已升级 PRO");
  const requests = app.requests().filter((item) => item.url === endpoint);
  expect(requests).toHaveLength(2);
  const bodies = requests.map((request) => JSON.parse(request.body ?? ""));
  expect(bodies.map((body) => body.package_id)).toEqual(["topup_100k", "pro_monthly"]);
  expect(bodies.every((body) => typeof body.idempotency_key === "string" && body.idempotency_key.length > 0)).toBe(true);
  expect(bodies[0].idempotency_key === bodies[1].idempotency_key).toBe(false);
  ledgerUnavailable = true;
  settled = true;
  await app.press("刷新账本");
  await app.waitFor("intent_id intent-pro_monthly · completed");
  await app.waitFor("1,008,217");
  await app.waitFor("已升级 PRO");
  const ledgerError = "HTTP 503 · 后端服务错误 · temporary ledger failure";
  await app.waitFor(ledgerError);
  expect(app.texts()).toContain("initial-grant");
  expect(header(app.requests().find((request) => request.url === currentIntent), "authorization")).toBe("Bearer test-jwt");
  expect(app.texts()).not.toContain("等待支付渠道通过 /api/webhooks/billing 结算，结算后可刷新账本。");
  ledgerUnavailable = false;
  await app.press("刷新账本");
  expect(app.texts()).not.toContain(ledgerError);
  expect(app.requests().filter((request) => request.url === ledgerUrl)).toHaveLength(3);
});

test("authenticated ledger opens older pages and filters across the full history", async () => {
  const { routes } = workspaceRoutes();
  const endpoint = `${api}/billing/ledger`;
  const grant = { id: "old-grant", entry_type: "grant", reference_id: "较早的发放记录", delta: 8217, balance_after: 8217, created_at: time };
  const recent = Array.from({ length: 20 }, (_, index) => ({
    ...grant, id: `charge-${index}`, entry_type: "commit", reference_id: `近期扣费记录 ${index}`, delta: -1,
  }));
  routes[endpoint] = { body: { items: recent, total: 21, limit: 20, offset: 0, has_more: true } };
  routes[`${endpoint}?offset=20`] = { body: { items: [grant], total: 21, limit: 20, offset: 20, has_more: false } };
  routes[`${endpoint}?entry_type=grant`] = { body: { items: [grant], total: 1, limit: 20, offset: 0, has_more: false } };
  const app = await open("./App.tsx", { ...desktop, network: routes });
  await connectWithJwt(app);
  await app.press("id:nav-billing");
  await app.waitFor("第 1–20 笔 · 共 21 笔");
  await expect(app.press("上一页")).rejects.toMatchObject({ code: "ERR_NSH_TEST_DISABLED" });
  await app.press("下一页");
  await app.waitFor("第 21–21 笔 · 共 21 笔");
  await app.waitFor(grant.reference_id);
  await expect(app.press("下一页")).rejects.toMatchObject({ code: "ERR_NSH_TEST_DISABLED" });
  await app.press("上一页");
  await app.waitFor("第 1–20 笔 · 共 21 笔");
  await app.press("label:账本类型");
  await app.press("发放");
  await app.waitFor("第 1–1 笔 · 共 1 笔");
  await app.waitFor(grant.reference_id);
  expect(app.texts()).not.toContain("近期扣费记录 0");
});

test("existing conversations are available when the billing ledger fails to sync", async () => {
  const { routes } = workspaceRoutes();
  routes[`${api}/billing/ledger`] = { status: 503, body: { error: { message: "ledger unavailable" } } };
  const app = await open("./App.tsx", { ...desktop, network: routes });
  await connectWithJwt(app);
  await app.waitFor("HTTP 503 · 后端服务错误 · ledger unavailable");
  await app.press("id:nav-chat");
  await app.waitFor(savedMessage.content);
  expect(app.enabled("label:消息")).toBe(true);
  await app.press("id:nav-billing");
  await app.waitFor("HTTP 503 · 后端服务错误 · ledger unavailable");
});

test("a failed workspace sync preserves the verified session and can be retried", async () => {
  const { routes } = workspaceRoutes();
  const endpoint = `${conversationUrl}/messages`;
  let attempts = 0;
  routes[endpoint] = () => ++attempts === 1
    ? { status: 503, body: { error: { message: "history unavailable" } } }
    : { body: [savedMessage] };
  const app = await open("./App.tsx", { ...desktop, network: routes });
  await connectWithJwt(app);
  await app.waitFor("HTTP 503 · 后端服务错误 · history unavailable");
  await app.press("id:nav-billing");
  await app.waitFor("initial-grant");
  await app.press("id:nav-account");
  await app.press("同步工作区");
  await app.press("id:nav-chat");
  await app.waitFor(savedMessage.content);
  expect(attempts).toBe(2);
  expect(app.texts()).toContain("SaaS 已连接");
});

test("authenticated HTTP errors show server details and sign out restores offline demo", async () => {
  const { routes } = workspaceRoutes();
  let probes = 0;
  routes[health] = () => ++probes === 1 ? { body: { status: "ok" } } : { error: "Connection refused" };
  const failures = [
    [402, "Token 余额不足", "quota depleted"],
    [429, "请求过于频繁，请稍后重试", "rate limited"],
    [401, "身份验证失败，请重新连接", "expired JWT"],
    [503, "后端服务错误", "provider unavailable"],
  ] as const;
  let attempt = 0;
  routes[`POST ${conversationUrl}/chat`] = () => {
    const [status, , message] = failures[attempt++];
    return { status, body: { error: { code: "TEST_ERROR", message } } };
  };
  const app = await open("./App.tsx", { ...desktop, network: routes, reducedMotion: true });
  await connectWithJwt(app);
  await app.press("id:nav-chat");
  await app.waitFor(savedMessage.content);
  await app.type("label:消息", "服务器能处理吗？");
  for (const [status, description, message] of failures) {
    await app.press("id:send");
    await app.waitFor(`HTTP ${status} · ${description} · ${message}`);
  }
  expect(app.texts()).not.toContain("离线演示");
  expect(app.requests().some((request) => `${request.method} ${request.url}` === chat)).toBe(false);
  await app.press("id:nav-account");
  await app.press("退出登录");
  await app.press("label:刷新后端状态");
  await app.waitFor("离线演示模式");
  await app.press("id:nav-chat");
  await app.waitFor("系统架构咨询");
  await app.waitFor("100,000");
  expect(app.texts()).not.toContain(savedMessage.content);
  await app.type("label:消息", "如何检查召回？");
  await app.press("id:send");
  await app.waitFor("RAG 检索指南.md § 3");
});

