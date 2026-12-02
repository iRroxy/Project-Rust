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

test("opens the workbench and switches between all three views", async () => {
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
