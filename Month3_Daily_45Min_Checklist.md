# 第 3 个月（Day 61 – Day 90）每日 45 分钟实战打卡表
## 目标：补齐 RAG 检索质量评测闭环，并用纯 Rust 构建强类型 Tool Calling、标准 MCP Server 与确定性 Agent 状态机

> **使用说明（每天 <1 小时铁律）**
> 1. **时间分配**：每次打开电脑只专注 **40~45 分钟**。前 10 分钟快速浏览当日核心概念/协议规范，中间 30 分钟动手写代码跑通，最后 5 分钟提交 `git commit` 并在代码里写下一行的 `// TODO(Tomorrow): ...`。
> 2. **完成标志**：每完成一天，将 `[ ]` 改为 `[x]`。
> 3. **本月最终交付物**：一套集 **Query 改写与意图路由 + Cross-Encoder Reranker + `rag-eval` 自动化评测 CLI + 强类型 Tool Calling 自愈引擎 + 标准 Rust MCP Server (Stdio/HTTP) + `enum AgentState` 确定性状态机与人机审批 (HITL)** 于一体的全栈 AI Agent 平台（Tag: `v0.3.0`）。

---

## 第九周（Day 61 – Day 67）：RAG 进阶检索质量与离线评测闭环

**本周目标**：让 RAG 从「能检索」进化为「可量化评估、可动态路由、可二次精排」的生产级检索引擎。

- [x] **Day 61：在 `crates/core` 实现多轮对话 Query 改写与检索意图路由 (`QueryRewriter`)**
  - **10 min 速览**：理解多轮对话中的指代消解（Coreference Resolution）与「查知识库 vs 直接作答」的意图路由模式，以及超时/异常时的零阻塞回退原则。
  - **30 min 实战**：
    1. 在 `crates/core/src/query_rewrite.rs` 定义 `RetrievalIntent`、`QueryRewriteDecision`、`QueryRewriteOutcome` 与 `QueryRewriter`（基于 `ModelProviderExt::generate_structured` + `schemars` 强类型输出）。
    2. 内置历史窗口裁剪（UTF-8 安全截断）、超时保护与异常自动回退原 Query（`fallback_used = true`）。
    3. 在 `crates/server/src/rag.rs` 为 `RagOptions` 新增可选 `rewrite_query` / `auto_route` 开关，并在 `RagRetrievalMeta` 暴露 `rewritten_query` / `retrieval_skipped` 遥测字段。
  - **验收 Commit**：`git commit -m "feat(core): add structured query rewriter and retrieval intent routing"`

- [ ] **Day 62：抽象对象安全 `Reranker` Trait 与本地/远程精排实现**
  - **10 min 速览**：理解双塔 Embedding 召回与 Cross-Encoder 交叉注意力精排的精度/延迟权衡。
  - **30 min 实战**：
    1. 在 `crates/core/src/reranker.rs` 定义 `pub trait Reranker: Send + Sync` 与 `RerankResult`。
    2. 实现兼容 Jina / Cohere / OpenAI-compatible 协议的 `HttpReranker` 与离线确定性 `LocalLexicalReranker`。
    3. 编写单元测试验证重排顺序、分数归一化与超时降级。
  - **验收 Commit**：`git commit -m "feat(core): abstract Reranker trait with HTTP and local fallback implementations"`

- [ ] **Day 63：将 `Reranker` 接入 `HybridSearchService` 与 RAG/混合检索 API**
  - **10 min 速览**：设计「双路召回（Top-20）→ RRF 粗排（Top-16）→ Cross-Encoder 精排（Top-K）」两阶段漏斗。
  - **30 min 实战**：
    1. 为 `HybridSearchService` 挂载可选 `Arc<dyn Reranker>`，记录 `rerank_time_ms` 遥测与降级错误字段。
    2. 在 `/api/search/hybrid` 与 RAG 请求选项中支持 `rerank: bool` 开关。
    3. 编写端到端测试验证精排生效及上游故障时平滑退化回 RRF 排序。
  - **验收 Commit**：`git commit -m "feat(server): wire optional reranker stage into hybrid search and RAG endpoints"`

- [ ] **Day 64：初始化 `crates/eval` (`rag-eval` CLI) 与黄金评测集 Schema**
  - **10 min 速览**：学习 `clap` derive CLI 设计与 RAG 黄金评测集（Golden Dataset）的样本结构设计。
  - **30 min 实战**：
    1. 新建 `crates/eval`（`rag-eval` 二进制）并在 Workspace 注册，引入 `clap`。
    2. 定义评测样本强类型 Schema（`EvalCase`: `id`, `query`, `history`, `expected_doc_ids`, `expected_snippets`, `ground_truth`）与加载器。
    3. 编写样本解析与校验单元测试。
  - **验收 Commit**：`git commit -m "feat(eval): init rag-eval CLI crate and golden dataset schema"`

- [ ] **Day 65：在 `rag-eval` 实现纯 Rust 检索评测指标（Recall@K / MRR / nDCG@K / P99）**
  - **10 min 速览**：掌握信息检索核心指标 `Recall@K`、`Precision@K`、`MRR`（Mean Reciprocal Rank）与 `nDCG@K` 的精确公式。
  - **30 min 实战**：
    1. 实现无外部依赖的 `RetrievalMetrics` 计算模块与延迟分位数统计（p50/p95/p99）。
    2. 编写边界单元测试验证完美排序（1.0）、完全未命中（0.0）与部分命中分值。
  - **验收 Commit**：`git commit -m "feat(eval): implement Recall@K, MRR, nDCG@K, and latency percentile metrics"`

- [ ] **Day 66：实现并发限流的 `LLM-as-a-Judge` 忠实度与相关性自动评分**
  - **10 min 速览**：了解 RAG 端到端评估中的 Faithfulness（是否幻觉）与 Answer Relevance（是否答非所问）结构化打分协议。
  - **30 min 实战**：
    1. 复用 `ModelProviderExt::chat_structured` 定义 `JudgeScore`（1–5 分 + 理由 + 支撑句核验）。
    2. 使用 `tokio::sync::Semaphore` 控制并发评测度，生成 Markdown / JSON 汇总报告。
  - **验收 Commit**：`git commit -m "feat(eval): add structured LLM-as-a-Judge faithfulness and relevance scorer"`

- [ ] **Day 67：第九周质量回归闭环：仓库黄金评测集与检索策略对比基线**
  - **45 min 实战**：
    1. 为本仓库代码与文档构建 25+ 条黄金测试样本（覆盖 AST 符号、错误码、架构概念、多轮指代追问）。
    2. 使用 `rag-eval` 一键对比 `Vector-only` vs `Keyword-only` vs `Hybrid RRF` vs `Hybrid + Reranker` 指标并沉淀报告。
  - **验收 Commit**：`git commit -m "test(eval): add golden RAG dataset and multi-strategy baseline report"`

---

## 第十周（Day 68 – Day 74）：强类型 Tool Calling 引擎与自愈重试循环

**本周目标**：发挥 Rust 泛型与 `schemars` 优势，构建编译期类型安全的工具注册表、多轮函数调用协议与自动纠错循环。

- [ ] **Day 68：初始化 `crates/agent` 并抽象对象安全 `Tool` Trait 与 `TypedTool<Args>`**
  - **10 min 速览**：理解如何用泛型包装器把强类型 Rust 结构体参数自动桥接为动态 `serde_json::Value` 调用接口。
  - **30 min 实战**：
    1. 新建 `crates/agent`（`ai-agent`）并在 Workspace 注册。
    2. 定义 `ToolSpec`、`ToolExecutionError`、`Tool` Trait 以及 `TypedTool<T: JsonSchema + DeserializeOwned>`。
    3. 在调用前自动使用 `jsonschema` 校验入参，并编写单元测试。
  - **验收 Commit**：`git commit -m "feat(agent): init ai-agent crate with typed Tool trait and JSON Schema validation"`

- [ ] **Day 69：实现 `ToolRegistry` 注册表与首批内置知识库只读工具**
  - **10 min 速览**：设计工具命名规范、只读/写操作风险等级标记（为后续人机审批做铺垫）与结果长度截断保护。
  - **30 min 实战**：
    1. 实现 `ToolRegistry`（注册、重名保护、导出 OpenAI `tools` JSON 列表、按名派发）。
    2. 实现内置工具：`search_knowledge_base`、`list_document_chunks`、`parse_code_symbols`。
  - **验收 Commit**：`git commit -m "feat(agent): add ToolRegistry and built-in read-only knowledge tools"`

- [ ] **Day 70：扩展 `LlmClient` / `ModelProvider` 支持 OpenAI-compatible `tools` 与 `tool_calls`**
  - **10 min 速览**：阅读 OpenAI Chat Completions `tools`、`tool_choice`、`assistant.tool_calls` 与 `role: "tool"` 协议字段。
  - **30 min 实战**：
    1. 在 `crates/core` 扩展多态消息类型（支持文本、`tool_calls` 与 `tool_call_id` 结果回传）。
    2. 实现 `chat_with_tools` 方法并编写本地 Mock 上游 HTTP 单元测试。
  - **验收 Commit**：`git commit -m "feat(core): support OpenAI-compatible tool definitions and tool_calls responses"`

- [ ] **Day 71：实现 Tool Calling 参数自愈重试循环（Self-Correction Loop）**
  - **10 min 速览**：掌握大模型工具调用常见错误（字段缺失、类型错误、枚举越界）的结构化反馈自愈策略。
  - **30 min 实战**：
    1. 实现 `ToolLoopExecutor`：捕获参数 Schema 校验错误或工具可恢复业务错误，格式化后作为 `role: "tool"` 错误反馈给模型重试。
    2. 强制配置 `max_steps`、单工具超时与每工具最大连续失败次数，防止死循环与费用失控。
  - **验收 Commit**：`git commit -m "feat(agent): implement tool-calling execution loop with self-correction retries"`

- [ ] **Day 72：新增 `POST /api/agent/chat/stream` 流式工具调用 SSE 协议**
  - **10 min 速览**：设计流式 Agent 执行事件（`event: tool_call`、`event: tool_result`、`event: delta`、`event: done`）。
  - **30 min 实战**：
    1. 在 `crates/server` 暴露流式 Agent 对话端点，复用 `tokio::select!` 支持客户端断连立即中止未完成工具循环。
    2. 编写端到端 SSE 集成测试。
  - **验收 Commit**：`git commit -m "feat(server): add streaming agent endpoint with tool_call and tool_result SSE events"`

- [ ] **Day 73：前端 Next.js 工作台新增工具调用过程实时折叠卡片**
  - **10 min 速览**：设计清晰的 Agent 思考/工具调用轨迹 UI，支持实时更新状态（执行中 / 成功 / 重试 / 失败）。
  - **30 min 实战**：
    1. 扩展 `web/src/lib/api.ts` 解析 `tool_call` 与 `tool_result` SSE 事件。
    2. 在工作台渲染可折叠的工具调用轨迹卡片（工具名、参数、耗时与摘要）。
  - **验收 Commit**：`git commit -m "feat(web): render real-time collapsible tool call trace cards in workbench"`

- [ ] **Day 74：第十周集成测试：多工具编排、自愈纠错与熔断防死循环**
  - **45 min 实战**：
    1. 编写端到端测试：验证「检索知识库 → 解析符号 → 总结回答」多步调用闭环。
    2. 验证故意返回非法 JSON 参数触发自愈重试并最终成功，以及超过 `max_steps` 安全熔断。
  - **验收 Commit**：`git commit -m "test(agent): verify multi-tool orchestration, self-correction, and loop guards"`

---

## 第十一周（Day 75 – Day 81）：从零用纯 Rust 编写标准 MCP Server

**本周目标**：不依赖厚重 SDK，基于 JSON-RPC 2.0 实现标准 Model Context Protocol (MCP) Server，支持直接被 Claude Desktop / Cursor / 本地客户端接入。

- [ ] **Day 75：初始化 `crates/mcp` 定义 JSON-RPC 2.0 与 MCP 核心协议类型**
  - **10 min 速览**：通读 MCP 规范中的握手（`initialize` / `notifications/initialized`）、能力协商与 `tools/*` / `resources/*` 方法。
  - **30 min 实战**：
    1. 新建 `crates/mcp`（`ai-mcp`）并在 Workspace 注册。
    2. 实现强类型 JSON-RPC 2.0 请求/响应/通知/错误码（`-32700`, `-32600`, `-32601`, `-32602`, `-32603`）与 MCP 协议结构体。
  - **验收 Commit**：`git commit -m "feat(mcp): init ai-mcp crate with JSON-RPC 2.0 and MCP protocol types"`

- [ ] **Day 76：实现 Stdio 传输层与独立二进制 `ai-mcp-stdio`**
  - **10 min 速览**：掌握 Stdio MCP 服务器的铁律——`stdout` 只能输出合法 JSON-RPC 行帧，所有 `tracing` 日志必须严格输出到 `stderr`。
  - **30 min 实战**：
    1. 实现异步 `StdioTransport`（基于 `tokio::io::BufReader` + `stdout` 互斥写入）。
    2. 新增 `ai-mcp-stdio` 二进制入口，跑通 `initialize` → `ping` → `tools/list` 管道测试。
  - **验收 Commit**：`git commit -m "feat(mcp): implement stdio transport and ai-mcp-stdio server binary"`

- [ ] **Day 77：将 RAG 与 AST 解析能力暴露为标准 MCP Tools 与 Resources**
  - **10 min 速览**：设计面向外部 Coding Agent 的高价值 MCP 工具集合与 `kb://` 资源 URI 方案。
  - **30 min 实战**：
    1. 将 `rag_hybrid_search`、`parse_code_ast`、`chunk_document` 桥接为标准 MCP Tools。
    2. 实现 `resources/list` 与 `resources/read`（`kb://documents/{document_id}`）按需读取已入库文档切片。
  - **验收 Commit**：`git commit -m "feat(mcp): expose hybrid RAG search, AST parser, and document resources via MCP"`

- [ ] **Day 78：在 `crates/server` 挂载 MCP HTTP / SSE 传输端点 (`/mcp`)**
  - **10 min 速览**：学习 MCP Streamable HTTP / SSE 远程传输规范及鉴权头校验。
  - **30 min 实战**：
    1. 在 Axum 路由新增 `/mcp` 端点，复用 `crates/mcp` 的协议分发器处理请求。
    2. 支持可选 `MCP_AUTH_TOKEN` Bearer 校验（生产环境默认要求配置）。
  - **验收 Commit**：`git commit -m "feat(server): mount authenticated MCP HTTP/SSE endpoint on Axum"`

- [ ] **Day 79：实现轻量级 MCP Client 适配器接入 `ToolRegistry`**
  - **10 min 速览**：让自研 Agent 既能当 MCP Server 被别人用，也能当 MCP Client 动态挂载外部工具。
  - **30 min 实战**：
    1. 实现 `McpToolAdapter`：拉取远端/子进程 MCP Server 的 `tools/list`，自动注册为 `ToolRegistry` 中的 `Tool`。
    2. 编写本地回环自测（Agent 调用自家 `ai-mcp-stdio` 暴露的工具）。
  - **验收 Commit**：`git commit -m "feat(mcp): add MCP client adapter to mount external MCP tools into ToolRegistry"`

- [ ] **Day 80：MCP 协议合规测试套件与 Claude Desktop / Cursor 接入指南**
  - **45 min 实战**：
    1. 编写合规集成测试：验证未初始化拦截、未知方法 `-32601`、非法参数 `-32602`、通知无回包与并发调用。
    2. 新增 `docs/MCP.md` 提供 Claude Desktop / Cursor 开箱即用的 JSON 配置示例。
  - **验收 Commit**：`git commit -m "test(mcp): add protocol compliance test suite and client integration docs"`

- [ ] **Day 81：第十一周 MCP Server 吞吐、延迟与内存基准测试**
  - **45 min 实战**：
    1. 压测 `ai-mcp-stdio` 与 `/mcp` HTTP 端点的 JSON-RPC 往返延迟（p50/p99）与并发吞吐。
    2. 验证 `ai-mcp-stdio` 空载与并发查询期间内存占用 `< 15 MB`。
  - **验收 Commit**：`git commit -m "test(mcp): benchmark MCP server JSON-RPC latency and memory footprint"`

---

## 第十二周（Day 82 – Day 90）：确定性 Agent 状态机与人机协同（HITL）

**本周目标**：用 Rust `enum` + `match` 构建编译期完备的 Plan-and-Execute 状态机、并发子任务调研与可持久化挂起审批闭环。

- [ ] **Day 82：用 Rust `enum AgentState` 设计编译期完备的确定性状态机**
  - **10 min 速览**：理解如何用代数数据类型消除非法状态转移（例如未审批前无法执行高风险动作、终态不可再转移）。
  - **30 min 实战**：
    1. 定义 `AgentState`、`AgentEvent`、`AgentTransition` 与纯函数转移引擎 `step(state, event)`。
    2. 编写状态机转移表单元测试，验证所有合法与非法转移。
  - **验收 Commit**：`git commit -m "feat(agent): implement deterministic enum-based AgentState machine"`

- [ ] **Day 83：实现 Plan-and-Execute 规划器与单步反思重规划**
  - **10 min 速览**：学习将复杂用户目标拆分为结构化步骤计划（`ExecutionPlan`），并在单步失败时触发有限次反思修正。
  - **30 min 实战**：
    1. 使用 `chat_structured` 生成强类型 `ExecutionPlan`（步骤列表、依赖关系与完成标准）。
    2. 实现按步推进与反思（Reflection）重规划逻辑，记录每步耗时与结果摘要。
  - **验收 Commit**：`git commit -m "feat(agent): add structured Plan-and-Execute planner and reflection loop"`

- [ ] **Day 84：基于 `tokio::task::JoinSet` 实现并发子任务调研（Map-Reduce Sub-agents）**
  - **10 min 速览**：将互不依赖的只读子步骤放入 `JoinSet` 并发执行，配合 `Semaphore` 与单步超时，最后归约汇总上下文。
  - **30 min 实战**：
    1. 实现 `ParallelStepRunner` 并发调度只读调研步骤并聚合结果。
    2. 编写并发测试验证单步失败时的部分降级与整体延迟收益。
  - **验收 Commit**：`git commit -m "feat(agent): add JoinSet parallel sub-agent runner for independent read-only steps"`

- [ ] **Day 85：持久化 Agent 运行状态与步骤轨迹（SQLx 迁移与仓储层）**
  - **10 min 速览**：设计可断点续跑的数据库表结构（`agent_runs`、`agent_steps`、`agent_approvals`）。
  - **30 min 实战**：
    1. 新增 SQLx 迁移脚本并在 `crates/db` 实现 `AgentRunRepository`。
    2. 同步刷新 `.sqlx/` 离线缓存并编写 `#[sqlx::test]` 持久化与恢复测试。
  - **验收 Commit**：`git commit -m "feat(db): add agent_runs, agent_steps, and approval persistence tables"`

- [ ] **Day 86：实现高风险工具的人机协同挂起与审批恢复（Human-in-the-loop）**
  - **10 min 速览**：掌握敏感动作拦截机制：挂起状态机 → 落库 `AwaitingApproval` → 用户确认后精确从断点恢复。
  - **30 min 实战**：
    1. 为工具增加风险级别（`ReadOnly` / `RequiresApproval`）；命中需审批工具时暂停执行并推送 `event: approval_required`。
    2. 实现 `POST /api/agent/runs/{id}/approve` 与 `/reject` 接口并编写端到端恢复测试。
  - **验收 Commit**：`git commit -m "feat(server): add human-in-the-loop approval pause and resume endpoints"`

- [ ] **Day 87：实现用户长期记忆提取（Memory Extraction）与向量化检索归档**
  - **10 min 速览**：区分短期会话窗口与长期结构化记忆（用户偏好、项目约束、历史决策），避免记忆污染与重复存储。
  - **30 min 实战**：
    1. 新增 `user_memories` 迁移（含 `vector(1536)` + Blake3 去重哈希）。
    2. 在 `crates/agent` 实现异步结构化记忆提取器并在对话前按相似度召回相关记忆。
  - **验收 Commit**：`git commit -m "feat(agent): implement structured long-term memory extraction and vector recall"`

- [ ] **Day 88：前端 Next.js 接入 Agent 计划进度条与人机审批交互面板**
  - **10 min 速览**：设计清晰的 Agent 计划步骤进度视图与高风险操作审批确认卡片（展示待执行工具、完整入参与批准/拒绝按钮）。
  - **30 min 实战**：
    1. 在 Next.js 工作台新增「Agent 模式」开关，展示 Plan 步骤进度与并发子任务状态。
    2. 接入 `approval_required` 事件与批准/拒绝 API，跑通前后端人机协同闭环。
  - **验收 Commit**：`git commit -m "feat(web): add agent plan progress UI and human-in-the-loop approval panel"`

- [ ] **Day 89：第十二周端到端压测、故障注入与状态机属性测试**
  - **45 min 实战**：
    1. 编写随机事件序列属性测试，验证 `AgentState` 在任意输入下均不违反终态/审批不变式。
    2. 压测多 Agent 并发挂起/恢复与数据库状态一致性，记录峰值内存与延迟基线。
  - **验收 Commit**：`git commit -m "test(agent): add FSM invariant property tests and end-to-end HITL stress tests"`

- [ ] **Day 90（满季度里程碑）：完善 `v0.3.0` 架构文档，全量验收并发布 Git Tag `v0.3.0`**
  - **45 min 实战**：
    1. 更新根目录 `README.md` 补充 `rag-eval` 评测基线、Tool Calling、Rust MCP Server 与 Agent HITL 状态机架构图。
    2. 全量执行 `cargo fmt --all`、`cargo clippy --workspace --all-targets -- -D warnings`、`cargo test --workspace` 与前端 `npm run build`。
    3. 打上第三个正式 Git Tag：`git tag v0.3.0`。
  - **验收 Commit**：`git commit -m "docs: complete v0.3.0 Agent, MCP, and RAG eval milestone release"`
