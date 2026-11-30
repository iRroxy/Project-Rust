# Pure-Rust MCP Server 接入指南 (`ai-mcp`)

本项目基于零重型第三方 SDK 的纯 Rust JSON-RPC 2.0 实现（`crates/mcp`）提供标准 **Model Context Protocol (MCP)** 服务，支持两种传输方式：

1. **Stdio 本地进程模式**（`ai-mcp-stdio`）：开箱即用暴露代码 AST 解析与文档切片工具，适合 Claude Desktop / Cursor 本地拉起。
2. **Streamable HTTP / SSE 远程模式**（`ai-server` `/mcp`）：复用共享 `AppState`（PostgreSQL + pgvector + RRF + Reranker），完整暴露混合检索工具与 `kb://documents/{document_id}` 知识库资源，并支持 `MCP_AUTH_TOKEN` Bearer 鉴权。

---

## 1. 暴露的能力清单

### MCP Tools (`tools/list` / `tools/call`)
| 工具名 | 说明 | Stdio (`ai-mcp-stdio`) | HTTP/SSE (`/mcp`) |
| --- | --- | :---: | :---: |
| `parse_code_ast` | 基于 `tree-sitter` 解析 Rust / TypeScript / TSX / Python 源码 AST 符号、签名与行号 | ✅ | ✅ |
| `chunk_document` | 按 Markdown / 代码 / 纯文本语义切片并计算精确 Token 数与 Blake3 指纹 | ✅ | ✅ |
| `rag_hybrid_search` | 双路混合检索（pgvector 稠密向量 + PostgreSQL 全文关键词）+ RRF 融合与重排 | — | ✅ |

### MCP Resources (`resources/list` / `resources/read`)
- **`kb://documents/{document_id}`**（仅 HTTP/SSE `/mcp` 挂载 PostgreSQL 时可用）：返回指定已入库文档的有序切片 JSON（`application/json`）。

---

## 2. 构建 `ai-mcp-stdio`

```powershell
cargo build --release -p ai-mcp --bin ai-mcp-stdio
```

编译产物位于 `target/release/ai-mcp-stdio.exe`（macOS / Linux 为 `target/release/ai-mcp-stdio`）。

---

## 3. Claude Desktop 接入配置

编辑 Claude Desktop 配置文件（Windows: `%APPDATA%\Claude\claude_desktop_config.json`，macOS: `~/Library/Application Support/Claude/claude_desktop_config.json`）：

### 方式 A：本地 Stdio 进程（推荐用于本地代码解析与切片）

```json
{
  "mcpServers": {
    "rust-ai-kb-stdio": {
      "command": "C:\\Users\\<your-user>\\Desktop\\Project-Rust\\target\\release\\ai-mcp-stdio.exe",
      "args": [],
      "env": {
        "RUST_LOG": "info"
      }
    }
  }
}
```

> **Stdio 铁律**：`ai-mcp-stdio` 的 `stdout` 严格仅输出合法 JSON-RPC 2.0 行帧，所有 `tracing` 日志均已强制重定向至 `stderr`。

---

## 4. Cursor 接入配置（`.cursor/mcp.json`）

在项目根目录或用户目录创建 `.cursor/mcp.json`：

```json
{
  "mcpServers": {
    "rust-ai-kb-stdio": {
      "command": "C:\\Users\\<your-user>\\Desktop\\Project-Rust\\target\\release\\ai-mcp-stdio.exe",
      "args": []
    },
    "rust-ai-kb-http": {
      "url": "http://127.0.0.1:3000/mcp",
      "headers": {
        "Authorization": "Bearer your-mcp-auth-token"
      }
    }
  }
}
```

---

## 5. 远程 `/mcp` 安全与传输说明

- **鉴权（`MCP_AUTH_TOKEN`）**：
  - 设置环境变量 `MCP_AUTH_TOKEN=<secret>` 后，`POST /mcp` 与 `GET /mcp` 均要求请求头携带 `Authorization: Bearer <secret>`（常量时间对比，校验失败返回 `401 Unauthorized`）。
  - 当 `APP_ENV=production` 且未配置 `MCP_AUTH_TOKEN` 时，服务端默认 Fail-Closed 并返回 `503 Service Unavailable`。
- **HTTP 与 SSE 协商**：
  - `POST /mcp`：通知类请求（无 `id`，如 `notifications/initialized`）返回 `202 Accepted`；普通请求默认返回 `application/json`，若 `Accept: text/event-stream` 且未声明 `application/json` 则以 SSE `event: message` 帧返回。
  - `GET /mcp`：建立长连接 SSE 通道，首先推送 `event: endpoint`（数据为 `/mcp`）并保持心跳保活。
