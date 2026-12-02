# Native Shell 桌面工作台

## 概述

`desktop-nsh/` 是 Project Rust v0.4.0 的 Windows 桌面工作台，使用 Native Shell（`nsh 0.7.2`）、Win32 / Direct2D 原生渲染与 QuickJS 字节码。工作台提供「AI 对话」「知识库文档」「配额与账本」三个视图，支持浅色和深色主题切换，以及原生 `File` / `View` / `Window` 菜单。

## 后端联动与降级机制

`src/backend.ts` 连接本机 `http://127.0.0.1:3000`。`nsh.json` 的 HTTP 权限仅允许对这个地址发起以下两种请求：

- `GET /api/health`：启动时检查可达性，响应中的 `status` 为 `"ok"` 表示后端在线。也可以从工具栏或 `File` 菜单手动刷新。
- `POST /api/chat`：后端在线时发送 JSON `{ "prompt": "…" }`，读取 JSON `{ "reply": "…" }`。

后端未启动、不可达，或 SaaS 认证模式下对话请求返回 HTTP `401` 时，工作台自动使用本地离线演示回答，不会绕过认证。健康检查是公开接口，因此收到 `401` 时，顶部仍可能显示「本地后端在线」，但回答会标为「离线演示」。

知识库文档、Token 配额和账本均为本地演示数据。`RAG` / `Agent` 切换影响演示回答；联机时两个选项都调用同一个 `/api/chat`，不会触发服务端的 RAG 或 Agent 接口。

## 常用命令

在 Windows 上安装 `nsh 0.7.2`，并在 `desktop-nsh/` 目录下执行：

| 命令 | 用途 |
| --- | --- |
| `nsh check` | 使用原生 TypeScript 编译器进行类型检查。 |
| `nsh test` | 运行 8 个无头端到端用例；后端请求由测试桩模拟。 |
| `nsh build` | 打包并编译为 QuickJS 字节码，默认输出到 `.nsh/out/`。 |
| `nsh dev` | 在本地 Windows 桌面窗口中开发，支持热重载。 |
| `nsh package --target windows` | 打包 Windows 应用，生成包含可执行文件的目录和 ZIP。 |

## 目录与参考链接

```text
desktop-nsh/
├── App.tsx          # 应用入口、窗口、菜单和视图导航
├── App.test.tsx     # 无头端到端测试
├── nsh.json         # 应用元数据与权限
├── theme.json       # 浅色和深色主题变量
├── tsconfig.json    # TypeScript 配置
├── .gitignore      # 排除 .nsh/ 和 target/ 生成文件
├── DESIGN.md       # 界面设计与动效说明
├── README.md        # 使用说明
└── src/
    ├── backend.ts   # 后端健康检查与对话请求
    ├── workspace.ts # 会话、文档和配额演示状态
    ├── ui/          # 共享控件、图标与动效
    └── views/       # 对话、文档和账本视图
```

界面设计见 [DESIGN.md](DESIGN.md)，后端启动方式见 [../README.md](../README.md)。
