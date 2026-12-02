# Native Shell 桌面工作台

`desktop-nsh/` 是 Project Rust v0.4.0 的 Windows 桌面工作台，使用 Native Shell（`nsh 0.7.2`）、Win32 / Direct2D 原生渲染与 QuickJS 字节码。工作台提供「AI 对话」「知识库文档」「配额与账本」「账号与连接」四个视图，支持浅色和深色主题以及原生 `File` / `View` / `Window` 菜单。

## 连接本地 SaaS

1. 按根目录 README 的方式 A 启动 `ai-server`，默认地址为 `http://127.0.0.1:3000`。 [后端启动说明](../README.md)
2. 在「账号与连接」中选择邮箱登录、注册工作区，或输入已有的工作区 API Key。邮箱登录和注册使用 Bearer JWT，API Key 使用 `X-API-Key`。密码和密钥输入会遮盖，凭据仅保存在当前应用会话内。
3. 连接后工作台同步身份、会话、当前会话的消息、配额和账本。手动点击「同步工作区」可重新拉取数据。

| 视图 | 认证后可用操作 |
| --- | --- |
| AI 对话 | 选择或新建会话，使用 RAG 获取带引用的回答，或运行 Agent 并查看回答、运行状态或待审批信息。RAG 消息由服务端保存，Agent 运行记录独立于会话历史。 |
| 知识库文档 | 输入文件名或文档路径并粘贴文本。入库成功后，在当前连接的列表内查看索引状态和服务端返回的片段数。 |
| 配额与账本 | 查看实际套餐、Token 余额、RPM 上限、对账状态和账本。充值包及 PRO 套餐会创建支付意向并显示 `intent_id`。余额和套餐由后端收到 `/api/webhooks/billing` 结算后更新，可点击「刷新账本」查看。 |

健康检查使用公开的 `GET /api/health`，可通过工具栏或 `File` 菜单重新探测。未登录时可使用演示对话、模拟上传、模拟充值和升级。后端在线时，未登录对话也可尝试公开的 `POST /api/chat`，请求失败时回到本地演示回答。已认证的请求会显示 HTTP 状态、后端错误或网络失败，退出登录后即可返回演示工作区。

`nsh.json` 将 HTTP 权限限制到本机端口 3000，固定路由使用精确路径，包含动态 ID 的路由使用对应的路径前缀与 HTTP 方法。

## 常用命令

在 Windows 上安装 `nsh 0.7.2`，并在 `desktop-nsh/` 目录下执行。

| 命令 | 用途 |
| --- | --- |
| `nsh check` | 检查 TypeScript 类型。 |
| `nsh test` | 运行无头端到端测试，使用测试桩覆盖 demo 与 SaaS API 流程。 |
| `nsh build` | 打包并编译为 QuickJS 字节码，默认输出到 `.nsh/out/`。 |
| `nsh dev` | 打开 Windows 桌面开发窗口，支持热重载。 |
| `nsh package --target windows` | 生成包含 Windows 可执行文件的目录和 ZIP。 |

## 目录与参考链接

```text
desktop-nsh/
├── App.tsx              # 窗口、菜单、连接状态与导航
├── App.test.tsx         # 无头端到端测试
├── nsh.json             # 应用元数据与权限
├── theme.json           # 浅色和深色主题变量
├── tsconfig.json        # TypeScript 配置
├── .gitignore           # 排除生成文件
├── DESIGN.md            # 界面与动效说明
├── README.md            # 使用说明
└── src/
    ├── backend.ts       # 类型化 HTTP 客户端
    ├── workspace.ts     # 工作区入口与演示状态
    ├── saas-workspace.ts # 认证、同步与 SaaS 操作
    ├── ui/              # 共享控件、图标与动效
    └── views/           # 对话、文档、账本与账号视图
```

界面布局与动效见 [DESIGN.md](DESIGN.md)。
