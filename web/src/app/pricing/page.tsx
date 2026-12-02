"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import {
  ArrowRight,
  BarChart3,
  Bot,
  Check,
  Database,
  FileCode2,
  Gauge,
  KeyRound,
  Layers,
  ShieldCheck,
  Sparkles,
  Wallet,
  Zap,
} from "lucide-react";
import { useAuth } from "@/components/AuthProvider";
import { ProductNav } from "@/components/ProductNav";
import { WorkspaceAuthBar } from "@/components/WorkspaceAuthBar";
import { Badge } from "@/components/ui/badge";
import { Button, buttonVariants } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { cn } from "@/lib/utils";

const BENCHMARKS = [
  {
    value: "pgvector",
    label: "语义缓存机制",
    detail: "缓存命中时复用答案，跳过上游生成",
  },
  {
    value: "600 RPM",
    label: "Enterprise 套餐限流配额",
    detail: "Redis Lua 滑窗，默认窗口 60 秒",
  },
  {
    value: "Tenant ID",
    label: "租户隔离与计费设计",
    detail: "按租户过滤数据，账本按用量结算",
  },
  {
    value: "AST",
    label: "源码解析机制",
    detail: "tree-sitter + blake3 指纹增量索引",
  },
] as const;

interface TierSpec {
  id: "free" | "pro" | "enterprise";
  name: string;
  tagline: string;
  price: string;
  unit: string;
  tokens: string;
  rpm: string;
  highlight?: boolean;
  features: readonly string[];
}

const TIERS: readonly TierSpec[] = [
  {
    id: "free",
    name: "Free",
    tagline: "个人开发者与技术验证首选，注册即享完整 RAG 与 AST 能力",
    price: "$0",
    unit: "永久起步",
    tokens: "100,000 Tokens",
    rpm: "30 RPM",
    features: [
      "新工作区注册即赠 100,000 Tokens",
      "30 RPM 滑动窗口限流配额",
      "Hybrid RAG 双路召回（HNSW + BM25 + RRF）",
      "tree-sitter AST 源码与 Markdown 分块解析",
      "工作台流式对话、引用溯源与基础用量看板",
    ],
  },
  {
    id: "pro",
    name: "Pro",
    tagline: "面向生产团队与高频 AI 工作流，兼顾吞吐上限与缓存降本",
    price: "$29",
    unit: "USD / pro_monthly",
    tokens: "1,000,000 Tokens",
    rpm: "120 RPM",
    highlight: true,
    features: [
      "叠加充值 1,000,000 推理 Tokens",
      "提升至 120 RPM Redis 分布式滑窗限流",
      "pgvector 语义缓存快路径与文档变更自动失效",
      "Agent 工具编排（HITL 人工审批与断线续查）",
      "Scoped API Keys 签发管理与实时成本归因分析",
    ],
  },
  {
    id: "enterprise",
    name: "Enterprise",
    tagline: "面向高并发企业级接入、私有化部署与全链路可观测合规",
    price: "$129",
    unit: "USD / enterprise_pack",
    tokens: "5,000,000 Tokens",
    rpm: "600 RPM",
    features: [
      "叠加充值 5,000,000 推理 Tokens",
      "解锁 600 RPM 高并发网关限流配额",
      "MCP (Model Context Protocol) Bearer 鉴权接入",
      "Prometheus /metrics + OTLP 全链路 Span 导出",
      "Fail-Closed 安全响应头与 Docker Compose 私有化部署",
    ],
  },
];

const COMPARISON_ROWS = [
  {
    capability: "初始 / 扩容 Token 配额",
    free: "100,000 Tokens（注册赠送）",
    pro: "+1,000,000 Tokens",
    enterprise: "+5,000,000 Tokens",
  },
  {
    capability: "滑窗速率限制（RPM）",
    free: "30 RPM",
    pro: "120 RPM",
    enterprise: "600 RPM",
  },
  {
    capability: "Hybrid RAG 与 AST 代码解析",
    free: "全功能支持",
    pro: "全功能支持",
    enterprise: "全功能支持",
  },
  {
    capability: "pgvector 语义缓存与 Epoch 失效",
    free: "支持（标准阈值）",
    pro: "支持 + 命中率/省币归因",
    enterprise: "支持 + 专属私有部署调优",
  },
  {
    capability: "Agent 多步编排与 HITL 审批流",
    free: "基础调试",
    pro: "生产可用",
    enterprise: "高并发生产配额",
  },
  {
    capability: "API Keys 与 RBAC 成员权限",
    free: "支持",
    pro: "支持",
    enterprise: "多成员细粒度权限",
  },
  {
    capability: "MCP Server JSON-RPC / SSE",
    free: "开发模式",
    pro: "Bearer Token 鉴权",
    enterprise: "Fail-Closed 生产网关",
  },
  {
    capability: "可观测性与私有化部署模板",
    free: "本地 Compose 开发栈",
    pro: "Prometheus 指标看板",
    enterprise: "OTLP 追踪 + 加固 Compose 全栈",
  },
] as const;

export default function PricingPage() {
  const router = useRouter();
  const { status, tenant, openBillingDrawer } = useAuth();
  const isAuthenticated = status === "authenticated" && tenant !== null;

  function handleUpgradeOrTopup(packageId?: string) {
    if (isAuthenticated) {
      openBillingDrawer(packageId);
    } else {
      router.push("/login?mode=register&next=/pricing");
    }
  }

  return (
    <div className="min-h-screen bg-background text-foreground">
      <header className="sticky top-0 z-20 border-b bg-background/95 backdrop-blur">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6">
          <div className="flex min-w-0 flex-wrap items-center gap-3">
            <Link href="/pricing" className="flex items-center gap-2 text-sm font-semibold tracking-tight">
              <Bot aria-hidden="true" className="size-4 text-primary" />
              <span>Rust AI SaaS</span>
            </Link>
            <ProductNav />
          </div>
          <WorkspaceAuthBar />
        </div>
      </header>

      <main className="mx-auto max-w-6xl space-y-14 px-4 py-10 sm:px-6 sm:py-14">
        {/* Hero */}
        <section aria-labelledby="hero-heading" className="space-y-8">
          <div className="max-w-3xl space-y-4">
            <Badge variant="secondary" className="gap-1.5 font-mono text-[11px]">
              <Sparkles aria-hidden="true" className="size-3" />
              <span>v0.4.0 · Axum + Tokio + pgvector + Redis Lua</span>
            </Badge>
            <h1 id="hero-heading" className="text-3xl font-semibold tracking-tight sm:text-4xl">
              生产级 Rust AI 商业化网关与 Hybrid RAG 工作台
            </h1>
            <p className="text-sm leading-relaxed text-muted-foreground sm:text-base">
              从 tree-sitter 代码与文档 AST 精准分块、双路 HNSW + BM25 混合检索，到 pgvector 语义缓存加速、
              Redis 分布式限流与全链路预扣费账本——全栈采用纯 Rust 异步底座构建，开箱即用，支持私有化部署。
            </p>

            <div className="flex flex-wrap items-center gap-3 pt-1">
              {isAuthenticated ? (
                <>
                  <Link href="/" className={buttonVariants({ size: "lg" })}>
                    <span>进入 AI 工作台</span>
                    <ArrowRight aria-hidden="true" className="size-4" />
                  </Link>
                  <Link href="/analytics" className={buttonVariants({ size: "lg", variant: "outline" })}>
                    <BarChart3 aria-hidden="true" className="size-4" />
                    <span>查看用量看板</span>
                  </Link>
                </>
              ) : (
                <>
                  <Link href="/login?mode=register&next=/" className={buttonVariants({ size: "lg" })}>
                    <span>免费注册领 100K Tokens</span>
                    <ArrowRight aria-hidden="true" className="size-4" />
                  </Link>
                  <Link href="/" className={buttonVariants({ size: "lg", variant: "outline" })}>
                    <span>体验工作台</span>
                  </Link>
                </>
              )}
            </div>

            {isAuthenticated && tenant && (
              <div className="inline-flex flex-wrap items-center gap-2 rounded-lg border bg-muted/40 px-3 py-2 text-xs">
                <span className="text-muted-foreground">当前工作区：</span>
                <span className="font-medium">{tenant.name}</span>
                <Badge variant="secondary" className="uppercase">
                  {tenant.plan_tier}
                </Badge>
                <span className="font-mono tabular-nums text-muted-foreground">
                  余额 {tenant.token_balance.toLocaleString("zh-CN")} Tokens · {tenant.rpm_limit} RPM
                </span>
              </div>
            )}
          </div>

          {/* Engineering Benchmark Strip */}
          <dl className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
            {BENCHMARKS.map((item) => (
              <Card key={item.label} className="gap-1.5 p-4">
                <dt className="text-xs text-muted-foreground">{item.label}</dt>
                <dd className="text-2xl font-semibold tracking-tight tabular-nums">{item.value}</dd>
                <p className="text-xs text-muted-foreground">{item.detail}</p>
              </Card>
            ))}
          </dl>
        </section>

        {/* Core Architecture Highlights */}
        <section aria-labelledby="architecture-heading" className="space-y-5">
          <div className="space-y-1">
            <h2 id="architecture-heading" className="text-xl font-semibold tracking-tight">
              四大核心工程能力，直接联动实时工作台
            </h2>
            <p className="text-sm text-muted-foreground">
              每一项能力均已在后端 ai-server 与前端工作台闭环打通，可直接跳转调试。
            </p>
          </div>

          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            <Card className="justify-between gap-4 p-5">
              <div className="space-y-2">
                <div className="flex items-center gap-2 text-sm font-semibold">
                  <FileCode2 aria-hidden="true" className="size-4 text-primary" />
                  <span>Hybrid RAG & AST 精准分块</span>
                </div>
                <p className="text-xs leading-relaxed text-muted-foreground">
                  基于 tree-sitter 解析 Rust / TypeScript / Python 函数与类边界，配合 blake3 增量指纹和
                  pgvector + GIN RRF 双路融排，拒绝在代码块中间撕裂上下文。
                </p>
              </div>
              <div>
                <Link href="/documents" className={buttonVariants({ size: "sm", variant: "outline" })}>
                  <span>打开文档与 AST 解析器</span>
                  <ArrowRight aria-hidden="true" className="size-3.5" />
                </Link>
              </div>
            </Card>

            <Card className="justify-between gap-4 p-5">
              <div className="space-y-2">
                <div className="flex items-center gap-2 text-sm font-semibold">
                  <Zap aria-hidden="true" className="size-4 text-primary" />
                  <span>pgvector 语义缓存与 Epoch 自动失效</span>
                </div>
                <p className="text-xs leading-relaxed text-muted-foreground">
                  按 tenant_id + scope + model + kb_epoch 查找缓存，命中时复用答案并退还预扣费。
                  文档入库或删除会递增 kb_epoch，使旧版本缓存失效。
                </p>
              </div>
              <div>
                <Link href="/analytics" className={buttonVariants({ size: "sm", variant: "outline" })}>
                  <span>查看缓存命中与省币看板</span>
                  <ArrowRight aria-hidden="true" className="size-3.5" />
                </Link>
              </div>
            </Card>

            <Card className="justify-between gap-4 p-5">
              <div className="space-y-2">
                <div className="flex items-center gap-2 text-sm font-semibold">
                  <Gauge aria-hidden="true" className="size-4 text-primary" />
                  <span>Redis 滑窗限流与原子预扣费账本</span>
                </div>
                <p className="text-xs leading-relaxed text-muted-foreground">
                  请求前按滑窗原子限流并预扣 Token，SSE 流式结束或中断后自动结算退差；搭配 HMAC-SHA256 防重放
                  Billing Webhook 实现并发充值与套餐升级。
                </p>
              </div>
              <div>
                <Button type="button" size="sm" variant="outline" onClick={() => handleUpgradeOrTopup()}>
                  <Wallet aria-hidden="true" className="size-3.5" />
                  <span>{isAuthenticated ? "打开账单与配额抽屉" : "注册并体验配额账本"}</span>
                </Button>
              </div>
            </Card>

            <Card className="justify-between gap-4 p-5">
              <div className="space-y-2">
                <div className="flex items-center gap-2 text-sm font-semibold">
                  <ShieldCheck aria-hidden="true" className="size-4 text-primary" />
                  <span>Fail-Closed 生产安全网关与可观测性</span>
                </div>
                <p className="text-xs leading-relaxed text-muted-foreground">
                  生产环境启动前强制校验密钥长度、HTTPS CORS 白名单与认证开关；内置安全响应头、X-Request-Id 透传、
                  Prometheus /metrics 与 W3C OTLP 分布式追踪。
                </p>
              </div>
              <div className="flex flex-wrap gap-2">
                <Link href="/" className={buttonVariants({ size: "sm", variant: "outline" })}>
                  <span>进入对话工作台</span>
                  <ArrowRight aria-hidden="true" className="size-3.5" />
                </Link>
                <Link href="/settings/api-keys" className={buttonVariants({ size: "sm", variant: "ghost" })}>
                  <KeyRound aria-hidden="true" className="size-3.5" />
                  <span>API Keys</span>
                </Link>
              </div>
            </Card>
          </div>
        </section>

        {/* Pricing Tiers */}
        <section aria-labelledby="pricing-heading" className="space-y-6">
          <div className="flex flex-wrap items-end justify-between gap-3">
            <div className="space-y-1">
              <h2 id="pricing-heading" className="text-xl font-semibold tracking-tight">
                清晰透明的 SaaS 套餐与扩容方案
              </h2>
              <p className="text-sm text-muted-foreground">
                额度与限流档位直接对应后端数据库与 Billing Webhook 套餐定义，支持随时叠加 Token 充值包。
              </p>
            </div>
            <Badge variant="outline" className="font-mono text-[11px]">
              账本支持预扣、结算与退款
            </Badge>
          </div>

          <div className="grid grid-cols-1 gap-5 lg:grid-cols-3">
            {TIERS.map((tier) => {
              const isCurrent = isAuthenticated && tenant?.plan_tier === tier.id;
              return (
                <Card
                  key={tier.id}
                  className={cn(
                    "justify-between gap-6 p-6",
                    tier.highlight && "border-primary ring-1 ring-primary/20",
                  )}
                >
                  <div className="space-y-5">
                    <div className="flex items-start justify-between gap-2">
                      <div>
                        <h3 className="text-lg font-semibold">{tier.name}</h3>
                        <p className="mt-1 text-xs leading-relaxed text-muted-foreground">{tier.tagline}</p>
                      </div>
                      {tier.highlight && <Badge>推荐团队</Badge>}
                      {isCurrent && <Badge variant="secondary">当前套餐</Badge>}
                    </div>

                    <div className="space-y-1 border-y py-4">
                      <div className="flex items-baseline gap-2">
                        <span className="text-3xl font-semibold tracking-tight tabular-nums">{tier.price}</span>
                        <span className="font-mono text-xs text-muted-foreground">{tier.unit}</span>
                      </div>
                      <p className="font-mono text-xs tabular-nums text-muted-foreground">
                        {tier.tokens} · {tier.rpm}
                      </p>
                    </div>

                    <ul className="space-y-2.5 text-xs">
                      {tier.features.map((feature) => (
                        <li key={feature} className="flex items-start gap-2">
                          <Check aria-hidden="true" className="mt-0.5 size-3.5 shrink-0 text-primary" />
                          <span>{feature}</span>
                        </li>
                      ))}
                    </ul>
                  </div>

                  <div>
                    {tier.id === "free" ? (
                      isAuthenticated ? (
                        <Link
                          href="/"
                          className={cn(
                            buttonVariants({ variant: isCurrent ? "secondary" : "outline" }),
                            "w-full",
                          )}
                        >
                          {isCurrent ? "当前套餐 · 前往工作台" : "前往工作台"}
                        </Link>
                      ) : (
                        <Link href="/login?mode=register&next=/" className={cn(buttonVariants({ variant: "outline" }), "w-full")}>
                          免费注册领取 100K Tokens
                        </Link>
                      )
                    ) : (
                      <Button
                        type="button"
                        variant={tier.highlight ? "default" : "outline"}
                        className="w-full"
                        onClick={() => handleUpgradeOrTopup(tier.id === "pro" ? "pro_monthly" : "enterprise_pack")}
                      >
                        {isAuthenticated ? `升级意图（${tier.name}）` : `注册后查看 ${tier.name} 升级方案`}
                      </Button>
                    )}
                  </div>
                </Card>
              );
            })}
          </div>

          {/* Starter Token Top-Up Strip */}
          <Card className="flex flex-col justify-between gap-4 bg-muted/35 p-5 sm:flex-row sm:items-center">
            <div className="space-y-1">
              <div className="flex flex-wrap items-center gap-2">
                <Badge variant="outline" className="font-mono text-[11px]">
                  topup_100k
                </Badge>
                <h3 className="text-sm font-semibold">Starter Token Top-Up · 按需增量加油包</h3>
              </div>
              <p className="text-xs text-muted-foreground">
                $5 USD，付款确认后到账 <span className="font-mono font-medium tabular-nums">100,000 Tokens</span>，
                保留当前套餐等级（Free / Pro / Enterprise）与现有 RPM 限流上限，适合流量峰值弹性扩容。
              </p>
            </div>
            <Button type="button" variant="outline" className="shrink-0" onClick={() => handleUpgradeOrTopup("topup_100k")}>
              <Database aria-hidden="true" className="size-3.5" />
              <span>{isAuthenticated ? "Token 充值意图" : "登录后查看充值方案"}</span>
            </Button>
          </Card>
        </section>

        {/* Comparison Table */}
        <section aria-labelledby="compare-heading" className="space-y-4">
          <div className="flex items-center gap-2">
            <Layers aria-hidden="true" className="size-4 text-primary" />
            <h2 id="compare-heading" className="text-lg font-semibold tracking-tight">
              套餐能力矩阵对比
            </h2>
          </div>

          <Card className="overflow-hidden p-0">
            <div className="overflow-x-auto">
              <table className="w-full min-w-[640px] border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b bg-muted/40 text-muted-foreground">
                    <th className="px-4 py-3 font-medium">能力维度</th>
                    <th className="px-4 py-3 font-medium">Free</th>
                    <th className="px-4 py-3 font-medium text-foreground">Pro</th>
                    <th className="px-4 py-3 font-medium">Enterprise</th>
                  </tr>
                </thead>
                <tbody className="divide-y">
                  {COMPARISON_ROWS.map((row) => (
                    <tr key={row.capability} className="hover:bg-muted/20">
                      <td className="px-4 py-3 font-medium">{row.capability}</td>
                      <td className="px-4 py-3 text-muted-foreground">{row.free}</td>
                      <td className="px-4 py-3 font-medium">{row.pro}</td>
                      <td className="px-4 py-3 text-muted-foreground">{row.enterprise}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>
        </section>
      </main>

      <footer className="border-t bg-muted/20">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-4 px-4 py-6 text-xs text-muted-foreground sm:px-6">
          <div className="flex items-center gap-2">
            <Bot aria-hidden="true" className="size-4 text-foreground" />
            <span className="font-medium text-foreground">Rust AI SaaS</span>
            <span>· Axum + Tokio + pgvector + Redis</span>
          </div>
          <nav aria-label="页脚导航" className="flex flex-wrap items-center gap-4">
            <Link href="/" className="hover:text-foreground">
              AI 工作台
            </Link>
            <Link href="/documents" className="hover:text-foreground">
              文档 AST 解析
            </Link>
            <Link href="/analytics" className="hover:text-foreground">
              用量看板
            </Link>
            <Link href="/settings/api-keys" className="hover:text-foreground">
              API Keys
            </Link>
            <Link href="/login?mode=register" className="hover:text-foreground">
              免费注册
            </Link>
          </nav>
        </div>
      </footer>
    </div>
  );
}
