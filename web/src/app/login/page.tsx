"use client";

import { Suspense, useState, type FormEvent } from "react";
import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { ArrowLeft, Bot } from "lucide-react";
import { useAuth } from "@/components/AuthProvider";
import { Button, buttonVariants } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { ApiError } from "@/lib/api";

function safeReturnPath(value: string | null): string {
  if (!value?.startsWith("/") || value.startsWith("//") || /[\\\t\n\r]/.test(value)) return "/";
  const target = new URL(value, "https://workspace.invalid");
  return target.pathname.startsWith("//") ? "/" : value;
}

function LoginContent() {
  const params = useSearchParams();
  const registering = params.get("mode") === "register";
  const expired = params.get("reason") === "expired";
  const safeNext = safeReturnPath(params.get("next"));

  function modeHref(register: boolean) {
    const query = new URLSearchParams();
    if (register) query.set("mode", "register");
    if (safeNext !== "/") query.set("next", safeNext);
    if (expired) query.set("reason", "expired");
    return query.size ? `/login?${query}` : "/login";
  }

  return (
    <>
      <nav className="grid grid-cols-2 gap-1 rounded-lg bg-muted p-1" aria-label="账户操作">
        <Link
          href={modeHref(false)}
          replace
          aria-current={registering ? undefined : "page"}
          className={buttonVariants({ variant: registering ? "ghost" : "outline", size: "sm" })}
        >
          登录
        </Link>
        <Link
          href={modeHref(true)}
          replace
          aria-current={registering ? "page" : undefined}
          className={buttonVariants({ variant: registering ? "outline" : "ghost", size: "sm" })}
        >
          注册工作区
        </Link>
      </nav>
      {expired && (
        <p role="status" className="rounded-lg border border-primary/20 bg-muted px-3 py-2 text-sm">
          会话已过期或此页面需要身份验证，请登录后继续。
        </p>
      )}
      <LoginForm key={registering ? "register" : "login"} registering={registering} safeNext={safeNext} />
    </>
  );
}

function LoginForm({ registering, safeNext }: { registering: boolean; safeNext: string }) {
  const { login, register } = useAuth();
  const router = useRouter();
  const [showPassword, setShowPassword] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<{ message: string; field?: "email" | "password" } | null>(null);
  const passwordDescription = [
    registering ? "password-help" : null,
    error?.field === "password" ? "auth-error" : null,
  ].filter(Boolean).join(" ");

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (submitting) return;
    const form = event.currentTarget;
    const emailInput = form.elements.namedItem("email") as HTMLInputElement;
    const passwordInput = form.elements.namedItem("password") as HTMLInputElement;
    const email = emailInput.value.trim();
    const password = passwordInput.value;

    if (!email || emailInput.validity.typeMismatch) {
      setError({ message: "请输入有效的邮箱地址。", field: "email" });
      emailInput.focus();
      return;
    }
    if (!password || (registering && Array.from(password).length < 8)) {
      setError({ message: registering ? "密码至少需要 8 个字符。" : "请输入密码。", field: "password" });
      passwordInput.focus();
      return;
    }

    setError(null);
    setSubmitting(true);
    try {
      if (registering) {
        const workspaceName = String(new FormData(form).get("workspace_name") ?? "").trim();
        await register({ email, password, workspace_name: workspaceName || undefined });
      } else {
        await login({ email, password });
      }
      router.replace(safeNext);
    } catch (error) {
      setError({ message: error instanceof ApiError ? error.message : "无法登录或注册，请稍后重试。" });
      setSubmitting(false);
    }
  }

  return (
    <form noValidate onSubmit={handleSubmit} className="space-y-4" aria-busy={submitting}>
      {registering && (
        <div className="space-y-1.5">
          <label htmlFor="workspace-name" className="font-medium">工作区名称 <span className="text-muted-foreground">（可选）</span></label>
          <Input id="workspace-name" name="workspace_name" autoComplete="organization" maxLength={120} disabled={submitting} />
        </div>
      )}
      <div className="space-y-1.5">
        <label htmlFor="auth-email" className="font-medium">邮箱</label>
        <Input
          id="auth-email"
          name="email"
          type="email"
          autoComplete="username"
          required
          disabled={submitting}
          aria-invalid={error?.field === "email"}
          aria-describedby={error?.field === "email" ? "auth-error" : undefined}
        />
      </div>
      <div className="space-y-1.5">
        <label htmlFor="auth-password" className="font-medium">密码</label>
        <div className="flex items-center gap-2">
          <Input
            id="auth-password"
            name="password"
            type={showPassword ? "text" : "password"}
            autoComplete={registering ? "new-password" : "current-password"}
            minLength={registering ? 8 : undefined}
            required
            disabled={submitting}
            aria-invalid={error?.field === "password"}
            aria-describedby={passwordDescription || undefined}
          />
          <Button
            type="button"
            variant="outline"
            size="sm"
            aria-controls="auth-password"
            onClick={() => setShowPassword((shown) => !shown)}
          >
            {showPassword ? "隐藏密码" : "显示密码"}
          </Button>
        </div>
        {registering && <p id="password-help" className="text-xs text-muted-foreground">至少 8 个字符。</p>}
      </div>
      {error && (
        <p id="auth-error" role="alert" className="rounded-lg border border-destructive/20 bg-destructive/10 px-3 py-2 text-destructive">
          {error.message}
        </p>
      )}
      <Button type="submit" className="w-full" disabled={submitting}>
        {registering ? (submitting ? "注册中…" : "注册工作区") : (submitting ? "登录中…" : "登录")}
      </Button>
      {registering && <p className="text-center text-xs text-muted-foreground">新工作区获赠 100,000 免费 tokens。</p>}
    </form>
  );
}

export default function LoginPage() {
  return (
    <main className="grid flex-1 place-items-center bg-muted/20 px-4 py-10 text-foreground">
      <Card className="w-full max-w-md gap-5 p-5 sm:p-6">
        <h1 className="flex items-center gap-2 text-base font-semibold">
          <Bot aria-hidden="true" className="size-5 text-primary" />
          Rust AI SaaS
        </h1>
        <Suspense fallback={<p role="status" className="text-muted-foreground">正在加载登录表单…</p>}>
          <LoginContent />
        </Suspense>
        <div className="flex flex-wrap items-center justify-between gap-2 border-t pt-3">
          <Link href="/" className={buttonVariants({ size: "sm", variant: "ghost" })}>
            <ArrowLeft aria-hidden="true" className="size-3.5" />
            返回工作台（开发模式）
          </Link>
          <Link href="/pricing" className={buttonVariants({ size: "sm", variant: "ghost" })}>
            产品与套餐
          </Link>
        </div>
      </Card>
    </main>
  );
}
