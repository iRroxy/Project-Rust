"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { BarChart3, Bot, CreditCard, FileCode2 } from "lucide-react";
import { buttonVariants } from "@/components/ui/button";
import { cn } from "@/lib/utils";

const NAV_ITEMS = [
  { href: "/", label: "工作台", icon: Bot },
  { href: "/documents", label: "文档解析", icon: FileCode2 },
  { href: "/analytics", label: "用量分析", icon: BarChart3 },
  { href: "/pricing", label: "产品与套餐", icon: CreditCard },
] as const;

export function ProductNav() {
  const pathname = usePathname();

  return (
    <nav aria-label="产品导航" className="flex flex-wrap items-center gap-1">
      {NAV_ITEMS.map(({ href, label, icon: Icon }) => {
        const active = pathname === href;
        return (
          <Link
            key={href}
            href={href}
            aria-current={active ? "page" : undefined}
            className={cn(
              buttonVariants({
                size: "sm",
                variant: active ? "secondary" : "ghost",
              }),
              "gap-1.5 text-xs",
            )}
          >
            <Icon aria-hidden="true" className="size-3.5" />
            <span>{label}</span>
          </Link>
        );
      })}
    </nav>
  );
}
