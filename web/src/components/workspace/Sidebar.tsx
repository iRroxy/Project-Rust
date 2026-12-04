import { memo } from "react";
import Link from "next/link";
import { BarChart3, Bot, CreditCard, FileCode2, KeyRound, MessageSquare, Plus, Trash2 } from "lucide-react";
import { Button, buttonVariants } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { ScrollArea } from "@/components/ui/scroll-area";
import { cn } from "@/lib/utils";
import type { Conversation } from "@/types/api";

interface SidebarProps {
  ready: boolean;
  activeId: string | null;
  conversations: Conversation[];
  onNew: () => void;
  onSelect: (id: string) => void;
  onDelete: (event: React.MouseEvent, id: string) => void;
}

export const Sidebar = memo(function Sidebar({
  ready, activeId, conversations, onNew, onSelect, onDelete,
}: SidebarProps) {
  return (
    <aside className="flex w-64 flex-col border-r bg-muted/20">
      <div className="flex items-center justify-between border-b p-3">
        <div className="flex items-center gap-2 font-semibold">
          <Bot className="h-5 w-5 text-primary" />
          <span className="text-sm">Rust AI SaaS</span>
        </div>
        <Button
          size="sm"
          variant="outline"
          className="h-8 gap-1 px-2 text-xs"
          disabled={!ready}
          onClick={onNew}
        >
          <Plus className="h-3.5 w-3.5" />
          <span>新建会话</span>
        </Button>
      </div>

      <ScrollArea className="flex-1 p-2">
        {conversations.length === 0 ? (
          <div className="p-4 text-center text-xs text-muted-foreground">
            暂无历史会话，点击上方新建
          </div>
        ) : (
          <div className="space-y-1">
            {conversations.map((conv) => {
              const isActive = conv.id === activeId;
              return (
                <div
                  key={conv.id}
                  className={`group flex items-center justify-between rounded-md px-1.5 py-1 text-xs transition-colors ${
                    isActive
                      ? "bg-accent text-accent-foreground font-medium"
                      : "hover:bg-muted/80 text-muted-foreground"
                  }`}
                >
                  <button
                    type="button"
                    onClick={() => onSelect(conv.id)}
                    className="flex min-w-0 flex-1 items-center gap-2 px-1.5 py-1 text-left"
                  >
                    <MessageSquare className="h-3.5 w-3.5 shrink-0 opacity-70" />
                    <span className="truncate">{conv.title || "新对话"}</span>
                  </button>
                  <Button
                    size="icon"
                    variant="ghost"
                    aria-label={`删除会话 ${conv.title || "新对话"}`}
                    className="h-6 w-6 shrink-0 opacity-0 transition-opacity group-hover:opacity-100 focus-visible:opacity-100"
                    onClick={(e) => onDelete(e, conv.id)}
                  >
                    <Trash2 className="h-3 w-3 text-destructive" />
                  </Button>
                </div>
              );
            })}
          </div>
        )}
      </ScrollArea>

      <nav aria-label="工作台导航" className="space-y-1 border-t p-2">
        <Link
          href="/analytics"
          className={cn(
            buttonVariants({ size: "sm", variant: "ghost" }),
            "w-full justify-start gap-2 text-xs text-muted-foreground hover:text-foreground"
          )}
        >
          <BarChart3 className="h-3.5 w-3.5 text-primary" />
          <span>用量与缓存分析</span>
        </Link>
        <Link
          href="/documents"
          className={cn(
            buttonVariants({ size: "sm", variant: "ghost" }),
            "w-full justify-start gap-2 text-xs text-muted-foreground hover:text-foreground"
          )}
        >
          <FileCode2 className="h-3.5 w-3.5 text-primary" />
          <span>文档与代码 AST 解析</span>
        </Link>
        <Link
          href="/settings/api-keys"
          className={cn(
            buttonVariants({ size: "sm", variant: "ghost" }),
            "w-full justify-start gap-2 text-xs text-muted-foreground hover:text-foreground"
          )}
        >
          <KeyRound className="h-3.5 w-3.5 text-primary" />
          <span>API Keys 与租户设置</span>
        </Link>
        <Link
          href="/pricing"
          className={cn(
            buttonVariants({ size: "sm", variant: "ghost" }),
            "w-full justify-start gap-2 text-xs text-muted-foreground hover:text-foreground"
          )}
        >
          <CreditCard className="h-3.5 w-3.5 text-primary" />
          <span>产品与套餐</span>
        </Link>
      </nav>

      {/* Engine status banner */}
      <div className="border-t p-3 text-[11px] text-muted-foreground">
        <div className="flex items-center justify-between">
          <span>后端引擎</span>
          <Badge variant="outline" className="font-mono text-[10px]">
            Axum + Tokio
          </Badge>
        </div>
      </div>
    </aside>
  );
});
