import { Send, Square } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import type { WorkspaceMode } from "./useWorkspaceChat";

interface ComposerProps {
  mode: WorkspaceMode;
  ready: boolean;
  input: string;
  onInput: (input: string) => void;
  onSend: () => void;
  onStop: () => void;
  isStreaming: boolean;
  isAnalyzing: boolean;
  agentRunBlocked: boolean;
}

export function Composer({
  mode, ready, input, onInput, onSend, onStop, isStreaming, isAnalyzing, agentRunBlocked,
}: ComposerProps) {
  const deepAnalysisMode = mode === "analysis";
  const ragMode = mode === "rag";
  const agentMode = mode === "tools";
  const agentRunMode = mode === "agent";
  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing && e.nativeEvent.keyCode !== 229) {
      e.preventDefault();
      e.currentTarget.form?.requestSubmit();
    }
  };

  return (
    <div className="border-t bg-background/80 p-3 backdrop-blur-sm sm:p-4">
      <form className="mx-auto max-w-3xl" onSubmit={(event) => {
        event.preventDefault();
        onSend();
      }}>
        <div className="relative rounded-xl border bg-card shadow-xs focus-within:ring-1 focus-within:ring-ring">
          <Textarea
            aria-label="聊天消息输入框"
            value={input}
            onChange={(e) => onInput(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder={
              deepAnalysisMode
                ? "输入需分析的技术栈或主题（将直接渲染为强类型可视化卡片）..."
                : agentRunMode
                  ? "输入需要 Agent 规划和执行的目标…"
                  : agentMode
                  ? "输入工程或知识库任务（Agent 将实时展示可折叠的工具调用与自愈重试轨迹）..."
                  : ragMode
                    ? "基于已入库文档与代码库提问（将自动双路召回并输出可点击 [^1] 引用角标）..."
                    : "向 Rust 流式后端发送消息... (Enter 发送，Shift+Enter 换行)"
            }
            className="min-h-[50px] max-h-36 resize-none border-0 bg-transparent p-3 text-xs shadow-none focus-visible:ring-0"
            rows={1}
          />
          <div className="flex items-center justify-between border-t px-3 py-2 text-xs">
            <div className="flex items-center gap-1.5 text-muted-foreground">
              <span className="text-[11px]">
                {deepAnalysisMode
                  ? "模式：结构化 JSON 评估"
                  : agentRunMode
                    ? "模式：Agent 规划与审批"
                    : agentMode
                    ? "模式：Agent 多步工具调用 + 自愈轨迹"
                    : ragMode
                      ? "模式：RAG 混合检索 + 原文溯源"
                      : "模式：SSE 实时打字机"}
              </span>
            </div>
            <div className="flex items-center gap-2">
              {isStreaming ? (
                <Button
                  type="button"
                  size="sm"
                  variant="destructive"
                  className="h-7 gap-1 px-2.5 text-xs"
                  onClick={onStop}
                >
                  <Square className="h-3 w-3" />
                  <span>停止生成</span>
                </Button>
              ) : (
                <Button
                  type="submit"
                  size="sm"
                  disabled={!ready || !input.trim() || isAnalyzing || agentRunBlocked}
                  className="h-7 gap-1 px-3 text-xs"
                >
                  <Send className="h-3 w-3" />
                  <span>{isAnalyzing ? "正在生成..." : "发送"}</span>
                </Button>
              )}
            </div>
          </div>
        </div>
      </form>
    </div>
  );
}
