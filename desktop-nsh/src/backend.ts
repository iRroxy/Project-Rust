import { resource } from "nsh";

const origin = "http://127.0.0.1:3000";
export type BackendStatus = "checking" | "online" | "offline";

async function request<T>(
  path: string,
  init: RequestInit,
  lifetime: AbortSignal,
  timeout: number,
  read: (response: Response) => Promise<T>,
): Promise<T> {
  const controller = new AbortController();
  const abort = () => controller.abort();
  if (lifetime.aborted) abort();
  else lifetime.addEventListener("abort", abort, { once: true });
  const timer = setTimeout(abort, timeout);
  try {
    return await read(await fetch(origin + path, { ...init, signal: controller.signal }));
  } finally {
    clearTimeout(timer);
    lifetime.removeEventListener("abort", abort);
  }
}

export function probeBackend() {
  const health = resource(async ({ signal: lifetime }) => {
    try {
      return await request("/api/health", {}, lifetime, 2000, async (response) => {
        if (!response.ok) return false;
        const body = await response.json();
        return body?.status === "ok";
      });
    } catch {
      return false;
    }
  });
  return {
    status(): BackendStatus {
      if (health.loading()) return "checking";
      return health() ? "online" : "offline";
    },
    refresh: health.refetch,
  };
}

export async function requestReply(prompt: string, lifetime: AbortSignal): Promise<string | null> {
  try {
    return await request("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt }),
    }, lifetime, 8000, async (response) => {
      if (!response.ok) return null;
      const body = await response.json();
      return typeof body?.reply === "string" && body.reply.trim() ? body.reply.trim() : null;
    });
  } catch {
    return null;
  }
}
