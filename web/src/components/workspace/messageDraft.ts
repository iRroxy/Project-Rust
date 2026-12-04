export function createMessageDraft(messageId: string) {
  let text = "";
  let pending = "";
  let frame: number | undefined;
  const listeners = new Set<() => void>();

  return {
    messageId,
    getSnapshot: () => text,
    subscribe(listener: () => void) {
      listeners.add(listener);
      return () => { listeners.delete(listener); };
    },
    append(chunk: string) {
      pending += chunk;
      if (frame !== undefined) return;
      frame = requestAnimationFrame(() => {
        frame = undefined;
        text += pending;
        pending = "";
        for (const listener of listeners) listener();
      });
    },
    finish() {
      if (frame !== undefined) cancelAnimationFrame(frame);
      frame = undefined;
      text += pending;
      pending = "";
      return text;
    },
  };
}

export type MessageDraft = ReturnType<typeof createMessageDraft>;
