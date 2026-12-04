// The "Reconnecting" indicator of the top navigation: shown while any live connection (the
// metrics SSE stream, a match or replay WebSocket) is trying to come back.

const sources = new Set<string>();

/** Marks `source` as reconnecting (or not); the indicator shows while any source is. */
export function setReconnecting(source: string, on: boolean): void {
  if (on) sources.add(source);
  else sources.delete(source);
  const el = document.getElementById("conn");
  if (!el) return;
  el.hidden = sources.size === 0;
  el.title = [...sources].join(", ");
}
