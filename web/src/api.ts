import { decode } from "@msgpack/msgpack";

import type {
  Frame,
  LeagueReport,
  MatchInfo,
  MetricPoint,
  ModelInfo,
  ReplaySummary,
  RunSummary,
  ServerInfo,
} from "./types";

async function json<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.error ?? `${res.status} ${res.statusText}`);
  }
  return res.json() as Promise<T>;
}

export const getServerInfo = () => fetch("/api/server").then((r) => json<ServerInfo>(r));
export const listMatches = () => fetch("/api/matches").then((r) => json<MatchInfo[]>(r));
export const listReplays = () => fetch("/api/replays").then((r) => json<ReplaySummary[]>(r));
export const listModels = () => fetch("/api/models").then((r) => json<ModelInfo[]>(r));
export const listRuns = () => fetch("/api/runs").then((r) => json<RunSummary[]>(r));
/** League report of a run, or `null` when the run is not a league. */
export const getLeague = (runId: string) =>
  fetch(`/api/leagues/${encodeURIComponent(runId)}`).then((r) =>
    r.status === 404 ? null : json<LeagueReport>(r),
  );

/** Response body as text, for lists that are compared before they are parsed. */
export async function getText(url: string): Promise<string> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
  return res.text();
}

/** All metric points of a run (up to ~15 MB), read as a stream so the caller can show byte
 * progress; `total` is `null` when the server sends no `content-length`. */
export async function fetchMetrics(
  runId: string,
  onProgress?: (loaded: number, total: number | null) => void,
): Promise<MetricPoint[]> {
  const res = await fetch(`/api/metrics?run_id=${encodeURIComponent(runId)}`);
  if (!res.ok || !res.body) return json<MetricPoint[]>(res);
  const header = Number(res.headers.get("content-length"));
  const total = Number.isFinite(header) && header > 0 ? header : null;
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  const parts: string[] = [];
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    loaded += value.byteLength;
    parts.push(decoder.decode(value, { stream: true }));
    onProgress?.(loaded, total);
  }
  parts.push(decoder.decode());
  return JSON.parse(parts.join("")) as MetricPoint[];
}

export function createMatch(body: Record<string, unknown>): Promise<MatchInfo> {
  return fetch("/api/matches", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(body),
  }).then((r) => json<MatchInfo>(r));
}

export function stopMatch(id: string): Promise<Response> {
  return fetch(`/api/matches/${id}/control`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ stop: true }),
  });
}

export type Command =
  | { cmd: "speed"; value: number }
  | { cmd: "pause" }
  | { cmd: "play" }
  | { cmd: "seek"; tick: number };

/** WebSocket to a live match or a replay; frames are MessagePack, commands JSON. */
export class Stream {
  private ws: WebSocket;

  constructor(path: string, onFrame: (f: Frame) => void, onClose: () => void) {
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    this.ws = new WebSocket(`${proto}//${location.host}${path}`);
    this.ws.binaryType = "arraybuffer";
    this.ws.onmessage = (ev) => onFrame(decode(new Uint8Array(ev.data as ArrayBuffer)) as Frame);
    this.ws.onclose = onClose;
  }

  send(c: Command): void {
    if (this.ws.readyState === WebSocket.OPEN) this.ws.send(JSON.stringify(c));
  }

  close(): void {
    this.ws.onclose = null;
    this.ws.close();
  }
}
