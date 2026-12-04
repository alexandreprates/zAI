/**
 * Shared data store: server info, the run / replay / league lists (polled every 15 s, only
 * while a screen subscribes), an in-memory cache of parsed metrics per run, the SSE
 * subscription that keeps cached metrics live, and cached league reports.
 */

import { fetchMetrics, getLeague, getServerInfo, getText } from "./api";
import { exactSeeds, splitReplays } from "./episodes";
import { appendPoint, buildMetrics, ensureClock, rawId, type RunMetrics } from "./metrics";
import type { LeagueReport, LeagueSummary, MetricEvent, ReplaySummary, RunSummary, ServerInfo } from "./types";

type Listener = () => void;

const LIST_POLL_MS = 15_000;
const LEAGUE_TTL_MS = 30_000;
/** Parsed runs kept in memory (each is a few MB of numbers). */
const MAX_CACHED_RUNS = 4;

// ---------------------------------------------------------------------------------------------
// Server info

let server: ServerInfo | null = null;
let serverPromise: Promise<ServerInfo | null> | null = null;

/** `GET /api/server` once; `null` for servers without the endpoint. */
export function loadServer(): Promise<ServerInfo | null> {
  serverPromise ??= getServerInfo()
    .catch(() => null)
    .then((s) => (server = s));
  return serverPromise;
}

export const serverInfo = (): ServerInfo | null => server;
export const isReadOnly = (): boolean => server?.read_only === true;

// ---------------------------------------------------------------------------------------------
// Lists

export interface Lists {
  /** False until the first successful fetch. */
  loaded: boolean;
  error: string | null;
  runs: RunSummary[];
  replays: ReplaySummary[];
  /** Ids of the runs that have a league report. */
  leagues: Set<string>;
  /** Replays recorded under a run (`match_id` is a run id). */
  byRun: Map<string, ReplaySummary[]>;
  /** Replays of live matches. */
  standalone: ReplaySummary[];
}

const lists: Lists = {
  loaded: false,
  error: null,
  runs: [],
  replays: [],
  leagues: new Set(),
  byRun: new Map(),
  standalone: [],
};
const listListeners = new Set<Listener>();
const listText = { runs: "", replays: "", leagues: "" };
let listTimer: number | undefined;
let listFetch: Promise<void> | null = null;

/** The current lists (the same object, mutated on refresh). */
export const getLists = (): Lists => lists;

/** Episodes recorded under a run, in the order the server lists them (newest first). */
export const runReplays = (runId: string): ReplaySummary[] => lists.byRun.get(runId) ?? [];

let seeds = new Map<string, string>();

/** The seed of a replay as the server wrote it (`ReplaySummary.seed` is rounded past 2^53). */
export const replaySeed = (id: string): string | null => seeds.get(id) ?? null;

/** Refetches the lists now; listeners are called only when something changed. */
export function refreshLists(): Promise<void> {
  listFetch ??= (async () => {
    try {
      const [runs, replays, leagues] = await Promise.all([
        getText("/api/runs"),
        getText("/api/replays"),
        getText("/api/leagues").catch(() => "[]"),
      ]);
      const changed =
        !lists.loaded || lists.error !== null || runs !== listText.runs || replays !== listText.replays || leagues !== listText.leagues;
      if (runs !== listText.runs) lists.runs = JSON.parse(runs) as RunSummary[];
      if (replays !== listText.replays) {
        lists.replays = JSON.parse(replays) as ReplaySummary[];
        seeds = exactSeeds(replays);
      }
      if (leagues !== listText.leagues) {
        lists.leagues = new Set((JSON.parse(leagues) as LeagueSummary[]).map((l) => l.id));
      }
      Object.assign(listText, { runs, replays, leagues });
      lists.loaded = true;
      lists.error = null;
      if (changed) {
        const split = splitReplays(lists.replays, new Set(lists.runs.map((r) => r.run_id)));
        lists.byRun = split.byRun;
        lists.standalone = split.standalone;
        for (const cb of [...listListeners]) cb();
      }
    } catch (e) {
      const message = (e as Error).message;
      if (lists.error !== message) {
        lists.error = message;
        for (const cb of [...listListeners]) cb();
      }
    } finally {
      listFetch = null;
    }
  })();
  return listFetch;
}

/**
 * Subscribes a screen to the lists: `cb` runs when they change. The first subscriber starts
 * the 15 s poll (and an immediate fetch); the last one to leave stops it.
 */
export function useLists(cb: Listener): () => void {
  listListeners.add(cb);
  if (listListeners.size === 1) {
    listTimer = window.setInterval(() => {
      if (!document.hidden) void refreshLists();
    }, LIST_POLL_MS);
  }
  void refreshLists();
  return () => {
    listListeners.delete(cb);
    if (listListeners.size === 0) window.clearInterval(listTimer);
  };
}

// ---------------------------------------------------------------------------------------------
// Metrics cache

type Progress = (loaded: number, total: number | null) => void;

interface Load {
  promise: Promise<RunMetrics>;
  progress: Set<Progress>;
  /** SSE messages that arrived while the fetch was in flight. */
  queued: MetricEvent[];
}

const metricsCache = new Map<string, RunMetrics>();
const metricsLoads = new Map<string, Load>();

/** Parsed metrics of a run if they are already in memory. */
export const peekMetrics = (runId: string): RunMetrics | null => metricsCache.get(runId) ?? null;

/**
 * Metrics of a run: fetched and parsed once, then served from memory (switching tabs never
 * refetches). `onProgress` gets the byte progress of the streamed download.
 */
export function loadMetrics(runId: string, onProgress?: Progress): Promise<RunMetrics> {
  const cached = metricsCache.get(runId);
  if (cached) {
    // Most recently used last.
    metricsCache.delete(runId);
    metricsCache.set(runId, cached);
    return Promise.resolve(cached);
  }
  let load = metricsLoads.get(runId);
  if (!load) {
    const fresh: Load = { promise: Promise.resolve(null as unknown as RunMetrics), progress: new Set(), queued: [] };
    fresh.promise = fetchMetrics(runId, (loaded, total) => {
      for (const cb of fresh.progress) cb(loaded, total);
    })
      .then((points) => {
        const m = buildMetrics(runId, points);
        for (const ev of fresh.queued) applyEvent(m, ev);
        metricsCache.set(runId, m);
        while (metricsCache.size > MAX_CACHED_RUNS) {
          const oldest = metricsCache.keys().next().value;
          if (oldest === undefined) break;
          metricsCache.delete(oldest);
        }
        return m;
      })
      .finally(() => metricsLoads.delete(runId));
    metricsLoads.set(runId, fresh);
    load = fresh;
  }
  if (onProgress) load.progress.add(onProgress);
  return load.promise;
}

// ---------------------------------------------------------------------------------------------
// Live metric updates (SSE)

export type LiveState = "idle" | "open" | "reconnecting";

/** `changed` are `rawId`s of the series that got points; `added` when a series is new. */
export type MetricsListener = (runId: string, changed: string[], added: boolean) => void;

const metricsListeners = new Set<MetricsListener>();
const liveListeners = new Set<Listener>();
let source: EventSource | null = null;
let live: LiveState = "idle";

export const liveState = (): LiveState => live;

function setLive(state: LiveState): void {
  if (state === live) return;
  live = state;
  for (const cb of [...liveListeners]) cb();
}

/** Calls `cb` when the SSE connection state changes. */
export function onLiveState(cb: Listener): () => void {
  liveListeners.add(cb);
  return () => liveListeners.delete(cb);
}

function applyEvent(m: RunMetrics, ev: MetricEvent): { changed: string[]; added: boolean } {
  const wall = Date.now() / 1000;
  const changed: string[] = [];
  let added = false;
  for (const [key, value] of Object.entries(ev.scalars)) {
    if (typeof value !== "number" || !Number.isFinite(value)) continue;
    if (appendPoint(m, ev.model, key, ev.step, wall, value)) added = true;
    changed.push(rawId(ev.model, key));
  }
  ensureClock(m);
  return { changed, added };
}

function onMessage(ev: MessageEvent<string>): void {
  let msg: MetricEvent;
  try {
    msg = JSON.parse(ev.data) as MetricEvent;
  } catch {
    return;
  }
  const m = metricsCache.get(msg.run_id);
  if (!m) {
    metricsLoads.get(msg.run_id)?.queued.push(msg);
    return;
  }
  const { changed, added } = applyEvent(m, msg);
  if (changed.length === 0) return;
  for (const cb of [...metricsListeners]) cb(msg.run_id, changed, added);
}

/**
 * Subscribes to live metric points. While anyone subscribes, one `EventSource` on
 * `/api/metrics/stream` appends to every cached run and `cb` is told which series changed.
 */
export function subscribeMetrics(cb: MetricsListener): () => void {
  metricsListeners.add(cb);
  if (!source) {
    source = new EventSource("/api/metrics/stream");
    source.onopen = () => setLive("open");
    source.onerror = () => setLive("reconnecting"); // EventSource retries by itself
    source.onmessage = onMessage;
  }
  return () => {
    metricsListeners.delete(cb);
    if (metricsListeners.size === 0 && source) {
      source.close();
      source = null;
      setLive("idle");
    }
  };
}

// ---------------------------------------------------------------------------------------------
// League reports

const leagueCache = new Map<string, { at: number; report: LeagueReport | null }>();

/** League report of a run (`null`: not a league), cached for 30 s unless `force`. */
export async function loadLeague(runId: string, force = false): Promise<LeagueReport | null> {
  const hit = leagueCache.get(runId);
  if (hit && !force && Date.now() - hit.at < LEAGUE_TTL_MS) return hit.report;
  const report = await getLeague(runId);
  leagueCache.set(runId, { at: Date.now(), report });
  return report;
}
