/**
 * Hash router. Every state that matters is in the URL:
 *
 *   #/runs?q=
 *   #/runs/{id}/curves?q=&x=step|time&smooth=&cmp={id2}&open={chartId}&at={step}
 *   #/runs/{id}/league
 *   #/runs/{id}/episodes?kind=&outcome=&door=1&z=&it=a-b
 *   #/runs/{id}/episodes/{replayId}?t={tick}
 *   #/replays?q=&outcome=          #/replays/{replayId}?t=
 *   #/live                         #/live/{matchId}
 *
 * `parseRoute` / `formatRoute` are pure; `router` owns `location.hash`.
 */

export type RunTab = "curves" | "league" | "episodes";
export type Query = Record<string, string>;

export type Route =
  | { name: "runs"; query: Query }
  | { name: "run"; runId: string; tab: RunTab; replayId: string | null; query: Query }
  | { name: "replays"; replayId: string | null; query: Query }
  | { name: "live"; matchId: string | null; query: Query };

export const DEFAULT_HASH = "#/runs";
const RUN_TABS: readonly string[] = ["curves", "league", "episodes"];

function decode(s: string): string {
  try {
    return decodeURIComponent(s);
  } catch {
    return s;
  }
}

/** Parses a location hash; anything unknown is the run index. */
export function parseRoute(hash: string): Route {
  const raw = hash.replace(/^#/, "");
  const cut = raw.indexOf("?");
  const path = cut < 0 ? raw : raw.slice(0, cut);
  const query: Query = {};
  if (cut >= 0) {
    for (const [k, v] of new URLSearchParams(raw.slice(cut + 1))) if (v !== "") query[k] = v;
  }
  const seg = path.split("/").filter((s) => s !== "").map(decode);
  switch (seg[0]) {
    case "runs": {
      if (seg.length === 1) return { name: "runs", query };
      const tab = (RUN_TABS.includes(seg[2] ?? "") ? seg[2] : "curves") as RunTab;
      const replayId = tab === "episodes" && seg[3] ? seg[3] : null;
      return { name: "run", runId: seg[1], tab, replayId, query };
    }
    case "replays":
      return { name: "replays", replayId: seg[1] ?? null, query };
    case "live":
      return { name: "live", matchId: seg[1] ?? null, query };
    default:
      return { name: "runs", query: {} };
  }
}

function queryString(query: Query): string {
  const p = new URLSearchParams();
  for (const [k, v] of Object.entries(query)) if (v !== "") p.set(k, v);
  const s = p.toString();
  return s ? `?${s}` : "";
}

/** The canonical hash of a route (`parseRoute(formatRoute(r))` equals `r`). */
export function formatRoute(route: Route): string {
  const enc = encodeURIComponent;
  let path: string;
  switch (route.name) {
    case "runs":
      path = "#/runs";
      break;
    case "run":
      path = `#/runs/${enc(route.runId)}/${route.tab}`;
      if (route.tab === "episodes" && route.replayId) path += `/${enc(route.replayId)}`;
      break;
    case "replays":
      path = route.replayId ? `#/replays/${enc(route.replayId)}` : "#/replays";
      break;
    case "live":
      path = route.matchId ? `#/live/${enc(route.matchId)}` : "#/live";
      break;
  }
  return path + queryString(route.query);
}

/** Shorthand for the hash of a run's tab (or one of its episodes). */
export function runHref(runId: string, tab: RunTab = "curves", replayId: string | null = null, query: Query = {}): string {
  return formatRoute({ name: "run", runId, tab, replayId, query });
}

type RouteListener = (route: Route) => void;

const LAST_ROUTE = "zai.lastRoute";

class Router {
  private listeners = new Set<RouteListener>();
  private route: Route = { name: "runs", query: {} };
  private started = false;

  /** The route of the current URL. */
  current(): Route {
    return this.route;
  }

  /** Reads the URL (restoring `zai.lastRoute` when there is no hash) and starts listening. */
  start(): void {
    if (this.started) return;
    this.started = true;
    if (location.hash.length <= 2) {
      const last = localStorage.getItem(LAST_ROUTE);
      history.replaceState(null, "", last && last.startsWith("#/") ? last : DEFAULT_HASH);
    }
    window.addEventListener("hashchange", () => this.apply());
    this.apply();
  }

  /** Calls `cb` on every route change (not immediately); returns the unsubscribe function. */
  subscribe(cb: RouteListener): () => void {
    this.listeners.add(cb);
    return () => this.listeners.delete(cb);
  }

  /** Goes to a route or hash: a history entry by default, `replace` for filters and redirects. */
  navigate(to: Route | string, opts: { replace?: boolean } = {}): void {
    const hash = typeof to === "string" ? to : formatRoute(to);
    if (hash === location.hash) return;
    if (opts.replace) {
      history.replaceState(null, "", hash);
      this.apply();
    } else {
      location.hash = hash; // fires hashchange
    }
  }

  /** Patches the current route's query (`null` / `""` removes a key); replaces by default. */
  setQuery(patch: Record<string, string | null | undefined>, opts: { replace?: boolean } = {}): void {
    const query: Query = { ...this.route.query };
    for (const [k, v] of Object.entries(patch)) {
      if (v === null || v === undefined || v === "") delete query[k];
      else query[k] = v;
    }
    this.navigate({ ...this.route, query }, { replace: opts.replace ?? true });
  }

  private apply(): void {
    this.route = parseRoute(location.hash);
    const canonical = formatRoute(this.route);
    if (canonical !== location.hash) history.replaceState(null, "", canonical);
    localStorage.setItem(LAST_ROUTE, canonical);
    for (const cb of [...this.listeners]) cb(this.route);
  }
}

export const router = new Router();
