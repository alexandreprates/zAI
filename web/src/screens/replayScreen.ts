// The browser + player screen shared by a run's episodes (`#/runs/{id}/episodes[/{replayId}]`)
// and the standalone replays (`#/replays[/{replayId}]`). Filters live in the query (`kind`,
// `outcome`, `door`, `z`, `it`, `q`, `sort`) and are remembered per run; `?t={tick}` opens the
// replay paused at a tick.

import { mountBrowser } from "../browser/browser";
import { FILTER_KEYS, filtersFromQuery, filtersToQuery, neighbour, type EpisodeFilters, type SortKey } from "../browser/filter";
import { episodeKind, episodeLabel, outcomeName } from "../episodes";
import { registerKeys } from "../keys";
import { stepAtTime } from "../metrics";
import { Player } from "../player/player";
import { fmtMmSs, parseTick } from "../player/timeline";
import { formatRoute, router, runHref, type Query, type Route } from "../router";
import { getLists, loadMetrics, refreshLists, replaySeed, runReplays, useLists } from "../store";
import type { ReplaySummary } from "../types";
import { badge, emptyState, h, loadPref, savePref } from "../ui/dom";
import { glyph } from "../ui/glyphs";
import { mountRunHeader, type RunHeader } from "../ui/runHeader";
import type { RunRoute, Screen } from "./screen";

type ReplayRoute = Extract<Route, { name: "replays" }>;
type ScreenRoute = RunRoute | ReplayRoute;

const DECISION_DT_FALLBACK = 0.5;

/** Copies text to the clipboard (falls back to a hidden field where the API is unavailable). */
async function copyText(text: string): Promise<boolean> {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    const field = h("textarea", { class: "offscreen", "aria-hidden": "true" });
    field.value = text;
    document.body.append(field);
    field.select();
    let ok = false;
    try {
      ok = document.execCommand("copy");
    } catch {
      ok = false;
    }
    field.remove();
    return ok;
  }
}

export function mountReplayScreen(el: HTMLElement, initial: Route): Screen {
  let route = initial as ScreenRoute;
  const runId = route.name === "run" ? route.runId : null;
  const what = runId !== null ? "episode" : "replay";
  let sortPref = loadPref<SortKey>("episodes.sort", "newest");

  const filtersOf = (r: ScreenRoute): EpisodeFilters => filtersFromQuery(r.query, sortPref);
  const filterQuery = (f: EpisodeFilters): Query => filtersToQuery(f, sortPref);
  let filters = filtersOf(route);

  const root = h("div", { class: "run-screen" });
  el.append(root);
  const header: RunHeader | null = route.name === "run" ? mountRunHeader(root, route) : null;
  const layout = h("div", { class: "player-layout" });
  root.append(layout);

  /** The route of a replay (or of the bare list), keeping the current filters. */
  function routeTo(replayId: string | null, query: Query = filterQuery(filters)): Route {
    return runId !== null
      ? { name: "run", runId, tab: "episodes", replayId, query }
      : { name: "replays", replayId, query };
  }

  // --- browser -----------------------------------------------------------------------------------
  const browser = mountBrowser(
    layout,
    {
      mode: runId !== null ? "run" : "standalone",
      hrefOf: (id) => formatRoute(routeTo(id)),
      onFilters(next) {
        if (next.sort !== filters.sort) {
          sortPref = next.sort;
          savePref("episodes.sort", sortPref);
        }
        filters = next;
        const query = filterQuery(filters);
        if (runId !== null) {
          const saved = loadPref<Record<string, Query>>("episodes.filters", {});
          if (Object.keys(query).length > 0) saved[runId] = query;
          else delete saved[runId];
          savePref("episodes.filters", saved);
        }
        router.navigate(routeTo(route.replayId, query), { replace: true });
        syncNeighbours();
      },
      onPick: () => setDrawer(false),
    },
    filters,
  );
  const scrim = h("div", { class: "drawer-scrim" });
  scrim.addEventListener("click", () => setDrawer(false));
  layout.append(scrim);

  // --- player ------------------------------------------------------------------------------------
  const go = (delta: 1 | -1): boolean => {
    const id = neighbour(browser.ids(), route.replayId, delta);
    if (id === null) return false;
    router.navigate(routeTo(id));
    return true;
  };
  const zombiesEl = h("span");
  let zombieCount = -1;
  const player = new Player({
    mode: "replay",
    onPrev: () => void go(-1),
    onNext: () => void go(1),
    onSnapshot(s) {
      if (s.zombies.length === zombieCount) return;
      zombieCount = s.zombies.length;
      zombiesEl.textContent = ` · ${zombieCount} ${zombieCount === 1 ? "zombie" : "zombies"}`;
    },
  });
  const drawerBtn = h("button", { class: "btn drawer-toggle", type: "button", title: `Show the ${what} list (B)`, "aria-expanded": "false" }, glyph("list"), runId !== null ? "Episodes" : "Replays");
  drawerBtn.addEventListener("click", () => setDrawer(!layout.classList.contains("drawer-open")));
  const identity = h("div", { class: "player-id" });
  const actions = h("div", { class: "player-actions" });
  const head = h("div", { class: "player-head" }, drawerBtn, identity, h("span", { class: "spacer" }), actions);
  const empty = h("div", { class: "player-empty" });
  const pane = h("section", { class: "player-pane", "aria-label": "Player" }, head, player.el, empty);
  layout.append(pane);

  function setDrawer(open: boolean): void {
    layout.classList.toggle("drawer-open", open);
    drawerBtn.setAttribute("aria-expanded", String(open));
  }

  const replays = (): ReplaySummary[] => (runId !== null ? runReplays(runId) : getLists().standalone);
  const find = (id: string): ReplaySummary | undefined =>
    replays().find((r) => r.id === id) ?? getLists().replays.find((r) => r.id === id);

  let opened: string | null = null;
  let headFor = "";
  let askedFor: string | null = null;
  let lastTick: number | null = null;

  function syncNeighbours(): void {
    const ids = browser.ids();
    player.setNeighbours(neighbour(ids, route.replayId, -1) !== null, neighbour(ids, route.replayId, 1) !== null);
  }

  function renderHead(id: string, r: ReplaySummary | undefined): void {
    const signature = JSON.stringify([id, r ?? null]);
    if (signature === headFor) return;
    headFor = signature;
    const copy = h("button", { class: "btn ghost", type: "button", title: "Copy a link to this moment of the replay" }, glyph("link"), "Copy link");
    copy.addEventListener("click", () => {
      const hash = formatRoute(routeTo(id, { t: String(player.currentTick()) }));
      const url = `${location.origin}${location.pathname}${location.search}${hash}`;
      void copyText(url).then((ok) => {
        copy.replaceChildren(glyph(ok ? "pass" : "fail"), ok ? "Copied" : "Copy failed");
        window.setTimeout(() => copy.replaceChildren(glyph("link"), "Copy link"), 1500);
      });
    });
    actions.replaceChildren();
    if (!r) {
      identity.replaceChildren(h("div", { class: "player-title" }, h("span", { class: "id", text: id })));
      actions.append(copy);
      return;
    }
    const outcome = outcomeName(r.outcome);
    const kind = episodeKind(r);
    const title = h("div", { class: "player-title" });
    if (outcome) title.append(badge(outcome, outcome));
    title.append(h("span", { class: "id name", text: runId !== null ? episodeLabel(r).replace(" #", " · #") : r.id }));
    if (kind === "door") title.append(badge("door", "door", "Arena episode in which a learned human closed a door"));
    if (kind === "flag") title.append(badge("flag", "flag", "Flagged by the trajectory analysis"));
    title.append(
      h("span", { class: "muted", text: `${fmtMmSs(r.length * DECISION_DT_FALLBACK)} · ${r.length} decisions` }),
      h("span", { class: "muted seed", title: "Episode seed" }, "seed ", h("span", { class: "id", text: replaySeed(r.id) ?? String(r.seed) })),
    );
    const sub = h(
      "div",
      { class: "player-sub muted" },
      h("span", { class: "side human", text: r.human_model ?? r.human }),
      " vs ",
      h("span", { class: "side zombie", text: r.zombie_model ?? r.zombies }),
      zombiesEl,
      r.door_closes > 0 ? ` · ${r.door_closes} door ${r.door_closes === 1 ? "close" : "closes"}` : "",
      runId === null ? ` · match ${r.match_id}, episode ${r.episode}` : "",
    );
    identity.replaceChildren(title, sub);
    if (runId !== null) {
      const label = kind === "train" ? `Curves at it ${r.episode}` : "Curves at this point";
      const curves = h("button", { class: "btn", type: "button", title: "Open the run's curves with the cursor locked where this episode was recorded" }, label);
      curves.addEventListener("click", () => {
        curves.disabled = true;
        curves.textContent = "Loading metrics";
        void loadMetrics(runId)
          .then((m) => stepAtTime(m.clock, r.created_at))
          .catch(() => null)
          .then((step) => router.navigate(runHref(runId, "curves", null, step !== null ? { at: String(step) } : {})));
      });
      actions.append(curves);
    }
    actions.append(copy);
  }

  function showEmpty(title: string, detail?: string, action?: HTMLElement): void {
    if (opened !== null) player.close();
    opened = null;
    headFor = "";
    layout.classList.add("none");
    head.hidden = true;
    player.el.hidden = true;
    empty.hidden = false;
    empty.replaceChildren(emptyState(title, detail, action));
  }

  /** Brings the player in line with the route and the lists. */
  function sync(): void {
    const lists = getLists();
    browser.setReplays(replays(), lists.loaded, lists.error, () => void refreshLists());
    browser.setSelected(route.replayId);
    syncNeighbours();
    const id = route.replayId;
    if (id === null) {
      const n = replays().length;
      showEmpty(
        `Pick ${what === "episode" ? "an episode" : "a replay"} to watch it`,
        lists.loaded ? `${n} ${n === 1 ? what : `${what}s`} on the left; J opens the next one, ? lists the shortcuts.` : undefined,
      );
      return;
    }
    const summary = find(id);
    if (!summary && lists.loaded) {
      if (askedFor !== id) {
        // It may have been written after the last poll: look once more before giving up.
        askedFor = id;
        void refreshLists().then(sync);
        return;
      }
      const back = h("a", { class: "btn", href: formatRoute(routeTo(null)) }, `All ${what}s`);
      showEmpty(`This ${what} is not on the server`, id, back);
      return;
    }
    layout.classList.remove("none");
    head.hidden = false;
    player.el.hidden = false;
    empty.hidden = true;
    const tick = parseTick(route.query.t);
    if (opened !== id) {
      opened = id;
      zombieCount = -1;
      zombiesEl.textContent = "";
      lastTick = tick;
      player.open(`/ws/replay/${encodeURIComponent(id)}`, { startTick: tick, outcome: summary ? outcomeName(summary.outcome) : null });
      syncNeighbours();
    } else if (tick !== null && tick !== lastTick) {
      player.seekTo(tick);
    }
    lastTick = tick;
    if (summary) player.setOutcome(outcomeName(summary.outcome));
    renderHead(id, summary);
  }

  const stopLists = useLists(sync);
  const stopKeys = registerKeys([
    { keys: "j", label: `Next ${what} in the list`, group: "Episodes", run: () => go(1) },
    { keys: "n", label: `Next ${what} in the list`, group: "Episodes", run: () => go(1) },
    { keys: "k", label: `Previous ${what} in the list`, group: "Episodes", run: () => go(-1) },
    { keys: "p", label: `Previous ${what} in the list`, group: "Episodes", run: () => go(-1) },
    { keys: "b", label: "Show or hide the list (narrow windows)", group: "Episodes", run: () => setDrawer(!layout.classList.contains("drawer-open")) },
    {
      keys: "/",
      label: "Focus the search",
      group: "Episodes",
      run: () => {
        setDrawer(true);
        browser.focusFilter();
      },
    },
    {
      keys: "Escape",
      label: "Close the list drawer",
      group: "Episodes",
      run: () => {
        if (!layout.classList.contains("drawer-open")) return false;
        setDrawer(false);
      },
    },
  ]);
  sync();

  // A bare link to a run's episodes restores the filters last used on that run.
  if (runId !== null && !FILTER_KEYS.some((k) => k in route.query)) {
    const saved = loadPref<Record<string, Query>>("episodes.filters", {})[runId];
    if (saved && Object.keys(saved).length > 0) {
      queueMicrotask(() => {
        const now = router.current();
        if (now.name === "run" && now.runId === runId && now.tab === "episodes" && !FILTER_KEYS.some((k) => k in now.query)) {
          router.setQuery(saved);
        }
      });
    }
  }

  return {
    update(next: Route): void {
      route = next as ScreenRoute;
      if (route.name === "run") header?.update(route);
      filters = filtersOf(route);
      browser.setFilters(filters);
      sync();
    },
    unmount(): void {
      stopLists();
      stopKeys();
      player.destroy();
      browser.unmount();
      header?.unmount();
    },
  };
}
