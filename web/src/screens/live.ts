// Live matches (`#/live[/{matchId}]`): the match list (polled every 3 s, on this screen only),
// the collapsible "New match" form and the player in live mode (no scrubber or stepping; pause
// and speed control the match itself). Not reachable on a read-only server: `main.ts` hides the
// tab and redirects `#/live*` to `#/runs`.

import { listMatches, listModels, stopMatch } from "../api";
import { outcomeName } from "../episodes";
import { registerKeys } from "../keys";
import { createNewMatchForm } from "../live/newMatch";
import { Player } from "../player/player";
import { router, type Route } from "../router";
import type { Agent, MatchInfo } from "../types";
import { badge, emptyState, errorPanel, h, skeletons, type BadgeKind } from "../ui/dom";
import { glyph } from "../ui/glyphs";
import type { Screen } from "./screen";

type LiveRoute = Extract<Route, { name: "live" }>;

const MATCH_POLL_MS = 3000;
const MODEL_POLL_MS = 30_000;
const STATUS_BADGES: Record<MatchInfo["status"], BadgeKind> = {
  waiting: "neutral",
  running: "pass",
  finished: "neutral",
  stopped: "neutral",
  failed: "fail",
};
const STATUS_TEXT: Record<"finished" | "stopped" | "failed", string> = {
  finished: "The match finished",
  stopped: "The match was stopped",
  failed: "The match failed",
};

const agentName = (a: Agent): string => (typeof a === "string" ? a : a.policy);
const sides = (m: MatchInfo): string => `${m.agent_names.human ?? agentName(m.human)} vs ${m.agent_names.zombies ?? agentName(m.zombies)}`;
const active = (m: MatchInfo): boolean => m.status === "running" || m.status === "waiting";
const hrefOf = (id: string | null): string => (id ? `#/live/${encodeURIComponent(id)}` : "#/live");

export function mount(el: HTMLElement, initial: Route): Screen {
  let route = initial as LiveRoute;
  let matches: MatchInfo[] = [];
  let loaded = false;
  let error: string | null = null;
  let listSignature = "";
  let opened: string | null = null;
  let headFor = "";
  let overlayFor = "";
  let unmounted = false;

  const root = h("div", { class: "run-screen" });
  const layout = h("div", { class: "player-layout live" });
  root.append(layout);
  el.append(root);

  // --- side column: matches and the form ---------------------------------------------------------
  const listEl = h("div", { class: "match-list", role: "list" });
  const form = createNewMatchForm((m) => {
    details.open = false;
    router.navigate(hrefOf(m.id));
    void poll();
  });
  const details = h("details", { class: "new-match-panel" }, h("summary", null, "New match"), form.el);
  const side = h(
    "aside",
    { class: "browser live-side", "aria-label": "Matches" },
    h("div", { class: "side-title" }, h("h1", { class: "section-title", text: "Matches" })),
    listEl,
    details,
  );
  const scrim = h("div", { class: "drawer-scrim" });
  scrim.addEventListener("click", () => setDrawer(false));
  layout.append(side, scrim);

  function openForm(): void {
    setDrawer(true);
    details.open = true;
    form.el.querySelector<HTMLElement>("select")?.focus();
  }

  // --- player ------------------------------------------------------------------------------------
  const player = new Player({
    mode: "live",
    // The socket closed: a match that is over (or gone) is not reconnected to.
    onStreamClosed: async () => {
      await poll();
      const m = matches.find((x) => x.id === route.matchId);
      return m !== undefined && active(m);
    },
  });
  const drawerBtn = h("button", { class: "btn drawer-toggle", type: "button", title: "Show the match list (B)", "aria-expanded": "false" }, glyph("list"), "Matches");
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

  function stop(m: MatchInfo): void {
    void stopMatch(m.id).then(poll, poll);
  }

  function renderList(): void {
    const signature = JSON.stringify([loaded, error, route.matchId, matches.map((m) => [m.id, m.status, m.episode, m.outcome, sides(m)])]);
    if (signature === listSignature) return;
    listSignature = signature;
    if (!loaded) {
      listEl.replaceChildren(...(error ? [errorPanel("The match list could not be loaded.", error, () => void poll())] : skeletons(3, "row")));
      return;
    }
    if (matches.length === 0) {
      listEl.replaceChildren(h("p", { class: "row-empty", text: "No match on the server. Start one below." }));
      return;
    }
    listEl.replaceChildren(
      ...matches.map((m) => {
        const row = h(
          "div",
          { class: "match-row", role: "listitem", "aria-current": m.id === route.matchId ? "true" : null },
          h(
            "a",
            { class: "match-link", href: hrefOf(m.id), title: `${m.id}: ${m.status}, episode ${m.episode}, ${m.outcome}` },
            h("span", { class: "match-top" }, h("span", { class: "id", text: m.id }), badge(STATUS_BADGES[m.status], m.status)),
            h("span", { class: "meta", text: `ep ${m.episode} · ${sides(m)}` }),
          ),
        );
        if (active(m)) {
          const b = h("button", { class: "btn", type: "button", title: `Stop match ${m.id}` }, "Stop");
          b.addEventListener("click", () => stop(m));
          row.append(b);
        }
        return row;
      }),
    );
  }

  function renderHead(m: MatchInfo): void {
    const signature = JSON.stringify([m.id, m.status, m.episode, sides(m), m.late_actions, m.remote]);
    if (signature === headFor) return;
    headFor = signature;
    const remote = (["human", "zombies"] as const)
      .filter((s) => m.remote[s] !== null)
      .map((s) => `${s} ${m.remote[s]}`)
      .join(", ");
    identity.replaceChildren(
      h(
        "div",
        { class: "player-title" },
        badge(STATUS_BADGES[m.status], m.status),
        h("span", { class: "id name", text: `Match ${m.id}` }),
        h("span", { class: "muted", text: `episode ${m.episode}` }),
      ),
      h(
        "div",
        { class: "player-sub muted" },
        h("span", { class: "side human", text: m.agent_names.human ?? agentName(m.human) }),
        " vs ",
        h("span", { class: "side zombie", text: m.agent_names.zombies ?? agentName(m.zombies) }),
        m.deterministic ? " · deterministic" : "",
        remote ? ` · remote: ${remote}` : "",
        m.realtime ? ` · ${m.late_actions} late actions` : "",
      ),
    );
    actions.replaceChildren();
    if (active(m)) {
      const b = h("button", { class: "btn", type: "button" }, "Stop match");
      b.addEventListener("click", () => stop(m));
      actions.append(b);
    }
  }

  function showEmpty(title: string, detail?: string, action?: HTMLElement): void {
    if (opened !== null) player.close();
    opened = null;
    headFor = overlayFor = "";
    layout.classList.add("none");
    head.hidden = true;
    player.el.hidden = true;
    empty.hidden = false;
    empty.replaceChildren(emptyState(title, detail, action));
  }

  function newMatchButton(): HTMLButtonElement {
    const b = h("button", { class: "btn primary", type: "button" }, "New match");
    b.addEventListener("click", openForm);
    return b;
  }

  function sync(): void {
    renderList();
    const id = route.matchId;
    if (id === null) {
      const running = matches.filter(active).length;
      if (!loaded) showEmpty(error ? "The match list could not be loaded" : "Loading the matches", error ?? undefined);
      else if (matches.length === 0) showEmpty("No match is running", "Start a match between bots or trained models.", newMatchButton());
      else showEmpty("Pick a match to watch it", `${running} of ${matches.length} matches are running.`, newMatchButton());
      return;
    }
    const m = matches.find((x) => x.id === id);
    if (!m) {
      if (loaded) showEmpty("This match is not on the server", `${id}: matches are forgotten when the server restarts.`, newMatchButton());
      else showEmpty(error ? "The match list could not be loaded" : "Loading the match", error ?? undefined);
      return;
    }
    layout.classList.remove("none");
    head.hidden = false;
    player.el.hidden = false;
    empty.hidden = true;
    if (opened !== id) {
      opened = id;
      overlayFor = "";
      player.open(`/ws/match/${encodeURIComponent(id)}`);
    }
    renderHead(m);
    // Finished, stopped or failed: the last frame stays behind an overlay.
    const done = m.status === "finished" || m.status === "stopped" || m.status === "failed" ? m.status : null;
    const key = done ? `${m.id}:${done}:${m.replays.length}` : "";
    if (key === overlayFor) return;
    overlayFor = key;
    if (!done) {
      player.hideOverlay();
      return;
    }
    const outcome = outcomeName(m.outcome);
    const replay = m.replays[m.replays.length - 1];
    player.showOverlay({
      title: STATUS_TEXT[done],
      detail: `Match ${m.id}, episode ${m.episode}.`,
      badge: done === "failed" ? { kind: "fail", text: "failed" } : outcome ? { kind: outcome, text: outcome } : undefined,
      actions: [
        ...(replay ? [{ label: "Watch replay", primary: true, run: () => router.navigate(`#/replays/${encodeURIComponent(replay)}`) }] : []),
        { label: "New match", primary: !replay, run: openForm },
      ],
    });
  }

  async function poll(): Promise<void> {
    try {
      const next = await listMatches();
      if (unmounted) return;
      matches = next;
      loaded = true;
      error = null;
    } catch (e) {
      if (unmounted) return;
      error = (e as Error).message;
    }
    sync();
  }

  async function pollModels(): Promise<void> {
    const models = await listModels().catch(() => null);
    if (models && !unmounted) form.setModels(models);
  }

  const matchTimer = window.setInterval(() => {
    if (!document.hidden) void poll();
  }, MATCH_POLL_MS);
  const modelTimer = window.setInterval(() => {
    if (!document.hidden && details.open) void pollModels();
  }, MODEL_POLL_MS);
  details.addEventListener("toggle", () => {
    if (details.open) void pollModels();
  });
  const stopKeys = registerKeys([
    { keys: "b", label: "Show or hide the match list (narrow windows)", group: "Live", run: () => setDrawer(!layout.classList.contains("drawer-open")) },
    {
      keys: "Escape",
      label: "Close the match list drawer",
      group: "Live",
      run: () => {
        if (!layout.classList.contains("drawer-open")) return false;
        setDrawer(false);
      },
    },
  ]);
  listEl.addEventListener("click", (ev) => {
    if ((ev.target as HTMLElement).closest("a")) setDrawer(false);
  });
  sync();
  void poll();
  void pollModels();

  return {
    update(next: Route): void {
      route = next as LiveRoute;
      sync();
    },
    unmount(): void {
      unmounted = true;
      window.clearInterval(matchTimer);
      window.clearInterval(modelTimer);
      stopKeys();
      player.destroy();
    },
  };
}
