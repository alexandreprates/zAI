// App shell: top navigation, hash routing to one screen module at a time, global keyboard
// shortcuts and the `?` help overlay.

import "uplot/dist/uPlot.min.css";
import "./styles/tokens.css";
import "./styles/components.css";
import "./styles/curves.css";
import "./styles/league.css";
import "./styles/player.css";

import { initKeys, listKeys, registerKeys } from "./keys";
import { DEFAULT_HASH, router, runHref, type Route, type RunTab } from "./router";
import * as curves from "./screens/curves";
import * as episodes from "./screens/episodes";
import * as league from "./screens/league";
import * as live from "./screens/live";
import * as replays from "./screens/replays";
import * as runs from "./screens/runs";
import type { Screen, ScreenModule } from "./screens/screen";
import { isReadOnly, liveState, loadServer, onLiveState } from "./store";
import { setReconnecting } from "./ui/conn";
import { badge, h } from "./ui/dom";

const RUN_TABS: Record<RunTab, ScreenModule> = { curves, league, episodes };

const host = document.getElementById("screen") as HTMLElement;
let current: { key: string; screen: Screen } | null = null;

/** Screens are kept while this key is unchanged (their `update` gets the new route). */
function screenOf(route: Route): { key: string; module: ScreenModule; title: string } {
  switch (route.name) {
    case "runs":
      return { key: "runs", module: runs, title: "Runs" };
    case "run":
      return { key: `run:${route.tab}:${route.runId}`, module: RUN_TABS[route.tab], title: `${route.runId} · ${route.tab}` };
    case "replays":
      return { key: "replays", module: replays, title: "Replays" };
    case "live":
      return { key: "live", module: live, title: "Live" };
  }
}

function show(route: Route): void {
  if (route.name === "live" && isReadOnly()) {
    router.navigate(DEFAULT_HASH, { replace: true });
    return;
  }
  const next = screenOf(route);
  if (current?.key === next.key) {
    current.screen.update?.(route);
  } else {
    current?.screen.unmount();
    host.replaceChildren();
    host.scrollTop = 0;
    current = { key: next.key, screen: next.module.mount(host, route) };
  }
  document.title = `${next.title} · zAI`;
  const section = route.name === "run" ? "runs" : route.name;
  for (const a of document.querySelectorAll<HTMLAnchorElement>(".topnav [data-nav]")) {
    if (a.dataset.nav === section) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  }
}

// --- help overlay ------------------------------------------------------------------------------
const help = document.getElementById("help") as HTMLDialogElement;

function showHelp(): void {
  if (help.open) {
    help.close();
    return;
  }
  // One row per action: bindings with the same label (J and N) share it.
  const groups = new Map<string, Map<string, string[]>>();
  for (const b of listKeys()) {
    const group = b.group ?? "General";
    const rows = groups.get(group) ?? new Map<string, string[]>();
    groups.set(group, rows);
    const keys = rows.get(b.label) ?? [];
    rows.set(b.label, keys);
    if (!keys.includes(b.keys)) keys.push(b.keys);
  }
  const KEY_NAMES: Record<string, string> = { ArrowLeft: "\u2190", ArrowRight: "\u2192", ArrowUp: "\u2191", ArrowDown: "\u2193", Escape: "Esc" };
  const keyCaps = (binding: string): HTMLElement[] =>
    binding.split(/[ +]/).map((k) => h("kbd", { text: KEY_NAMES[k] ?? (k.length === 1 ? k.toUpperCase() : k) }));
  const rowOf = (label: string, keys: string[]): HTMLElement =>
    h(
      "div",
      { class: "help-row" },
      h("span", { class: "help-keys" }, ...keys.flatMap((k, i) => [i > 0 ? h("span", { class: "muted", text: "or" }) : null, ...keyCaps(k)])),
      h("span", { text: label }),
    );
  const close = h("button", { class: "btn ghost", type: "button" }, "Close");
  close.addEventListener("click", () => help.close());
  help.replaceChildren(
    h("div", { class: "dialog-bar" }, h("h2", { class: "section-title", text: "Keyboard shortcuts" }), h("span", { class: "spacer" }), close),
    h("div", { class: "help-groups" }, ...[...groups].map(([name, rows]) => h("section", null, h("h3", { class: "help-group", text: name }), ...[...rows].map(([label, keys]) => rowOf(label, keys))))),
    h("p", { class: "muted", text: "Shortcuts are ignored while typing in a field. Esc closes dialogs." }),
  );
  help.showModal();
}

// --- boot --------------------------------------------------------------------------------------
function goRunTab(tab: RunTab): boolean {
  const route = router.current();
  if (route.name !== "run") return false;
  router.navigate(runHref(route.runId, tab));
  return true;
}

registerKeys([
  { keys: "?", label: "Show or hide this help", run: showHelp },
  { keys: "g r", label: "Go to Runs", run: () => router.navigate("#/runs") },
  { keys: "g p", label: "Go to Replays", run: () => router.navigate("#/replays") },
  { keys: "g l", label: "Go to Live", run: () => (isReadOnly() ? false : router.navigate("#/live")) },
  { keys: "1", label: "Curves of the run", group: "In a run", run: () => goRunTab("curves") },
  { keys: "2", label: "League of the run", group: "In a run", run: () => goRunTab("league") },
  { keys: "3", label: "Episodes of the run", group: "In a run", run: () => goRunTab("episodes") },
]);
initKeys();
document.getElementById("help-button")?.addEventListener("click", showHelp);

// Dropped live connections show as "Reconnecting" in the top navigation.
onLiveState(() => setReconnecting("live metrics", liveState() === "reconnecting"));

router.subscribe(show);
router.start();
show(router.current());

// A read-only server (public showcase) has no live matches: drop the tab and its routes.
void loadServer().then((server) => {
  const meta = document.getElementById("server-meta");
  if (!server || !meta) return;
  meta.replaceChildren(`server ${server.version}`);
  if (server.read_only) {
    meta.append(badge("neutral", "read-only", "This server only plays recorded data"));
    document.querySelector<HTMLElement>('.topnav [data-nav="live"]')?.remove();
    if (router.current().name === "live") router.navigate(DEFAULT_HASH, { replace: true });
  }
});
