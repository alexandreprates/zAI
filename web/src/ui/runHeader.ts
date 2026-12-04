// Header shared by the tabs of a run (Curves, League, Episodes): back link, run id with a
// searchable switcher, step / recency, sub-tabs with episode counts.

import { countEpisodes } from "../episodes";
import { formatRoute, router, runHref, type RunTab } from "../router";
import type { RunRoute } from "../screens/screen";
import { getLists, runReplays, useLists } from "../store";
import { badge, h, liveDot } from "./dom";
import { fmtSteps, isLive, relTime } from "./format";
import { glyph } from "./glyphs";

export interface RunHeader {
  el: HTMLElement;
  update(route: RunRoute): void;
  unmount(): void;
}

const TABS: { tab: RunTab; label: string }[] = [
  { tab: "curves", label: "Curves" },
  { tab: "league", label: "League" },
  { tab: "episodes", label: "Episodes" },
];

export function mountRunHeader(parent: HTMLElement, initial: RunRoute): RunHeader {
  let route = initial;
  const idEl = h("span", { class: "id" });
  const switchBtn = h(
    "button",
    { class: "run-switch", type: "button", "aria-haspopup": "listbox", "aria-expanded": "false", title: "Switch run" },
    idEl,
    glyph("chevron"),
  );
  const meta = h("span", { class: "run-meta" });
  const tabs = h("nav", { class: "subtabs", "aria-label": "Run sections" });
  const switcher = h("div", { class: "run-switcher" }, switchBtn);
  const el = h(
    "header",
    { class: "run-head" },
    h(
      "div",
      { class: "run-head-row" },
      h("a", { class: "btn ghost back", href: "#/runs" }, glyph("back"), "Runs"),
      switcher,
      meta,
    ),
    tabs,
  );
  parent.append(el);

  // --- run switcher (combobox) ---------------------------------------------------------------
  let popover: HTMLElement | null = null;
  let active = 0;

  function targetHref(runId: string): string {
    // Keep the sub-tab, except a League tab the other run does not have.
    const tab = route.tab === "league" && !getLists().leagues.has(runId) ? "curves" : route.tab;
    return runHref(runId, tab);
  }

  function closeSwitcher(focus = false): void {
    if (!popover) return;
    popover.remove();
    popover = null;
    switchBtn.setAttribute("aria-expanded", "false");
    document.removeEventListener("pointerdown", onOutside, true);
    if (focus) switchBtn.focus();
  }

  function onOutside(ev: PointerEvent): void {
    if (!switcher.contains(ev.target as Node)) closeSwitcher();
  }

  function openSwitcher(): void {
    if (popover) return;
    const input = h("input", {
      class: "input search",
      type: "search",
      placeholder: "Find a run",
      role: "combobox",
      "aria-label": "Find a run",
      "aria-controls": "run-switch-list",
      "aria-expanded": "true",
      autocomplete: "off",
    });
    const list = h("ul", { class: "listbox", role: "listbox", id: "run-switch-list" });
    popover = h("div", { class: "popover" }, input, list);
    let shown: string[] = [];

    const render = (): void => {
      const q = input.value.trim().toLowerCase();
      const runs = getLists().runs.filter((r) => r.run_id.toLowerCase().includes(q));
      shown = runs.map((r) => r.run_id);
      active = Math.min(active, Math.max(0, shown.length - 1));
      list.replaceChildren(
        ...runs.map((r, i) => {
          const li = h(
            "li",
            {
              class: "row",
              role: "option",
              "aria-selected": String(i === active),
              "aria-current": r.run_id === route.runId ? "true" : null,
            },
            h("span", { class: "lead" }, isLive(r.updated) ? liveDot() : null),
            h("span", { class: "id", text: r.run_id }),
            h("span", { class: "meta", text: `${fmtSteps(r.last_step)} · ${relTime(r.updated)}` }),
          );
          li.addEventListener("click", () => choose(r.run_id));
          return li;
        }),
      );
      if (runs.length === 0) list.append(h("li", { class: "row-empty", text: "No run matches" }));
      list.querySelector('[aria-selected="true"]')?.scrollIntoView({ block: "nearest" });
    };
    const choose = (runId: string): void => {
      closeSwitcher();
      router.navigate(targetHref(runId));
    };
    input.addEventListener("input", () => {
      active = 0;
      render();
    });
    input.addEventListener("keydown", (ev) => {
      if (ev.key === "ArrowDown" || ev.key === "ArrowUp") {
        ev.preventDefault();
        active = Math.min(shown.length - 1, Math.max(0, active + (ev.key === "ArrowDown" ? 1 : -1)));
        render();
      } else if (ev.key === "Enter") {
        ev.preventDefault();
        if (shown[active]) choose(shown[active]);
      } else if (ev.key === "Escape") {
        ev.preventDefault();
        ev.stopPropagation();
        closeSwitcher(true);
      }
    });
    active = Math.max(0, getLists().runs.findIndex((r) => r.run_id === route.runId));
    switcher.append(popover);
    switchBtn.setAttribute("aria-expanded", "true");
    document.addEventListener("pointerdown", onOutside, true);
    render();
    input.focus();
  }

  switchBtn.addEventListener("click", () => (popover ? closeSwitcher() : openSwitcher()));

  // --- content ---------------------------------------------------------------------------------
  function render(): void {
    const lists = getLists();
    const run = lists.runs.find((r) => r.run_id === route.runId);
    idEl.textContent = route.runId;
    meta.replaceChildren();
    if (run) {
      meta.append(`${fmtSteps(run.last_step)} steps · updated ${relTime(run.updated)}`);
      if (isLive(run.updated)) meta.append(liveDot());
    } else if (lists.loaded) {
      meta.append("not in the server's run list");
    }
    const counts = countEpisodes(runReplays(route.runId));
    const league = lists.leagues.has(route.runId) || route.tab === "league";
    tabs.replaceChildren(
      ...TABS.filter((t) => t.tab !== "league" || league).map((t) => {
        const a = h(
          "a",
          {
            class: "tab",
            href: formatRoute({ name: "run", runId: route.runId, tab: t.tab, replayId: null, query: {} }),
            "aria-current": route.tab === t.tab ? "page" : null,
          },
          t.label,
        );
        if (t.tab === "episodes" && counts.total > 0) {
          a.append(h("span", { class: "n", text: counts.total }));
          if (counts.door > 0) a.append(badge("door", counts.door, `${counts.door} episodes in which the human closed a door (arena)`));
          if (counts.flag > 0) a.append(badge("flag", counts.flag, `${counts.flag} episodes flagged by the trajectory analysis`));
        }
        return a;
      }),
    );
  }

  const stop = useLists(render);
  render();

  return {
    el,
    update(next: RunRoute): void {
      route = next;
      render();
    },
    unmount(): void {
      closeSwitcher();
      stop();
      el.remove();
    },
  };
}
