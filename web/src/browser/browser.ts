// The episode / replay browser: filter chips with counts, sort, and a virtualized list (only
// the visible rows are in the DOM) with a sticky group header. Used for a run's episodes
// (`mode: "run"`) and for the standalone replays of live matches (`mode: "standalone"`).

import type { OutcomeName } from "../episodes";
import type { ReplaySummary } from "../types";
import { chip, emptyState, errorPanel, h, skeletons } from "../ui/dom";
import { glyph } from "../ui/glyphs";
import { fmtClock } from "../ui/format";
import {
  annotate,
  buildRows,
  facetCounts,
  groupingOf,
  hasFilters,
  iterationBounds,
  KINDS,
  OUTCOMES,
  rowIds,
  SORTS,
  type Entry,
  type EpisodeFilters,
  type KindFilter,
  type Row,
  type SortKey,
} from "./filter";
import { firstVisible, scrollToReveal, stickyHeader, windowRange } from "./virtual";

export const ROW_HEIGHT = 28;

export interface BrowserOptions {
  mode: "run" | "standalone";
  /** The link of a row. */
  hrefOf(id: string): string;
  /** The user changed a filter or the sort. */
  onFilters(filters: EpisodeFilters): void;
  /** A row was activated (the link navigates by itself). */
  onPick?(id: string): void;
}

export interface Browser {
  el: HTMLElement;
  setReplays(replays: readonly ReplaySummary[], loaded: boolean, error: string | null, retry: () => void): void;
  setFilters(filters: EpisodeFilters): void;
  setSelected(id: string | null): void;
  /** Ids of the listed items, in order. */
  ids(): string[];
  focusFilter(): void;
  unmount(): void;
}

const KIND_LABELS: Record<KindFilter, string> = { all: "All", train: "Train", door: "Door", flag: "Flag" };
const KIND_TITLES: Record<KindFilter, string> = {
  all: "Every recorded episode",
  train: "Episodes the trainer records periodically",
  door: "Arena episodes in which a learned human closed a door",
  flag: "Episodes flagged by the trajectory analysis",
};
const SORT_LABELS: Record<SortKey, string> = { newest: "Newest first", oldest: "Oldest first", longest: "Longest first", shortest: "Shortest first" };

export function mountBrowser(parent: HTMLElement, opts: BrowserOptions, initial: EpisodeFilters): Browser {
  const run = opts.mode === "run";
  let filters = initial;
  let entries: Entry[] = [];
  let rows: Row[] = [];
  let headers: number[] = [];
  let selected: string | null = null;
  let loaded = false;
  let error: string | null = null;
  let retry: () => void = () => undefined;
  let chipsSignature = "";
  let frame = 0;
  let searchTimer: number | undefined;

  // --- filter controls ---------------------------------------------------------------------------
  const search = h("input", {
    class: "input search",
    type: "search",
    placeholder: run ? "Filter by id or model" : "Search id or models",
    "aria-label": "Search replays",
  });
  const chips = h("div", { class: "browser-chips" });
  const itLo = h("input", { class: "range lo", type: "range", "aria-label": "First iteration" });
  const itHi = h("input", { class: "range hi", type: "range", "aria-label": "Last iteration" });
  const itOut = h("output", { class: "range-out" });
  const itRow = h("div", { class: "browser-row it", hidden: true }, h("span", { class: "field-label", text: "Iteration" }), h("div", { class: "range2" }, itLo, itHi), itOut);
  const sortSel = h("select", { class: "select", "aria-label": "Sort" }, ...SORTS.map((s) => new Option(SORT_LABELS[s], s)));
  const clearBtn = h("button", { class: "btn ghost", type: "button", hidden: true }, "Clear filters");
  const filtersEl = h(
    "div",
    { class: "browser-filters", role: "group", "aria-label": "Filters" },
    search,
    chips,
    itRow,
    h("div", { class: "browser-row" }, h("label", { class: "field" }, h("span", { class: "field-label", text: "Sort" }), sortSel), h("span", { class: "spacer" }), clearBtn),
  );

  // --- list --------------------------------------------------------------------------------------
  const sticky = h("div", { class: "group-head sticky", hidden: true });
  const space = h("div", { class: "vspace" });
  const state = h("div", { class: "browser-state", hidden: true });
  const list = h("div", { class: "browser-list", role: "listbox", tabindex: "-1", "aria-label": run ? "Episodes" : "Replays" }, sticky, space, state);
  const foot = h("div", { class: "browser-foot" });
  const el = h("aside", { class: "browser", "aria-label": run ? "Episode browser" : "Replay browser" }, filtersEl, list, foot);
  parent.append(el);

  function change(patch: Partial<EpisodeFilters>, notify = true): void {
    filters = { ...filters, ...patch };
    chipsSignature = ""; // a clicked chip flipped itself: rebuild from the state
    render();
    if (notify) opts.onFilters(filters);
  }

  search.addEventListener("input", () => {
    change({ q: search.value }, false);
    window.clearTimeout(searchTimer);
    searchTimer = window.setTimeout(() => opts.onFilters(filters), 300);
  });
  sortSel.addEventListener("change", () => change({ sort: sortSel.value as SortKey }));
  clearBtn.addEventListener("click", () => {
    search.value = "";
    change({ kind: "all", outcomes: [], door: false, zombies: [], itMin: null, itMax: null, q: "" });
  });

  /** Reads the two range thumbs (kept in order) into the iteration filter. */
  function readRange(moved: "lo" | "hi", commit: boolean): void {
    let lo = Number(itLo.value);
    let hi = Number(itHi.value);
    if (lo > hi) {
      if (moved === "lo") itLo.value = String((lo = hi));
      else itHi.value = String((hi = lo));
    }
    change({ itMin: lo <= Number(itLo.min) ? null : lo, itMax: hi >= Number(itHi.max) ? null : hi }, commit);
  }
  itLo.addEventListener("input", () => readRange("lo", false));
  itHi.addEventListener("input", () => readRange("hi", false));
  itLo.addEventListener("change", () => readRange("lo", true));
  itHi.addEventListener("change", () => readRange("hi", true));

  function toggle<T>(listOf: readonly T[], value: T, on: boolean): T[] {
    const rest = listOf.filter((v) => v !== value);
    return on ? [...rest, value] : rest;
  }

  function renderChips(): void {
    const counts = facetCounts(entries, filters);
    const bounds = run ? iterationBounds(entries) : null;
    const signature = JSON.stringify([filters, counts, bounds]);
    if (signature === chipsSignature) return;
    chipsSignature = signature;
    const groups: HTMLElement[] = [];
    if (run) {
      groups.push(
        h(
          "div",
          { class: "chip-group", role: "group", "aria-label": "Kind" },
          ...KINDS.map((k) =>
            chip(KIND_LABELS[k], { pressed: filters.kind === k, count: counts.kind[k], title: KIND_TITLES[k], onClick: () => change({ kind: k }) }),
          ),
        ),
      );
    }
    groups.push(
      h(
        "div",
        { class: "chip-group", role: "group", "aria-label": "Outcome" },
        ...OUTCOMES.map((o: OutcomeName) => {
          const c = chip(o, {
            pressed: filters.outcomes.includes(o),
            count: counts.outcome[o],
            onClick: (on) => change({ outcomes: OUTCOMES.filter((x) => toggle(filters.outcomes, o, on).includes(x)) }),
          });
          c.prepend(h("span", { class: `oc ${o}` }, glyph(o)));
          return c;
        }),
      ),
    );
    const doorChip = chip("door closed", { pressed: filters.door, count: counts.door, title: "Episodes in which the human closed a door", onClick: (on) => change({ door: on }) });
    doorChip.prepend(h("span", { class: "oc door" }, glyph("door")));
    const extra = h("div", { class: "chip-group", role: "group", "aria-label": "Door and zombie count" }, doorChip);
    for (const [n, count] of counts.zombies) {
      extra.append(
        chip(`${n} z`, {
          pressed: filters.zombies.includes(n),
          count,
          title: `Episodes with ${n} zombies (known for door and flag episodes only)`,
          onClick: (on) => change({ zombies: toggle(filters.zombies, n, on).sort((a, b) => a - b) }),
        }),
      );
    }
    groups.push(extra);
    // Keep the keyboard focus on the chip that was just toggled.
    const buttons = (): HTMLButtonElement[] => [...chips.querySelectorAll("button")];
    const focused = buttons().indexOf(document.activeElement as HTMLButtonElement);
    chips.replaceChildren(...groups);
    if (focused >= 0) buttons()[focused]?.focus();

    itRow.hidden = bounds === null || bounds[0] === bounds[1];
    if (bounds) {
      for (const input of [itLo, itHi]) {
        input.min = String(bounds[0]);
        input.max = String(bounds[1]);
      }
      const lo = Math.max(bounds[0], Math.min(bounds[1], filters.itMin ?? bounds[0]));
      const hi = Math.max(lo, Math.min(bounds[1], filters.itMax ?? bounds[1]));
      if (document.activeElement !== itLo) itLo.value = String(lo);
      if (document.activeElement !== itHi) itHi.value = String(hi);
      itOut.textContent = `${lo} – ${hi}`;
    }
  }

  function rowEl(row: Row, index: number): HTMLElement {
    if (row.type === "group") {
      const g = h("div", { class: "group-head", role: "presentation" }, h("span", { text: row.label }), h("span", { class: "n", text: row.count }));
      g.style.top = `${index * ROW_HEIGHT}px`;
      return g;
    }
    const e = row.entry;
    const r = e.r;
    const outcome = e.outcome;
    const vs = `${r.human_model ?? r.human} vs ${r.zombie_model ?? r.zombies}`;
    const a = h(
      "a",
      {
        class: "row ep",
        role: "option",
        href: opts.hrefOf(r.id),
        "aria-selected": String(r.id === selected),
        title: `${r.id}\n${outcome ?? r.outcome} after ${fmtClock(e.duration)} · ${vs}${r.door_closes > 0 ? ` · ${r.door_closes} door closes` : ""}`,
        dataset: { id: r.id },
      },
      h("span", { class: `lead oc ${outcome ?? ""}` }, outcome ? glyph(outcome, outcome) : null),
      h("span", { class: "ep-name" }, h("span", { class: "id", text: e.label }), h("span", { class: "meta", text: outcome ?? r.outcome })),
      h(
        "span",
        { class: "ep-tail" },
        r.door_closes > 0 ? h("span", { class: "oc door" }, glyph("door", `${r.door_closes} door closes`)) : null,
        e.kind === "flag" ? h("span", { class: "oc flag" }, glyph("flag", "flagged by the trajectory analysis")) : null,
        e.zombies !== null ? h("span", { class: "meta", text: `z${e.zombies}`, title: `${e.zombies} zombies` }) : null,
        h("span", { class: "meta dur", text: fmtClock(e.duration) }),
      ),
    );
    a.style.top = `${index * ROW_HEIGHT}px`;
    return a;
  }

  /** Renders the rows in view (called on scroll and resize too). */
  function renderWindow(): void {
    frame = 0;
    const { start, end } = windowRange(list.scrollTop, list.clientHeight, ROW_HEIGHT, rows.length);
    const focused = document.activeElement instanceof HTMLElement && space.contains(document.activeElement) ? document.activeElement.dataset.id : undefined;
    const nodes: HTMLElement[] = [];
    for (let i = start; i < end; i++) nodes.push(rowEl(rows[i], i));
    space.replaceChildren(...nodes);
    if (focused) space.querySelector<HTMLElement>(`[data-id="${CSS.escape(focused)}"]`)?.focus({ preventScroll: true });
    const head = headers.length > 0 ? stickyHeader(headers, firstVisible(list.scrollTop, ROW_HEIGHT, rows.length)) : -1;
    const group = head >= 0 ? rows[head] : null;
    sticky.hidden = !group || group.type !== "group";
    if (group && group.type === "group") {
      sticky.replaceChildren(h("span", { text: group.label }), h("span", { class: "n", text: group.count }));
    }
  }

  function scheduleWindow(): void {
    if (frame === 0) frame = requestAnimationFrame(renderWindow);
  }

  function reveal(): void {
    if (selected === null) return;
    const index = rows.findIndex((row) => row.type === "item" && row.entry.r.id === selected);
    if (index < 0) return;
    list.scrollTop = scrollToReveal(index, list.scrollTop, list.clientHeight, ROW_HEIGHT, headers.length > 0 ? ROW_HEIGHT : 0);
  }

  function render(): void {
    if (document.activeElement !== search) search.value = filters.q;
    sortSel.value = filters.sort;
    clearBtn.hidden = !hasFilters(filters);
    renderChips();
    rows = buildRows(entries, filters, groupingOf(opts.mode, filters));
    headers = [];
    rows.forEach((row, i) => {
      if (row.type === "group") headers.push(i);
    });
    space.style.height = `${rows.length * ROW_HEIGHT}px`;
    const shown = rows.length - headers.length;
    const what = run ? "episodes" : "replays";
    state.hidden = true;
    if (!loaded) {
      state.hidden = false;
      state.replaceChildren(
        ...(error ? [errorPanel(`The ${what} could not be loaded.`, error, retry)] : skeletons(10, "row")),
      );
    } else if (entries.length === 0) {
      state.hidden = false;
      state.replaceChildren(
        emptyState(
          run ? "No episode was recorded for this run" : "No replay yet",
          run ? "Trainers record episodes when replay_every is set; the arena adds door and flag episodes." : "Finished live matches are kept here as replays.",
        ),
      );
    } else if (shown === 0) {
      state.hidden = false;
      const clear = h("button", { class: "btn", type: "button" }, "Clear filters");
      clear.addEventListener("click", () => clearBtn.click());
      state.replaceChildren(emptyState(`No ${what.slice(0, -1)} matches these filters`, `${entries.length} ${what} are hidden.`, clear));
    }
    foot.textContent = loaded ? `${shown} of ${entries.length}` : "";
    renderWindow();
  }

  list.addEventListener("scroll", scheduleWindow, { passive: true });
  list.addEventListener("click", (ev) => {
    const row = (ev.target as HTMLElement).closest<HTMLElement>("a.row");
    if (row?.dataset.id) opts.onPick?.(row.dataset.id);
  });
  const observer = new ResizeObserver(scheduleWindow);
  observer.observe(list);
  render();

  return {
    el,
    setReplays(replays, isLoaded, err, onRetry): void {
      entries = annotate(replays);
      const first = !loaded && isLoaded;
      loaded = isLoaded;
      error = err;
      retry = onRetry;
      render();
      // Only once: a list refresh must not pull the scroll position back.
      if (first) reveal();
    },
    setFilters(next: EpisodeFilters): void {
      if (JSON.stringify(next) === JSON.stringify(filters)) return;
      filters = next;
      render();
      reveal();
    },
    setSelected(id: string | null): void {
      if (id === selected) return;
      selected = id;
      renderWindow();
      reveal();
    },
    ids: () => rowIds(rows),
    focusFilter(): void {
      search.focus();
      search.select();
    },
    unmount(): void {
      observer.disconnect();
      cancelAnimationFrame(frame);
      window.clearTimeout(searchTimer);
      el.remove();
    },
  };
}
