// League tab (`#/runs/{id}/league`): gate checklist, Elo ladders, cross-play heatmap, tactics
// table and, when the trainer wrote one, the pool tables.

import { gateSummary } from "../curves/gates";
import { pairEpisodes } from "../episodes";
import { orderIds, scoreColor, shortId, tacticRows } from "../league_util";
import { runHref, type Route } from "../router";
import { getLists, loadLeague, loadMetrics, runReplays, subscribeMetrics, useLists } from "../store";
import type { ArenaEntry, ArenaReport, CrossplayRow, LeagueReport, PoolEntry } from "../types";
import { badge, emptyState, errorPanel, h, skeletons } from "../ui/dom";
import { fmtSigned, fmtSteps, fmtValue, relTime } from "../ui/format";
import { gateChips, gateStatus } from "../ui/gate";
import { mountRunHeader } from "../ui/runHeader";
import type { RunRoute, Screen } from "./screen";

const REFRESH_MS = 30_000;
const pct = (x: number): string => `${Math.round(100 * x)}%`;

function section(title: string, note: string | null, ...content: (Node | null)[]): HTMLElement {
  return h(
    "section",
    { class: "league-section" },
    h("h2", { class: "section-title" }, title, note ? h("span", { class: "muted", text: note }) : null),
    ...content,
  );
}

function eloLadder(side: "human" | "zombie", arena: ArenaReport): HTMLElement {
  const entries = arena.entries.filter((e) => e.side === side).sort((a, b) => b.elo - a.elo);
  const lo = Math.min(...arena.entries.map((e) => e.elo_lo));
  const hi = Math.max(...arena.entries.map((e) => e.elo_hi));
  const pos = (v: number): number => (hi > lo ? (100 * (v - lo)) / (hi - lo) : 50);
  const rows = entries.map((e, i) => {
    const range = h("i", { class: "range" });
    range.style.left = `${pos(e.elo_lo)}%`;
    range.style.width = `${Math.max(0.5, pos(e.elo_hi) - pos(e.elo_lo))}%`;
    const dot = h("i", { class: "dot" });
    dot.style.left = `${pos(e.elo)}%`;
    return h(
      "tr",
      { class: e.id === arena.latest[side] ? "latest" : null },
      h("td", { class: "num muted", text: i + 1 }),
      h("td", null, h("span", { class: "id", text: e.id }), e.id === arena.anchor ? h("span", { class: "badge neutral", title: "Elo pinned at 1000", text: "anchor" }) : null),
      h("td", { class: "muted", text: e.source }),
      h("td", { class: "num", text: e.steps > 0 ? fmtSteps(e.steps) : "–" }),
      h("td", { class: "bar-cell" }, h("div", { class: `elo-bar ${side}`, title: `${e.elo_lo.toFixed(0)} to ${e.elo_hi.toFixed(0)}` }, range, dot)),
      h("td", { class: "num" }, e.elo.toFixed(0), h("span", { class: "pm", text: ` ±${((e.elo_hi - e.elo_lo) / 2).toFixed(0)}` })),
    );
  });
  return h(
    "div",
    { class: "panel table-wrap" },
    h(
      "table",
      { class: "tbl elo-table" },
      h("caption", { text: side === "human" ? "Human" : "Zombies" }),
      h(
        "thead",
        null,
        h("tr", null, h("th", { class: "num", text: "#" }), h("th", { text: "Entry" }), h("th", { text: "Source" }), h("th", { class: "num", text: "Steps" }), h("th", { text: "95% interval" }), h("th", { class: "num", text: "Elo" })),
      ),
      h("tbody", null, ...rows),
    ),
  );
}

function poolTable(side: "human" | "zombie", entries: PoolEntry[], elo: Map<string, ArenaEntry>, latest: string | null): HTMLElement {
  const sorted = [...entries].sort((a, b) => b.steps - a.steps || a.id.localeCompare(b.id));
  const rows = sorted.map((e) => {
    const rating = elo.get(e.id);
    return h(
      "tr",
      { class: e.id === latest ? "latest" : null },
      h("td", null, h("span", { class: "id", text: e.id }), e.protected ? h("span", { class: "badge neutral", text: "protected" }) : null),
      h("td", { class: "muted", text: e.source }),
      h("td", { class: "num", text: fmtSteps(e.steps) }),
      h("td", { class: "num" }, rating ? rating.elo.toFixed(0) : "–", rating ? h("span", { class: "pm", text: ` ±${((rating.elo_hi - rating.elo_lo) / 2).toFixed(0)}` }) : null),
      h("td", { class: "num", text: e.path ? e.weight.toFixed(3) : "pinned" }),
      h("td", { class: "num", text: Number.isFinite(e.p_learner) ? e.p_learner.toFixed(2) : "–" }),
      h("td", { class: "num", text: e.games }),
    );
  });
  return h(
    "div",
    { class: "panel table-wrap" },
    h(
      "table",
      { class: "tbl" },
      h("caption", { text: side === "human" ? "Human pool" : "Zombie pool" }),
      h("thead", null, h("tr", null, ...["Entry", "Source", "Steps", "Elo", "PFSP weight", "Learner score", "Games"].map((t, i) => h("th", { class: i >= 2 ? "num" : null, text: t })))),
      h("tbody", null, ...rows),
    ),
  );
}

export function mount(el: HTMLElement, initial: Route): Screen {
  let route = initial as RunRoute;
  const runId = route.runId;
  let alive = true;
  let report: LeagueReport | null = null;
  let renderedAt = -1;
  /** Selected cross-play cell, `human|zombie`. */
  let selected: string | null = null;

  const root = h("div", { class: "run-screen" });
  el.append(root);
  const header = mountRunHeader(root, route);
  const body = h("div", { class: "league-body" });
  const gateEl = h("div", { class: "gate-list" });
  const detail = h("div", { class: "cell-detail" });
  root.append(body);
  body.append(...skeletons(3, "block"));

  function renderGate(): void {
    void loadMetrics(runId).then(
      (m) => {
        if (!alive) return;
        const gate = gateSummary(m);
        gateEl.replaceChildren(
          ...(gate
            ? [gateStatus(gate), h("div", { class: "chips" }, ...gateChips(gate, true))]
            : [h("span", { class: "muted", text: "This run logged no gate metrics (it is not a curriculum run)." })]),
        );
      },
      (e: Error) => {
        if (alive) gateEl.replaceChildren(errorPanel("The gate metrics could not be loaded.", e.message, renderGate));
      },
    );
  }

  function renderDetail(arena: ArenaReport): void {
    const row = arena.crossplay.find((r) => `${r.human}|${r.zombie}` === selected);
    if (!row) {
      detail.replaceChildren(h("span", { class: "muted", text: "Select a cell for its outcome split and door episodes." }));
      return;
    }
    const doors = pairEpisodes(runReplays(runId), row.human, row.zombie);
    detail.replaceChildren(
      h("span", { class: "id", text: `${row.human} vs ${row.zombie}` }),
      h("span", null, `score ${row.score.toFixed(3)}`),
      badge("survived", `survived ${pct(row.survived)}`),
      badge("caught", `caught ${pct(row.caught)}`),
      badge("starved", `starved ${pct(row.starved)}`),
      h("span", { class: "muted", text: `${row.episodes} episodes` }),
      ...(doors.length > 0
        ? [h("span", { class: "muted", text: "Door episodes:" }), ...doors.slice(0, 8).map((r, i) => h("a", { class: "badge door", href: runHref(runId, "episodes", r.id), title: r.id }, `#${i + 1} ${r.outcome === "truncated" ? "survived" : r.outcome}`))]
        : [h("span", { class: "muted", text: "No door episode recorded for this pair." })]),
    );
  }

  function heatmap(arena: ArenaReport, elo: Map<string, ArenaEntry>): HTMLElement {
    const rows: CrossplayRow[] = arena.crossplay;
    const humans = orderIds(rows.map((r) => r.human), elo);
    const zombies = orderIds(rows.map((r) => r.zombie), elo);
    const cells = new Map(rows.map((r) => [`${r.human}|${r.zombie}`, r]));
    const table = h(
      "table",
      { class: "heatmap" },
      h(
        "thead",
        null,
        h("tr", null, h("th", { class: "corner", text: "human \\ zombies" }), ...zombies.map((z) => h("th", { scope: "col", title: z, class: z === arena.latest.zombie ? "latest" : null, text: shortId(z) }))),
      ),
      h(
        "tbody",
        null,
        ...humans.map((hm) =>
          h(
            "tr",
            null,
            h("th", { scope: "row", title: hm, class: hm === arena.latest.human ? "latest" : null, text: shortId(hm) }),
            ...zombies.map((z) => {
              const r = cells.get(`${hm}|${z}`);
              if (!r) return h("td", { class: "none" });
              const key = `${hm}|${z}`;
              const b = h(
                "button",
                {
                  type: "button",
                  "aria-pressed": String(key === selected),
                  dataset: { pair: key },
                  title: `${hm} vs ${z}: score ${r.score.toFixed(2)}, survived ${pct(r.survived)}, caught ${pct(r.caught)}, starved ${pct(r.starved)} (${r.episodes} episodes)`,
                },
                r.score.toFixed(2),
              );
              b.style.background = scoreColor(r.score);
              return h("td", null, b);
            }),
          ),
        ),
      ),
    );
    table.addEventListener("click", (ev) => {
      const b = (ev.target as HTMLElement).closest<HTMLButtonElement>("button[data-pair]");
      if (!b) return;
      selected = selected === b.dataset.pair ? null : (b.dataset.pair ?? null);
      for (const o of table.querySelectorAll("button[data-pair]")) o.setAttribute("aria-pressed", String((o as HTMLElement).dataset.pair === selected));
      renderDetail(arena);
    });
    const legend = h(
      "div",
      { class: "heat-legend" },
      h("span", { text: "zombies win 0" }),
      h("i", { class: "heat-scale" }),
      h("span", { text: "1 human wins" }),
      h("span", { class: "muted", text: "Human score: survived 1, starved 0.5, caught 0." }),
    );
    return h("div", null, legend, h("div", { class: "heat-wrap panel" }, table), detail);
  }

  function tactics(arena: ArenaReport): HTMLElement | null {
    if (!arena.tactics) return null;
    const rows = tacticRows(arena.tactics);
    if (rows.length === 0) return null;
    const hasRef = rows.some((r) => r.reference !== null);
    return h(
      "div",
      { class: "panel table-wrap" },
      h(
        "table",
        { class: "tbl" },
        h(
          "thead",
          null,
          h("tr", null, h("th", { text: "Side" }), h("th", { text: "Metric" }), h("th", { class: "num", text: "Learned" }), h("th", { class: "num", text: "Scripted baseline" }), h("th", { class: "num", text: "Delta" }), hasRef ? h("th", { class: "num", text: "Stage starter" }) : null),
        ),
        h(
          "tbody",
          null,
          ...rows.map((r) =>
            h(
              "tr",
              null,
              h("td", null, h("span", { class: `side ${r.side}`, text: r.side })),
              h("td", { text: r.name }),
              h("td", { class: "num", text: fmtValue(r.learned) }),
              h("td", { class: "num muted", text: fmtValue(r.baseline) }),
              h("td", { class: `num${r.delta ? "" : " muted"}`, text: r.delta === null ? "–" : fmtSigned(r.delta) }),
              hasRef ? h("td", { class: "num muted", text: fmtValue(r.reference) }) : null,
            ),
          ),
        ),
      ),
    );
  }

  function render(): void {
    if (!report) {
      body.replaceChildren(emptyState("This run has no league report", "Only league runs (trained with the league trainer and its arena) have one."));
      return;
    }
    const { arena, pool } = report;
    const updated = arena?.updated ?? pool?.updated;
    const elo = new Map<string, ArenaEntry>((arena?.entries ?? []).map((e) => [e.id, e]));
    const parts: (HTMLElement | null)[] = [
      h(
        "p",
        { class: "league-meta muted" },
        [arena?.stage ? `Stage ${arena.stage}` : null, updated ? `updated ${relTime(updated)}` : null, arena ? `${arena.entries.length} entries, ${arena.crossplay.length} pairs` : "no arena results yet"]
          .filter(Boolean)
          .join(" · "),
      ),
      section("Gate checklist", "margin of each condition at the latest evaluation; a condition holds at 0 or above", gateEl),
    ];
    if (arena && arena.entries.length > 0) {
      parts.push(section("Elo ladder", arena.anchor ? `${arena.anchor} anchored at 1000` : null, h("div", { class: "two-col" }, eloLadder("human", arena), eloLadder("zombie", arena))));
    }
    if (arena && arena.crossplay.length > 0) {
      parts.push(section("Cross-play", "rows are humans, columns zombie teams, oldest first", heatmap(arena, elo)));
      renderDetail(arena);
    }
    const tacticTable = arena ? tactics(arena) : null;
    if (tacticTable) parts.push(section("Tactics", "latest learned pair against the scripted pair", tacticTable));
    if (pool) {
      parts.push(
        section(
          "Opponent pool",
          `PFSP ${pool.pfsp}`,
          h("div", { class: "two-col" }, poolTable("human", pool.sides.human, elo, arena?.latest.human ?? null), poolTable("zombie", pool.sides.zombie, elo, arena?.latest.zombie ?? null)),
        ),
      );
    }
    body.replaceChildren(...parts.filter((p): p is HTMLElement => p !== null));
  }

  function load(force: boolean): void {
    loadLeague(runId, force).then(
      (r) => {
        if (!alive) return;
        const at = r ? (r.arena?.updated ?? r.pool?.updated ?? 0) : 0;
        if (renderedAt === at && report !== null) return;
        report = r;
        renderedAt = at;
        render();
        if (r) renderGate();
      },
      (e: Error) => {
        if (!alive || report) return; // keep showing the last good report
        body.replaceChildren(errorPanel("The league report could not be loaded.", e.message, () => load(true)));
      },
    );
  }

  // Known not to be a league (the lists are loaded and do not have it): no request, no 404.
  if (getLists().loaded && !getLists().leagues.has(runId)) render();
  else load(false);
  const timer = window.setInterval(() => {
    if (!document.hidden && (report || getLists().leagues.has(runId))) load(true);
  }, REFRESH_MS);
  const stopLists = useLists(() => {
    if (report?.arena) renderDetail(report.arena);
  });
  const stopMetrics = subscribeMetrics((id, changed) => {
    if (id === runId && report && changed.some((c) => c.includes(":gate/"))) renderGate();
  });

  return {
    update(next: Route): void {
      route = next as RunRoute;
      header.update(route);
    },
    unmount(): void {
      alive = false;
      window.clearInterval(timer);
      stopLists();
      stopMetrics();
      header.unmount();
    },
  };
}
