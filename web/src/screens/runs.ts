// Run index (`#/runs?q=`): a sortable, filterable table of the training runs.

import { countEpisodes } from "../episodes";
import { registerKeys } from "../keys";
import { router, runHref, type Route } from "../router";
import { getLists, refreshLists, runReplays, useLists } from "../store";
import type { RunSummary } from "../types";
import { badge, emptyState, errorPanel, h, liveDot, loadPref, savePref, skeletons } from "../ui/dom";
import { fmtSteps, isLive, relTime } from "../ui/format";
import type { Screen } from "./screen";

type SortKey = "run" | "step" | "updated" | "episodes" | "league";
interface Sort {
  key: SortKey;
  desc: boolean;
}

const COLUMNS: { key: SortKey | null; label: string; num?: boolean }[] = [
  { key: "run", label: "Run" },
  { key: null, label: "Sides" },
  { key: "step", label: "Last step", num: true },
  { key: "updated", label: "Updated" },
  { key: "episodes", label: "Episodes" },
  { key: "league", label: "League" },
];

export function mount(el: HTMLElement, route: Route): Screen {
  let query = route.query.q ?? "";
  let sort = loadPref<Sort>("runs.sort", { key: "updated", desc: true });

  const input = h("input", {
    class: "input search",
    type: "search",
    placeholder: "Filter runs",
    "aria-label": "Filter runs",
    value: query,
  });
  const count = h("span", { class: "muted" });
  const body = h("div", { class: "runs-body" });
  const root = h(
    "div",
    { class: "page" },
    h("div", { class: "page-head" }, h("h1", { class: "page-title", text: "Training runs" }), h("span", { class: "spacer" }), count, input),
    body,
  );
  el.append(root);

  input.addEventListener("input", () => {
    query = input.value;
    router.setQuery({ q: query.trim() });
    render();
  });

  function value(r: RunSummary, key: SortKey): number | string {
    switch (key) {
      case "run":
        return r.run_id;
      case "step":
        return r.last_step;
      case "updated":
        return r.updated;
      case "episodes":
        return runReplays(r.run_id).length;
      case "league":
        return getLists().leagues.has(r.run_id) ? 1 : 0;
    }
  }

  function render(): void {
    const lists = getLists();
    if (!lists.loaded) {
      body.replaceChildren(
        lists.error
          ? errorPanel("The run list could not be loaded.", lists.error, () => void refreshLists())
          : h("div", { class: "skeleton-rows" }, ...skeletons(8, "row")),
      );
      return;
    }
    const q = query.trim().toLowerCase();
    const runs = lists.runs.filter((r) => r.run_id.toLowerCase().includes(q));
    runs.sort((a, b) => {
      const va = value(a, sort.key);
      const vb = value(b, sort.key);
      const d = typeof va === "string" ? va.localeCompare(String(vb), undefined, { numeric: true }) : va - Number(vb);
      return (sort.desc ? -d : d) || b.updated - a.updated;
    });
    count.textContent = q ? `${runs.length} of ${lists.runs.length}` : `${lists.runs.length} runs`;
    if (lists.runs.length === 0) {
      body.replaceChildren(emptyState("No training runs yet", "Runs appear here once a trainer logs metrics to this server."));
      return;
    }
    if (runs.length === 0) {
      body.replaceChildren(emptyState("No run matches the filter", `Nothing contains "${query.trim()}".`));
      return;
    }
    const head = h(
      "tr",
      null,
      ...COLUMNS.map((c) => {
        const th = h("th", { class: c.num ? "num" : null, scope: "col" });
        if (!c.key) {
          th.textContent = c.label;
          return th;
        }
        const key = c.key;
        const on = sort.key === key;
        th.setAttribute("aria-sort", on ? (sort.desc ? "descending" : "ascending") : "none");
        const b = h("button", { class: "th-sort", type: "button" }, c.label, on ? h("span", { class: "dir", text: sort.desc ? "↓" : "↑" }) : null);
        b.addEventListener("click", () => {
          sort = { key, desc: on ? !sort.desc : key !== "run" };
          savePref("runs.sort", sort);
          render();
        });
        th.append(b);
        return th;
      }),
    );
    const rows = runs.map((r) => {
      const c = countEpisodes(runReplays(r.run_id));
      const href = runHref(r.run_id);
      const tr = h(
        "tr",
        { class: "clickable" },
        h("td", null, h("a", { class: "id", href, text: r.run_id })),
        h("td", null, ...r.models.map((m) => h("span", { class: `side ${m}`, text: m }))),
        h("td", { class: "num", title: r.last_step.toLocaleString("en-US"), text: fmtSteps(r.last_step) }),
        h("td", null, relTime(r.updated), isLive(r.updated) ? liveDot() : null),
        h(
          "td",
          null,
          c.total === 0 ? h("span", { class: "muted", text: "–" }) : h("span", { class: "n-eps", title: `${c.train} recorded during training`, text: c.train + c.other }),
          c.door > 0 ? badge("door", c.door, `${c.door} with a closed door (arena)`) : null,
          c.flag > 0 ? badge("flag", c.flag, `${c.flag} flagged by the trajectory analysis`) : null,
        ),
        h("td", null, lists.leagues.has(r.run_id) ? h("a", { href: runHref(r.run_id, "league"), text: "league" }) : h("span", { class: "muted", text: "–" })),
      );
      tr.addEventListener("click", (ev) => {
        if ((ev.target as HTMLElement).closest("a")) return;
        router.navigate(href);
      });
      return tr;
    });
    body.replaceChildren(
      h("div", { class: "panel table-wrap" }, h("table", { class: "tbl runs-table" }, h("thead", null, head), h("tbody", null, ...rows))),
    );
  }

  const stopLists = useLists(render);
  const stopKeys = registerKeys([
    {
      keys: "/",
      label: "Focus the run filter",
      group: "Runs",
      run: () => {
        input.focus();
        input.select();
      },
    },
  ]);
  render();

  return {
    update(next: Route): void {
      const q = next.query.q ?? "";
      if (q !== query.trim()) {
        query = q;
        input.value = q;
        render();
      }
    },
    unmount(): void {
      stopLists();
      stopKeys();
    },
  };
}
