// Curves tab (`#/runs/{id}/curves?q=&x=&smooth=&cmp=&open=&at=`): every metric of a run as
// chart cards grouped into sections. Plots exist only near the viewport; SSE points update
// only the mounted charts whose series changed.

import { ChartView, type ChartContext, type Marker, type Range, type XMode } from "../curves/chart";
import { gateSummary } from "../curves/gates";
import { groupCharts, matchesQuery, type ChartDef, type KeyRef, type SectionDef } from "../curves/grouping";
import { episodeKind, episodeLabel, outcomeName } from "../episodes";
import { registerKeys } from "../keys";
import { emptyMetrics, lastPoint, stepAtTime, type RunMetrics } from "../metrics";
import { router, runHref, type Route } from "../router";
import { getLists, loadLeague, loadMetrics, runReplays, subscribeMetrics, useLists } from "../store";
import type { LeagueReport } from "../types";
import { chip, emptyState, errorPanel, field, h, loadPref, savePref, seg, skeletons } from "../ui/dom";
import { fmtBytes } from "../ui/format";
import { gateChips, gateStatus } from "../ui/gate";
import { glyph } from "../ui/glyphs";
import { mountRunHeader } from "../ui/runHeader";
import type { RunRoute, Screen } from "./screen";

const PINNED = "pinned";

interface Toggles {
  baselines: boolean;
  bands: boolean;
  markers: boolean;
}

interface Card {
  view: ChartView;
  def: ChartDef;
}

interface SectionView {
  id: string;
  label: string;
  el: HTMLElement;
  grid: HTMLElement;
  count: HTMLElement;
  rail: HTMLButtonElement;
  railCount: HTMLElement;
  cards: Card[];
}

function clampSmooth(v: unknown): number {
  const n = Number(v);
  return Number.isFinite(n) ? Math.min(0.99, Math.max(0, n)) : 0;
}

export function mount(el: HTMLElement, initial: Route): Screen {
  let route = initial as RunRoute;
  const runId = route.runId;
  let alive = true;

  // --- settings: the URL wins over localStorage ------------------------------------------------
  let cols = loadPref<number>("curves.cols", window.innerWidth >= 1366 ? 3 : 2);
  if (![2, 3, 4].includes(cols)) cols = 3;
  const pinned = new Set(loadPref<string[]>("curves.pinned", []));
  const collapsed = new Set(loadPref<string[]>("curves.collapsed", []));
  const toggles: Toggles = { baselines: true, bands: true, markers: true, ...loadPref<Partial<Toggles>>("curves.toggles", {}) };
  let query = route.query.q ?? "";
  let cmpId: string | null = route.query.cmp && route.query.cmp !== runId ? route.query.cmp : null;
  let league: LeagueReport | null = null;
  let loaded = false;

  const ctx: ChartContext = {
    metrics: emptyMetrics(runId),
    compare: null,
    xMode: (route.query.x ?? loadPref<string>("curves.x", "step")) === "time" ? "time" : "step",
    smooth: clampSmooth(route.query.smooth ?? loadPref<number>("curves.smooth", 0)),
    baselines: toggles.baselines,
    bands: toggles.bands,
    showMarkers: toggles.markers,
    markers: [],
    zoom: null,
    at: route.query.at !== undefined && Number.isFinite(Number(route.query.at)) ? Number(route.query.at) : null,
    setZoom,
    openMarker: (m) => router.navigate(runHref(runId, "episodes", m.replayId)),
  };

  // --- DOM -------------------------------------------------------------------------------------
  const root = h("div", { class: "run-screen" });
  el.append(root);
  const header = mountRunHeader(root, route);

  const search = h("input", { class: "input search", type: "search", placeholder: "Search keys", "aria-label": "Search metric keys", value: query });
  const xSeg = seg<XMode>(
    "X axis",
    [
      { value: "step", label: "Step" },
      { value: "time", label: "Time", title: "Elapsed wall time since the run's first point" },
    ],
    ctx.xMode,
    setXMode,
  );
  const smoothInput = h("input", { type: "range", min: "0", max: "0.99", step: "0.01", value: String(ctx.smooth), class: "range", "aria-label": "Smoothing (EMA weight)" });
  const smoothOut = h("output", { class: "range-out", text: ctx.smooth.toFixed(2) });
  const colSeg = seg<string>(
    "Columns",
    [2, 3, 4].map((n) => ({ value: String(n), label: String(n) })),
    String(cols),
    (v) => {
      cols = Number(v);
      savePref("curves.cols", cols);
      applyCols();
    },
  );
  const cmpSelect = h("select", { class: "select", "aria-label": "Compare with another run" });
  const cmpNote = h("span", { class: "muted cmp-note" });
  const resetZoom = h("button", { class: "chip reset", type: "button", hidden: true, title: "Show the whole x range (double-click a chart does the same)" }, "Reset zoom", glyph("close"));
  resetZoom.addEventListener("click", () => setZoom(null));
  const total = h("span", { class: "muted" });
  const toolbar = h(
    "div",
    { class: "curves-toolbar", role: "toolbar", "aria-label": "Chart settings" },
    search,
    field("X", xSeg.el),
    field("Smooth", h("span", { class: "range-wrap" }, smoothInput, smoothOut)),
    field("Columns", colSeg.el),
    field("Compare", cmpSelect),
    cmpNote,
    chip("Baselines", { pressed: toggles.baselines, title: "Dashed neutral baseline series", onClick: (on) => setToggle("baselines", on) }),
    chip("95% bands", { pressed: toggles.bands, title: "Filled 95% intervals (_lo / _hi)", onClick: (on) => setToggle("bands", on) }),
    chip("Episode markers", { pressed: toggles.markers, title: "Ticks on the x axis at the run's recorded episodes; click one to open it", onClick: (on) => setToggle("markers", on) }),
    h("span", { class: "spacer" }),
    resetZoom,
    total,
  );
  const rail = h("nav", { class: "rail", "aria-label": "Chart sections" });
  const strip = h("div", { class: "strip-slot" });
  const sectionsEl = h("div", { class: "sections" });
  const main = h("div", { class: "curves-main" }, strip, sectionsEl);
  const dialog = h("dialog", { class: "chart-dialog", "aria-label": "Enlarged chart" });
  root.append(toolbar, h("div", { class: "curves-body" }, rail, main), dialog);

  // --- charts ------------------------------------------------------------------------------------
  let sections: SectionView[] = [];
  let defs = new Map<string, ChartDef>();
  const byRaw = new Map<string, ChartView[]>();
  const cardOf = new Map<Element, ChartView>();
  let large: ChartView | null = null;
  let frame = 0;
  const dirty = new Set<ChartView>();
  let rebuildTimer: number | undefined;

  const observer = new IntersectionObserver(
    (entries) => {
      for (const e of entries) {
        const view = cardOf.get(e.target);
        if (!view) continue;
        if (e.isIntersecting) view.mount();
        else view.unmountPlot();
      }
    },
    { root: main, rootMargin: "400px 0px" },
  );
  const resizer = new ResizeObserver(() => schedule(resizeAll));
  resizer.observe(main);
  resizer.observe(dialog);

  /** Runs `fn` once in the next frame (coalesces bursts of slider / resize / SSE events). */
  const pending = new Set<() => void>();
  function schedule(fn: () => void): void {
    pending.add(fn);
    if (frame) return;
    frame = requestAnimationFrame(() => {
      frame = 0;
      const run = [...pending];
      pending.clear();
      if (alive) for (const f of run) f();
    });
  }

  function eachView(fn: (v: ChartView) => void): void {
    for (const s of sections) for (const c of s.cards) fn(c.view);
    if (large) fn(large);
  }
  const rebuildAll = (): void => eachView((v) => v.rebuild());
  const resizeAll = (): void => eachView((v) => v.resize());
  const redrawAll = (): void => eachView((v) => v.redraw());

  function setZoom(zoom: Range | null): void {
    ctx.zoom = zoom;
    resetZoom.hidden = zoom === null;
    eachView((v) => v.applyZoom());
  }

  function applyCols(): void {
    sectionsEl.style.setProperty("--cols", String(cols));
    schedule(resizeAll);
  }

  function computeMarkers(): void {
    const out: Marker[] = [];
    for (const r of runReplays(runId)) {
      const kind = episodeKind(r);
      if (kind === "other") continue;
      const x = ctx.xMode === "step" ? stepAtTime(ctx.metrics.clock, r.created_at) : r.created_at - ctx.metrics.minWall;
      if (x === null || !Number.isFinite(x) || x < 0) continue;
      out.push({ x, kind, replayId: r.id, label: `${episodeLabel(r)} · ${outcomeName(r.outcome) ?? r.outcome}` });
    }
    out.sort((a, b) => a.x - b.x);
    ctx.markers = out;
  }

  function destroyCards(): void {
    observer.disconnect();
    for (const s of sections) for (const c of s.cards) c.view.destroy();
    sections = [];
    byRaw.clear();
    cardOf.clear();
  }

  function makeSection(id: string, label: string, charts: ChartDef[]): SectionView {
    const count = h("span", { class: "n" });
    const grid = h("div", { class: "chart-grid" });
    const open = !collapsed.has(id);
    const toggle = h("button", { class: "csec-toggle", type: "button", "aria-expanded": String(open) }, glyph("chevron"), h("span", { text: label }), count);
    grid.hidden = !open;
    toggle.addEventListener("click", () => {
      const next = grid.hidden;
      grid.hidden = !next;
      toggle.setAttribute("aria-expanded", String(next));
      if (next) collapsed.delete(id);
      else collapsed.add(id);
      savePref("curves.collapsed", [...collapsed]);
    });
    const railCount = h("span", { class: "n" });
    const railItem = h("button", { class: "rail-item", type: "button" }, h("span", { text: label }), railCount);
    const sectionEl = h("section", { class: "csec", dataset: { section: id } }, h("h2", { class: "csec-head" }, toggle), grid);
    railItem.addEventListener("click", () => {
      main.scrollTop = sectionEl.offsetTop;
    });
    const cards = charts.map((def) => {
      const view = new ChartView(def, ctx, {
        pinned: pinned.has(def.id),
        onPin: (on) => {
          if (on) pinned.add(def.id);
          else pinned.delete(def.id);
          savePref("curves.pinned", [...pinned]);
          schedule(build);
        },
        onEnlarge: () => router.setQuery({ open: def.id }, { replace: false }),
      });
      grid.append(view.el);
      cardOf.set(view.el, view);
      observer.observe(view.el);
      for (const raw of def.raw) {
        const list = byRaw.get(raw);
        if (list) list.push(view);
        else byRaw.set(raw, [view]);
      }
      return { view, def };
    });
    return { id, label, el: sectionEl, grid, count, rail: railItem, railCount, cards };
  }

  /** Groups the keys of the run (and of the compare run) and rebuilds every card. */
  function build(): void {
    if (!loaded) return;
    const scroll = main.scrollTop;
    destroyCards();
    const keys = new Map<string, KeyRef>();
    for (const m of [ctx.metrics, ctx.compare]) {
      if (!m) continue;
      for (const [id, s] of m.series) if (!keys.has(id)) keys.set(id, { model: s.model, key: s.key });
    }
    const grouped: SectionDef[] = groupCharts(keys.values());
    defs = new Map(grouped.flatMap((s) => s.charts.map((c) => [c.id, c] as const)));
    if (defs.size === 0) {
      rail.replaceChildren();
      total.textContent = "";
      sectionsEl.replaceChildren(emptyState("No metrics logged yet for this run", "Charts appear as soon as the trainer logs its first points."));
      syncDialog();
      return;
    }
    const pins = grouped.flatMap((s) => s.charts).filter((c) => pinned.has(c.id));
    sections = [
      ...(pins.length > 0 ? [makeSection(PINNED, "Pinned", pins)] : []),
      ...grouped.map((s) => makeSection(s.id, s.label, s.charts)),
    ];
    sectionsEl.replaceChildren(...sections.map((s) => s.el));
    rail.replaceChildren(...sections.map((s) => s.rail));
    applyFilter();
    main.scrollTop = scroll;
    spy();
    syncDialog();
  }

  function applyFilter(): void {
    let shown = 0;
    let all = 0;
    for (const s of sections) {
      let n = 0;
      for (const c of s.cards) {
        const match = matchesQuery(c.def, query);
        c.view.el.hidden = !match;
        if (match) n++;
      }
      s.el.hidden = n === 0;
      s.rail.hidden = n === 0;
      const text = n === s.cards.length ? String(n) : `${n} of ${s.cards.length}`;
      s.count.textContent = text;
      s.railCount.textContent = String(n);
      if (s.id !== PINNED) {
        shown += n;
        all += s.cards.length;
      }
    }
    total.textContent = shown === all ? `${all} charts` : `${shown} of ${all} charts`;
    const none = sectionsEl.querySelector(".empty");
    if (shown === 0 && all > 0 && !none) {
      sectionsEl.append(emptyState("No chart matches the search", "Keys are matched as substrings, for example \"gate\" or \"tactics door\"."));
    } else if (shown > 0 && none) none.remove();
  }

  /** Scroll-spy: the rail highlights the section at the top of the scroll area. */
  function spy(): void {
    let current: SectionView | null = null;
    for (const s of sections) {
      if (s.el.hidden) continue;
      if (current === null || s.el.offsetTop <= main.scrollTop + 16) current = s;
    }
    for (const s of sections) {
      if (s === current) s.rail.setAttribute("aria-current", "true");
      else s.rail.removeAttribute("aria-current");
    }
  }
  main.addEventListener("scroll", () => schedule(spy), { passive: true });

  // --- enlarged chart ------------------------------------------------------------------------------
  function closeLarge(): void {
    large?.destroy();
    large = null;
  }

  function syncDialog(): void {
    const id = route.query.open;
    const def = id ? defs.get(id) : undefined;
    if (!def) {
      if (dialog.open) dialog.close();
      closeLarge();
      return;
    }
    closeLarge();
    const view = new ChartView(def, ctx, { large: true });
    large = view;
    const reset = h("button", { class: "btn", type: "button" }, "Reset zoom");
    reset.addEventListener("click", () => setZoom(null));
    const close = h("button", { class: "btn ghost icon", type: "button", "aria-label": "Close", title: "Close (Esc)" }, glyph("close"));
    close.addEventListener("click", () => dialog.close());
    dialog.replaceChildren(
      h("div", { class: "dialog-bar" }, h("span", { class: "muted", text: "Drag to zoom x, double-click to reset" }), h("span", { class: "spacer" }), reset, close),
      view.el,
    );
    if (!dialog.open) dialog.showModal();
    view.mount();
  }
  dialog.addEventListener("close", () => {
    closeLarge();
    if (alive && router.current().query.open) router.setQuery({ open: null });
  });

  // --- league summary strip ------------------------------------------------------------------------
  function renderStrip(): void {
    if (!league || !loaded) {
      strip.replaceChildren();
      return;
    }
    const parts: HTMLElement[] = [];
    const gate = gateSummary(ctx.metrics);
    if (gate) parts.push(gateStatus(gate), ...gateChips(gate, false));
    const arena = league.arena;
    if (arena) {
      for (const side of ["human", "zombie"] as const) {
        const e = arena.entries.find((x) => x.id === arena.latest[side]);
        if (!e) continue;
        parts.push(
          h("span", { class: "strip-item" }, h("span", { class: `side ${side}`, text: `${side} Elo` }), ` ${e.elo.toFixed(0)}`, h("span", { class: "pm", text: ` ±${((e.elo_hi - e.elo_lo) / 2).toFixed(0)}` })),
        );
      }
    }
    const anchor = (key: string): number | null => (lastPoint(ctx.metrics, "arena", key) ?? lastPoint(ctx.metrics, "human", key))?.value ?? null;
    const survived = anchor("anchor/survived");
    const caught = anchor("anchor/caught");
    if (survived !== null || caught !== null) {
      const pc = (v: number | null): string => (v === null ? "–" : `${(100 * v).toFixed(1)}%`);
      parts.push(h("span", { class: "strip-item", title: "Latest learned side against the scripted opponent" }, `Anchor: survived ${pc(survived)} · caught ${pc(caught)}`));
    }
    if (parts.length === 0) {
      strip.replaceChildren();
      return;
    }
    strip.replaceChildren(h("a", { class: "strip panel", href: runHref(runId, "league"), title: "Open the league report" }, ...parts));
  }

  // --- settings ------------------------------------------------------------------------------------
  function setXMode(mode: XMode, fromUrl = false): void {
    if (mode === ctx.xMode) return;
    ctx.xMode = mode;
    ctx.zoom = null; // the units changed
    resetZoom.hidden = true;
    xSeg.set(mode);
    computeMarkers();
    rebuildAll();
    if (!fromUrl) {
      savePref("curves.x", mode);
      router.setQuery({ x: mode === "step" ? null : mode });
    }
  }

  function setSmooth(value: number, fromUrl = false): void {
    if (value === ctx.smooth) return;
    ctx.smooth = value;
    smoothOut.textContent = value.toFixed(2);
    if (fromUrl) smoothInput.value = String(value);
    schedule(rebuildAll);
  }
  smoothInput.addEventListener("input", () => setSmooth(clampSmooth(smoothInput.value)));
  smoothInput.addEventListener("change", () => {
    savePref("curves.smooth", ctx.smooth);
    router.setQuery({ smooth: ctx.smooth > 0 ? String(ctx.smooth) : null });
  });

  function setToggle(name: keyof Toggles, on: boolean): void {
    toggles[name] = on;
    savePref("curves.toggles", toggles);
    ctx.baselines = toggles.baselines;
    ctx.bands = toggles.bands;
    ctx.showMarkers = toggles.markers;
    if (name === "markers") redrawAll();
    else rebuildAll();
  }

  let searchTimer: number | undefined;
  search.addEventListener("input", () => {
    query = search.value;
    applyFilter();
    spy();
    window.clearTimeout(searchTimer);
    searchTimer = window.setTimeout(() => router.setQuery({ q: query.trim() }), 250);
  });

  // --- compare -------------------------------------------------------------------------------------
  let cmpOptions = "";
  function renderCompareOptions(): void {
    const ids = getLists().runs.map((r) => r.run_id).filter((id) => id !== runId);
    if (cmpId && !ids.includes(cmpId)) ids.unshift(cmpId);
    const signature = ids.join("\n");
    if (signature !== cmpOptions) {
      cmpOptions = signature;
      cmpSelect.replaceChildren(new Option("None", ""), ...ids.map((id) => new Option(id, id)));
    }
    cmpSelect.value = cmpId ?? "";
  }
  cmpSelect.addEventListener("change", () => router.setQuery({ cmp: cmpSelect.value || null }));

  function loadCompare(): void {
    const id = cmpId;
    ctx.compare = null;
    cmpNote.textContent = "";
    cmpNote.title = "";
    if (!id) {
      build();
      return;
    }
    cmpNote.textContent = "loading…";
    loadMetrics(id, (bytes) => {
      if (alive && cmpId === id) cmpNote.textContent = `loading ${fmtBytes(bytes)}…`;
    }).then(
      (m) => {
        if (!alive || cmpId !== id) return;
        ctx.compare = m;
        cmpNote.textContent = "dashed";
        build();
      },
      (e: Error) => {
        if (!alive || cmpId !== id) return;
        cmpNote.textContent = "could not be loaded";
        cmpNote.title = e.message;
        build();
      },
    );
  }

  // --- loading -------------------------------------------------------------------------------------
  function load(): void {
    const progress = h("p", { class: "loading-text", role: "status", text: "Loading metrics…" });
    const bar = h("i");
    sectionsEl.replaceChildren(progress, h("div", { class: "progress" }, bar), h("div", { class: "chart-grid" }, ...skeletons(cols * 2, "card")));
    loadMetrics(runId, (bytes, all) => {
      if (!alive) return;
      progress.textContent = all ? `Loading metrics (${fmtBytes(Math.min(bytes, all))} of ${fmtBytes(all)})…` : `Loading metrics (${fmtBytes(bytes)})…`;
      if (all) bar.style.width = `${Math.min(100, (100 * bytes) / all)}%`;
    }).then(
      (m: RunMetrics) => {
        if (!alive) return;
        ctx.metrics = m;
        loaded = true;
        computeMarkers();
        renderStrip();
        if (cmpId) loadCompare();
        else build();
      },
      (e: Error) => {
        if (!alive) return;
        sectionsEl.replaceChildren(errorPanel("The metrics of this run could not be loaded.", e.message, load));
      },
    );
  }

  // --- subscriptions -------------------------------------------------------------------------------
  const flush = (): void => {
    for (const v of dirty) v.updateData();
    dirty.clear();
  };
  const stopMetrics = subscribeMetrics((id, changed, added) => {
    if (!loaded || (id !== runId && id !== cmpId)) return;
    if (added) {
      // A new key: regroup (rare, mostly at the start of a run).
      window.clearTimeout(rebuildTimer);
      rebuildTimer = window.setTimeout(() => alive && build(), 500);
      return;
    }
    let gate = false;
    for (const raw of changed) {
      if (raw.includes(":gate/") || raw.includes(":anchor/")) gate = true;
      for (const v of byRaw.get(raw) ?? []) dirty.add(v);
      if (large && large.def.raw.includes(raw)) dirty.add(large);
    }
    if (dirty.size > 0) schedule(flush);
    if (gate && id === runId) schedule(renderStrip);
  });
  let leagueAsked = false;
  const stopLists = useLists(() => {
    renderCompareOptions();
    // The summary strip exists only for league runs (asking for others would be a 404).
    if (!leagueAsked && getLists().leagues.has(runId)) {
      leagueAsked = true;
      loadLeague(runId).then(
        (r) => {
          if (!alive) return;
          league = r;
          renderStrip();
        },
        () => undefined, // the strip is optional; the League tab reports the error
      );
    }
    if (!loaded) return;
    computeMarkers();
    redrawAll();
  });
  const stopKeys = registerKeys([
    {
      keys: "/",
      label: "Focus the key search",
      group: "Curves",
      run: () => {
        search.focus();
        search.select();
      },
    },
  ]);

  applyCols();
  renderCompareOptions();
  load();

  return {
    update(next: Route): void {
      route = next as RunRoute;
      header.update(route);
      const q = route.query.q ?? "";
      if (q !== query.trim()) {
        query = q;
        search.value = q;
        applyFilter();
      }
      if (route.query.x !== undefined) setXMode(route.query.x === "time" ? "time" : "step", true);
      if (route.query.smooth !== undefined) setSmooth(clampSmooth(route.query.smooth), true);
      const at = route.query.at !== undefined && Number.isFinite(Number(route.query.at)) ? Number(route.query.at) : null;
      if (at !== ctx.at) {
        ctx.at = at;
        redrawAll();
      }
      const cmp = route.query.cmp && route.query.cmp !== runId ? route.query.cmp : null;
      if (cmp !== cmpId) {
        cmpId = cmp;
        renderCompareOptions();
        if (loaded) loadCompare();
      }
      const open = route.query.open ?? null;
      if (open !== (large?.def.id ?? null)) syncDialog();
    },
    unmount(): void {
      alive = false;
      cancelAnimationFrame(frame);
      window.clearTimeout(rebuildTimer);
      window.clearTimeout(searchTimer);
      stopMetrics();
      stopLists();
      stopKeys();
      resizer.disconnect();
      closeLarge();
      if (dialog.open) dialog.close();
      destroyCards();
      header.unmount();
    },
  };
}
