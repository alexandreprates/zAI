// One chart card: header, HTML legend and a uPlot instance that exists only while the card is
// near the viewport (`mount` / `unmountPlot`, driven by the screen's IntersectionObserver).

import uPlot from "uplot";

import type { RawSeries, RunMetrics } from "../metrics";
import { h } from "../ui/dom";
import { fmtAxis, fmtElapsed, fmtSteps, fmtValue } from "../ui/format";
import { glyph } from "../ui/glyphs";
import type { ChartDef, SeriesDef } from "./grouping";
import { chartStyles, COMPARE_DASH, withAlpha, type SeriesStyle } from "./palette";
import { alignColumns, ema, nearestIndex, sortedColumn, valueAtOrBefore, type Column } from "./series";

export type XMode = "step" | "time";

export interface Range {
  min: number;
  max: number;
}

export type MarkerKind = "train" | "door" | "flag";

/** A recorded episode on the x axis. */
export interface Marker {
  /** In the current x unit (step or elapsed seconds). */
  x: number;
  kind: MarkerKind;
  replayId: string;
  label: string;
}

/** Settings shared by every chart of the screen; charts read it when they (re)build. */
export interface ChartContext {
  metrics: RunMetrics;
  compare: RunMetrics | null;
  xMode: XMode;
  /** EMA weight, 0 to 0.99. */
  smooth: number;
  baselines: boolean;
  /** 95% interval bands (percentile bands always show). */
  bands: boolean;
  showMarkers: boolean;
  /** Ascending by x. */
  markers: Marker[];
  /** Shared x zoom; `null` shows everything. */
  zoom: Range | null;
  /** Step to mark with a vertical line (`at=` of the URL, x = step only). */
  at: number | null;
  setZoom(zoom: Range | null): void;
  openMarker(marker: Marker): void;
}

export interface ChartOptions {
  /** The enlarged dialog variant: legend column with last values, log-y toggle. */
  large?: boolean;
  pinned?: boolean;
  onPin?: (pinned: boolean) => void;
  onEnlarge?: () => void;
}

const SYNC_KEY = "zai-curves";
const FONT = "11px system-ui, -apple-system, 'Segoe UI', sans-serif";
const AXIS: uPlot.Axis = {
  stroke: "#868d82",
  font: FONT,
  size: 44,
  gap: 6,
  grid: { stroke: "#232b29", width: 1 },
  ticks: { stroke: "#2b3431", width: 1, size: 4 },
};
/** Tick steps of the elapsed-time axis, in seconds (1 s to 10 d). */
const TIME_INCRS = [1, 5, 10, 30, 60, 300, 600, 1800, 3600, 7200, 10800, 21600, 43200, 86400, 172800, 432000, 864000];
const MARKER_COLORS: Record<MarkerKind, string> = { train: "#868d82", door: "#e08a4f", flag: "#e0609a" };
const MARKER_ORDER: MarkerKind[] = ["train", "door", "flag"];
const MARKER_ZONE_PX = 16;

/** uPlot passes `null` for the ticks a log axis filters out. */
const tick =
  (fmt: (v: number) => string) =>
  (v: number | null): string =>
    v === null || v === undefined ? "" : fmt(v);

interface Entry {
  id: string;
  label: string;
  style: SeriesStyle;
  compare: boolean;
  /** uPlot series index of the entry's line; 0 while it is hidden. */
  col: number;
  valueEl: HTMLElement;
  lastEl: HTMLElement | null;
  shown: string;
}

interface Built {
  data: uPlot.AlignedData;
  series: uPlot.Series[];
  bands: uPlot.Band[];
  /** Colour of each uPlot series' cursor point (`null`: no point). */
  points: (string | null)[];
  positive: boolean;
}

export class ChartView {
  readonly el: HTMLElement;
  private readonly host: HTMLElement;
  private readonly legend: HTMLElement;
  private readonly xEl: HTMLElement;
  private readonly lastEl: HTMLElement;
  private readonly tagEl: HTMLElement;
  private pinBtn: HTMLButtonElement | null = null;
  private logBtn: HTMLButtonElement | null = null;
  private readonly styles: Map<string, SeriesStyle>;
  private readonly hidden = new Set<string>();
  private entries: Entry[] = [];
  private plot: uPlot | null = null;
  private points: (string | null)[] = [];
  private mounted = false;
  private logY = false;
  private hover: Marker | null = null;
  private inside = false;
  private downAt: [number, number] = [0, 0];
  private xShown = "";

  constructor(
    readonly def: ChartDef,
    private readonly ctx: ChartContext,
    private readonly opts: ChartOptions = {},
  ) {
    this.styles = chartStyles(def);
    this.xEl = h("span", { class: "chart-x" });
    this.lastEl = h("span", { class: "chart-last" });
    this.tagEl = h("span", { class: "chart-tag", hidden: true });
    this.legend = h("div", { class: "chart-legend" });
    this.host = h("div", { class: "chart-plot" });

    const title = h(
      "span",
      { class: "chart-title", title: def.raw.join("\n") },
      def.group ? h("span", { class: "grp", text: `${def.group}/` }) : null,
      h("strong", { text: def.title }),
      def.unit ? h("span", { class: "unit", text: def.unit }) : null,
    );
    const head = h("header", { class: "chart-head" }, title, this.tagEl, h("span", { class: "spacer" }), this.xEl, this.lastEl);
    if (opts.large) {
      this.logBtn = h("button", { class: "chip", type: "button", "aria-pressed": "false", title: "Logarithmic y axis (positive values only)" }, "Log y");
      this.logBtn.addEventListener("click", () => {
        this.logY = !this.logY;
        this.rebuild();
      });
      head.append(this.logBtn);
    }
    if (opts.onPin) {
      this.pinBtn = h("button", { class: "btn ghost icon chart-btn pin", type: "button" });
      this.pinBtn.addEventListener("click", () => {
        const next = this.pinBtn?.getAttribute("aria-pressed") !== "true";
        this.setPinned(next);
        opts.onPin?.(next);
      });
      this.setPinned(opts.pinned === true);
      head.append(this.pinBtn);
    }
    if (opts.onEnlarge) {
      const enlarge = h("button", { class: "btn ghost icon chart-btn", type: "button", title: "Enlarge", "aria-label": `Enlarge ${def.id}` }, glyph("enlarge"));
      enlarge.addEventListener("click", opts.onEnlarge);
      head.append(enlarge);
      head.addEventListener("dblclick", opts.onEnlarge);
    }
    const body = opts.large ? h("div", { class: "chart-body" }, this.host, this.legend) : null;
    this.el = h(
      "article",
      { class: `chart-card${opts.large ? " large" : ""}`, tabindex: opts.large ? null : "0", "aria-label": `Chart ${def.id}`, dataset: { chart: def.id } },
      head,
      ...(body ? [body] : [this.legend, this.host]),
    );
    if (opts.onEnlarge) {
      this.el.addEventListener("keydown", (ev) => {
        if (ev.key === "Enter" && ev.target === this.el) opts.onEnlarge?.();
      });
    }
  }

  /** Whether the card currently holds a plot (or its "no data" note). */
  get isMounted(): boolean {
    return this.mounted;
  }

  setPinned(pinned: boolean): void {
    if (!this.pinBtn) return;
    this.pinBtn.setAttribute("aria-pressed", String(pinned));
    this.pinBtn.title = pinned ? "Unpin" : "Pin to the top";
    this.pinBtn.setAttribute("aria-label", `${pinned ? "Unpin" : "Pin"} ${this.def.id}`);
    this.pinBtn.replaceChildren(glyph(pinned ? "star-on" : "star"));
  }

  /** Creates the plot; a no-op when it exists or the card has no width yet. */
  mount(): void {
    if (this.mounted || this.host.clientWidth === 0) return;
    this.mounted = true;
    this.create();
  }

  /** Destroys the plot (the card keeps its size). */
  unmountPlot(): void {
    this.mounted = false;
    this.plot?.destroy();
    this.plot = null;
    this.host.replaceChildren();
  }

  /** Settings or series changed: rebuilds the plot if the card is mounted. */
  rebuild(): void {
    if (!this.mounted) return;
    this.plot?.destroy();
    this.plot = null;
    this.create();
  }

  /** New points arrived for series that already exist. */
  updateData(): void {
    if (!this.mounted) return;
    const built = this.build();
    if (!this.plot || !built || built.series.length !== this.plot.series.length) {
      this.rebuild();
      return;
    }
    this.plot.setData(built.data, this.ctx.zoom === null);
    if (this.ctx.zoom) this.plot.setScale("x", this.ctx.zoom);
    this.readout(this.plot);
  }

  /** Applies the shared x zoom. */
  applyZoom(): void {
    const u = this.plot;
    if (!u) return;
    const xs = u.data[0];
    const zoom = this.ctx.zoom;
    if (zoom) u.setScale("x", zoom);
    else if (xs.length > 1 && xs[xs.length - 1] > xs[0]) u.setScale("x", { min: xs[0], max: xs[xs.length - 1] });
  }

  /** Markers or the `at` line changed. */
  redraw(): void {
    this.plot?.redraw(false);
  }

  resize(): void {
    if (!this.mounted) {
      return;
    }
    const width = this.host.clientWidth;
    const height = this.host.clientHeight;
    if (!this.plot || width === 0 || height === 0) return;
    if (this.plot.width !== width || this.plot.height !== height) this.plot.setSize({ width, height });
  }

  destroy(): void {
    this.unmountPlot();
    this.el.remove();
  }

  // -------------------------------------------------------------------------------------------

  private column(raw: RawSeries, run: RunMetrics): Column {
    if (this.ctx.xMode === "step") return { x: raw.steps, y: raw.values };
    const t0 = run.minWall;
    return sortedColumn(
      raw.walls.map((w) => w - t0),
      raw.values,
    );
  }

  /** Legend entries and uPlot data / series of the current settings. */
  private build(): Built | null {
    const { ctx } = this;
    const columns: Column[] = [];
    const series: uPlot.Series[] = [{}];
    const bands: uPlot.Band[] = [];
    const points: (string | null)[] = [null];
    const entries: Entry[] = [];
    const previous = new Map(this.entries.map((e) => [e.id, e]));
    let positive = true;
    const width = this.opts.large ? 2 : 1.75;

    const push = (col: Column, opts: uPlot.Series, point: string | null): number => {
      columns.push(col);
      series.push({ spanGaps: true, points: { show: false }, ...opts });
      points.push(point);
      return series.length - 1;
    };

    const add = (s: SeriesDef, run: RunMetrics, compare: boolean): void => {
      if (s.baseline && !ctx.baselines) return;
      const raw = s.line ? run.series.get(s.line) : undefined;
      if (!raw || raw.steps.length === 0) return;
      const style = this.styles.get(s.id) ?? { color: "#a9ad9f" };
      const id = compare ? `cmp:${s.id}` : s.id;
      const old = previous.get(id);
      const entry: Entry = {
        id,
        label: compare ? `${s.label} · ${run.runId}` : s.label,
        style: compare ? { color: style.color, dash: COMPARE_DASH } : style,
        compare,
        col: 0,
        valueEl: old?.valueEl ?? h("span", { class: "val" }),
        lastEl: this.opts.large ? (old?.lastEl ?? h("span", { class: "val last" })) : null,
        shown: "",
      };
      entries.push(entry);
      if (this.hidden.has(id)) return;
      const col = this.column(raw, run);
      const smoothed = ctx.smooth > 0 && s.smooth;
      if (smoothed && !compare) {
        push(col, { label: `${entry.label} (raw)`, stroke: withAlpha(style.color, 0.25), width: 1 }, null);
      }
      const y = smoothed ? ema(col.y, ctx.smooth) : col.y;
      for (let i = 0; i < y.length && positive; i++) if (y[i] <= 0) positive = false;
      entry.col = push(
        { x: col.x, y },
        {
          label: entry.label,
          stroke: style.color,
          width: compare ? 1.25 : s.baseline ? 1 : width,
          dash: entry.style.dash,
        },
        style.color,
      );
      const lo = s.lo ? run.series.get(s.lo) : undefined;
      const hi = s.hi ? run.series.get(s.hi) : undefined;
      // Bands only around the run's own series: a baseline stays a plain dashed line.
      if (!compare && !s.baseline && lo && hi && (s.band === "pct" || ctx.bands)) {
        const edge: uPlot.Series = { stroke: "transparent", width: 0 };
        const hiIdx = push(this.column(hi, run), { ...edge, label: `${entry.label} hi` }, null);
        const loIdx = push(this.column(lo, run), { ...edge, label: `${entry.label} lo` }, null);
        bands.push({ series: [hiIdx, loIdx], fill: withAlpha(style.color, s.band === "pct" ? 0.1 : 0.16) });
      }
    };

    for (const s of this.def.series) add(s, ctx.metrics, false);
    if (ctx.compare) for (const s of this.def.series) add(s, ctx.compare, true);
    this.entries = entries;
    if (columns.length === 0) return null;
    const { x, ys } = alignColumns(columns);
    return { data: [x, ...ys], series, bands, points, positive };
  }

  private renderLegend(): void {
    const single = this.entries.length === 1 && !this.opts.large;
    // The legend row keeps its height when empty, so cards do not jump as plots mount.
    this.lastEl.hidden = !single;
    this.legend.replaceChildren();
    if (single) {
      // One series: its value sits in the header instead of a legend row.
      this.entries[0].valueEl = this.lastEl;
      this.entries[0].shown = "";
      return;
    }
    for (const e of this.entries) {
      if (e.valueEl === this.lastEl) e.valueEl = h("span", { class: "val" });
      const off = this.hidden.has(e.id);
      const swatch = h("i", { class: `swatch${e.style.dash ? " dashed" : ""}` });
      swatch.style.color = e.style.color;
      const item = h(
        "button",
        { class: "legend-item", type: "button", "aria-pressed": String(!off), title: off ? `Show ${e.label}` : `Hide ${e.label}` },
        swatch,
        h("span", { class: "name", text: e.label }),
        e.valueEl,
        e.lastEl,
      );
      item.addEventListener("click", () => {
        if (this.hidden.has(e.id)) this.hidden.delete(e.id);
        else this.hidden.add(e.id);
        this.rebuild();
      });
      this.legend.append(item);
    }
  }

  private renderTag(): void {
    const cmp = this.ctx.compare;
    let text = "";
    if (cmp) {
      const inMain = this.def.raw.some((id) => this.ctx.metrics.series.has(id));
      const inCmp = this.def.raw.some((id) => cmp.series.has(id));
      if (inMain && !inCmp) text = `not in ${cmp.runId}`;
      else if (!inMain && inCmp) text = `only in ${cmp.runId}`;
    }
    this.tagEl.textContent = text;
    this.tagEl.hidden = text === "";
  }

  private create(): void {
    const built = this.build();
    this.renderLegend();
    this.renderTag();
    const logOk = built !== null && built.positive;
    if (this.logBtn) {
      this.logBtn.disabled = !logOk;
      this.logBtn.setAttribute("aria-pressed", String(this.logY && logOk));
    }
    if (!built) {
      this.host.replaceChildren(h("div", { class: "chart-nodata", text: "No data for the current settings" }));
      for (const e of this.entries) e.valueEl.textContent = "";
      return;
    }
    this.host.replaceChildren();
    this.points = built.points;
    const time = this.ctx.xMode === "time";
    const options: uPlot.Options = {
      width: this.host.clientWidth,
      height: this.host.clientHeight || 220,
      padding: [8, 18, 0, 0],
      scales: { x: { time: false }, y: this.logY && logOk ? { distr: 3 } : {} },
      axes: [
        { ...AXIS, size: 28, ...(time ? { incrs: TIME_INCRS } : {}), values: (_u, ticks) => ticks.map(tick(time ? fmtElapsed : fmtAxis)) },
        { ...AXIS, values: (_u, ticks) => ticks.map(tick(fmtAxis)) },
      ],
      legend: { show: false },
      cursor: {
        x: true,
        y: false,
        points: {
          size: (_u, i) => (this.points[i] ? 7 : 0),
          width: (_u, i) => (this.points[i] ? 2 : 0),
          stroke: "#171c1b",
          fill: (_u, i) => this.points[i] ?? "transparent",
        },
        // The crosshair is shared by every chart; zoom is shared by the screen instead
        // (`ChartContext.setZoom`), so only pointer moves are published.
        sync: {
          key: SYNC_KEY,
          scales: ["x", null],
          filters: { pub: (type) => type === "mousemove" || type === "mouseleave" },
        },
        drag: { x: true, y: false, setScale: false },
      },
      series: built.series,
      bands: built.bands,
      hooks: {
        setCursor: [(u) => this.readout(u)],
        setSelect: [(u) => this.onSelect(u)],
        draw: [(u) => this.drawOverlay(u)],
      },
    };
    const u = new uPlot(options, built.data, this.host);
    this.plot = u;
    // The synced crosshair moves on every chart; episode markers react only under the pointer.
    this.inside = false;
    u.over.addEventListener("mouseenter", () => (this.inside = true));
    u.over.addEventListener("mouseleave", () => (this.inside = false));
    u.over.addEventListener("dblclick", () => this.ctx.setZoom(null));
    u.over.addEventListener("mousedown", (ev) => (this.downAt = [ev.clientX, ev.clientY]));
    u.over.addEventListener("click", (ev) => {
      const moved = Math.abs(ev.clientX - this.downAt[0]) + Math.abs(ev.clientY - this.downAt[1]);
      if (this.hover && moved < 4) this.ctx.openMarker(this.hover);
    });
    if (this.ctx.zoom) this.applyZoom();
    this.readout(u);
  }

  private onSelect(u: uPlot): void {
    const { left, width } = u.select;
    if (width < 2) return;
    const min = u.posToVal(left, "x");
    const max = u.posToVal(left + width, "x");
    u.setSelect({ left: 0, top: 0, width: 0, height: 0 }, false);
    if (max > min) this.ctx.setZoom({ min, max });
  }

  /** Episode marker under the pointer (bottom strip of the plot), preferring flag > door. */
  private markerAt(u: uPlot, left: number, top: number): Marker | null {
    const { markers, showMarkers } = this.ctx;
    const height = u.over.clientHeight;
    if (!showMarkers || markers.length === 0 || top < height - MARKER_ZONE_PX || top > height) return null;
    const near = nearestIndex(
      markers.map((m) => m.x),
      u.posToVal(left, "x"),
    );
    let best: Marker | null = null;
    const scan = (from: number, dir: 1 | -1): void => {
      for (let i = from; i >= 0 && i < markers.length; i += dir) {
        if (Math.abs(u.valToPos(markers[i].x, "x") - left) > 4) break;
        if (!best || MARKER_ORDER.indexOf(markers[i].kind) > MARKER_ORDER.indexOf(best.kind)) best = markers[i];
      }
    };
    scan(near, -1);
    scan(near + 1, 1);
    return best;
  }

  /** Cursor readout: x and each series' value at the cursor (latest values without one). */
  private readout(u: uPlot): void {
    const idx = u.cursor.idx;
    const has = idx !== null && idx !== undefined;
    const left = u.cursor.left ?? -1;
    const top = u.cursor.top ?? -1;
    const hover = has && this.inside && left >= 0 ? this.markerAt(u, left, top) : null;
    if (hover !== this.hover) {
      this.hover = hover;
      u.over.style.cursor = hover ? "pointer" : "";
    }
    let x = "";
    if (hover) x = `episode ${hover.label}`;
    else if (has) {
      const v = u.data[0][idx];
      x = this.ctx.xMode === "time" ? fmtElapsed(v) : `step ${fmtSteps(v)}`;
    }
    if (x !== this.xShown) {
      this.xShown = x;
      this.xEl.textContent = x;
      this.xEl.classList.toggle("marker", hover !== null);
    }
    const end = u.data[0].length - 1;
    for (const e of this.entries) {
      if (e.col === 0) {
        if (e.shown !== "") e.valueEl.textContent = e.shown = "";
        if (e.lastEl) e.lastEl.textContent = "";
        continue;
      }
      const ys = u.data[e.col];
      const text = fmtValue(valueAtOrBefore(ys, has ? idx : end));
      if (text !== e.shown) e.valueEl.textContent = e.shown = text;
      if (e.lastEl) e.lastEl.textContent = has ? fmtValue(valueAtOrBefore(ys, end)) : "";
    }
  }

  /** Episode ticks on the x axis and the `at` line, drawn over the series. */
  private drawOverlay(u: uPlot): void {
    const { ctx } = this;
    const c = u.ctx;
    const { left, top, width, height } = u.bbox;
    const pr = devicePixelRatio || 1;
    const min = u.scales.x.min ?? -Infinity;
    const max = u.scales.x.max ?? Infinity;
    c.save();
    if (ctx.showMarkers && ctx.markers.length > 0) {
      const w = Math.max(1, Math.round(pr));
      for (const kind of MARKER_ORDER) {
        c.fillStyle = MARKER_COLORS[kind];
        const tick = (kind === "train" ? 5 : 8) * pr;
        for (const m of ctx.markers) {
          if (m.kind !== kind || m.x < min || m.x > max) continue;
          const px = Math.round(u.valToPos(m.x, "x", true));
          if (px < left || px > left + width) continue;
          c.fillRect(px - Math.floor(w / 2), top + height - tick, w, tick);
        }
      }
    }
    if (ctx.at !== null && ctx.xMode === "step" && ctx.at >= min && ctx.at <= max) {
      const px = Math.round(u.valToPos(ctx.at, "x", true)) + 0.5;
      c.strokeStyle = "#e9e5d8";
      c.lineWidth = Math.max(1, pr);
      c.setLineDash([4 * pr, 3 * pr]);
      c.beginPath();
      c.moveTo(px, top);
      c.lineTo(px, top + height);
      c.stroke();
    }
    c.restore();
  }
}
