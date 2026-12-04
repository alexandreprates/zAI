// Which metric keys share a chart (pure). Rules, in order:
// - the section is the key's first path segment, in `SECTION_ORDER`; `tactics/<side>/x`
//   (arena) and `tactics_train/<side>/x` (trainer) merge onto one chart per side, as "arena"
//   and "train" series;
// - `baseline_x` is drawn with `x` as a baseline series;
// - `x_lo` / `x_hi` (95% bounds) and `x_p10` / `x_p90` (around `x_median`) are the band of `x`;
// - `x_zN` (per zombie count) go to one "x by zombie count" chart;
// - the same key logged by several models shares a chart (one series per model), and so do
//   `x_human` / `x_zombie`, `human_x` / `zombie_x` and `human` / `zombie` when both exist.

import { rawId } from "../metrics";

export interface KeyRef {
  model: string;
  key: string;
}

export type BandKind = "ci" | "pct";

export interface SeriesDef {
  /** Stable within its chart (used for legend toggles). */
  id: string;
  label: string;
  /** What the series is about: `human`, `zombie`, `arena` or a model name; picks the colour. */
  entity: string;
  model: string;
  baseline: boolean;
  /** Zombie count of a `_zN` series. */
  zombies: number | null;
  /** Whether EMA smoothing applies (never to gate, stage or baseline series). */
  smooth: boolean;
  /** `rawId`s of the line and of its band bounds. */
  line: string | null;
  lo: string | null;
  hi: string | null;
  band: BandKind | null;
}

export interface ChartDef {
  /** Stable across runs: the pinning key and the `open=` URL value. */
  id: string;
  section: string;
  /** Last path segment. */
  title: string;
  /** Path before the title (`anchor`, `tactics/human`), may be empty. */
  group: string;
  unit: string;
  series: SeriesDef[];
  /** Lower-cased text the search box matches against. */
  search: string;
  /** Every `rawId` drawn on the chart. */
  raw: string[];
}

export interface SectionDef {
  id: string;
  label: string;
  charts: ChartDef[];
}

/** Sections shown first, in this order; anything else follows alphabetically. */
export const SECTION_ORDER = [
  "gate",
  "anchor",
  "elo",
  "xplay",
  "eval",
  "eval_vs_learned_human",
  "episode_A",
  "episode",
  "league",
  "pool",
  "tactics/human",
  "tactics/zombie",
  "train",
  "perf",
];

const SECTION_LABELS: Record<string, string> = {
  gate: "Gate",
  anchor: "Anchor",
  elo: "Elo",
  xplay: "Cross-play",
  eval: "Eval",
  eval_vs_learned_human: "Eval vs learned human",
  episode_A: "Episode (group A)",
  episode: "Episode",
  league: "League",
  pool: "Pool",
  "tactics/human": "Tactics: human",
  "tactics/zombie": "Tactics: zombie",
  train: "Train",
  perf: "Perf",
  other: "Other",
};

export function sectionLabel(id: string): string {
  if (SECTION_LABELS[id]) return SECTION_LABELS[id];
  const text = id.replace(/^tactics\//, "Tactics: ").replace(/_/g, " ");
  return text.charAt(0).toUpperCase() + text.slice(1);
}

function sectionRank(id: string): number {
  const i = SECTION_ORDER.indexOf(id);
  return i < 0 ? SECTION_ORDER.length : i;
}

type Role = "line" | "lo" | "hi";
type Side = "human" | "zombie";

interface Parsed {
  ref: KeyRef;
  /** Path segments of the chart before its name. */
  dir: string[];
  section: string;
  /** Name without the baseline prefix and the bound / count / percentile suffix. */
  core: string;
  baseline: boolean;
  role: Role;
  band: BandKind | null;
  zombies: number | null;
  /** `tactics` -> "arena", `tactics_train` -> "train". */
  tactic: "arena" | "train" | null;
}

const isSide = (s: string | undefined): s is Side => s === "human" || s === "zombie";
const other = (s: Side): Side => (s === "human" ? "zombie" : "human");

function parseKey(ref: KeyRef): Parsed {
  const seg = ref.key.split("/");
  let name = seg[seg.length - 1];
  const first = seg.length > 1 ? seg[0] : "other";
  const tactic = first === "tactics" ? "arena" : first === "tactics_train" ? "train" : null;
  const dir = seg.slice(0, -1);
  let section = first;
  if (tactic) {
    dir[0] = "tactics";
    section = `tactics/${dir[1] ?? "other"}`;
  }
  const baseline = name.startsWith("baseline_");
  if (baseline) name = name.slice("baseline_".length);
  let role: Role = "line";
  let band: BandKind | null = null;
  let zombies: number | null = null;
  let m: RegExpMatchArray | null;
  if ((m = name.match(/^(.+)_(lo|hi)$/))) {
    name = m[1];
    role = m[2] as Role;
    band = "ci";
  } else if ((m = name.match(/^(.+)_z(\d+)$/))) {
    name = m[1];
    zombies = Number(m[2]);
  } else if ((m = name.match(/^(.+)_(p10|median|p90)(_s)?$/))) {
    name = m[1] + (m[3] ?? "");
    role = m[2] === "p10" ? "lo" : m[2] === "p90" ? "hi" : "line";
    band = "pct";
  }
  return { ref, dir, section, core: name, baseline, role, band, zombies, tactic };
}

/** `x_human`, `human_x` or `human`: the side and what is left of the name. */
function sideOf(core: string): { side: Side; rest: string; swap: string } | null {
  if (isSide(core)) return { side: core, rest: "", swap: other(core) };
  let m: RegExpMatchArray | null;
  if ((m = core.match(/^(human|zombie)_(.+)$/))) {
    const side = m[1] as Side;
    return { side, rest: m[2], swap: `${other(side)}_${m[2]}` };
  }
  if ((m = core.match(/^(.+)_(human|zombie)$/))) {
    const side = m[2] as Side;
    return { side, rest: m[1], swap: `${m[1]}_${other(side)}` };
  }
  return null;
}

function unitOf(title: string): string {
  if (/_s$/.test(title)) return "s";
  if (/_m$/.test(title)) return "m";
  if (/_deg$/.test(title)) return "deg";
  if (/_gb$/.test(title)) return "GB";
  if (/per_min$/.test(title)) return "/min";
  return "";
}

const ENTITY_RANK: Record<string, number> = { human: 0, zombie: 1, arena: 2 };

interface Draft {
  def: ChartDef;
  series: Map<string, SeriesDef>;
}

/** Groups metric keys into sections of charts. */
export function groupCharts(keys: Iterable<KeyRef>): SectionDef[] {
  const parsed = [...keys].map(parseKey);
  const cores = new Set(parsed.filter((p) => !p.tactic).map((p) => `${p.dir.join("/")}|${p.core}`));
  const charts = new Map<string, Draft>();

  for (const p of parsed) {
    let name = p.core;
    let side: Side | null = null;
    if (!p.tactic) {
      const s = sideOf(p.core);
      if (s && cores.has(`${p.dir.join("/")}|${s.swap}`)) {
        side = s.side;
        name = s.rest;
      }
    }
    const path = name === "" ? p.dir : [...p.dir, name];
    const title = (path[path.length - 1] ?? p.ref.key) + (p.zombies !== null ? " by zombie count" : "");
    const id = path.join("/") + (p.zombies !== null ? "@z" : "");

    let entity: string;
    let label: string;
    if (p.tactic) {
      label = p.tactic;
      entity = p.tactic === "train" && isSide(p.dir[1]) ? p.dir[1] : p.tactic;
    } else {
      entity = side ?? p.ref.model;
      label = entity;
    }
    if (p.zombies !== null) label = `z${p.zombies}`;
    if (p.baseline) label = p.zombies !== null ? `baseline z${p.zombies}` : "baseline";

    let draft = charts.get(id);
    if (!draft) {
      draft = {
        def: {
          id,
          section: p.section,
          title,
          group: path.slice(0, -1).join("/"),
          unit: unitOf(path[path.length - 1] ?? ""),
          series: [],
          search: "",
          raw: [],
        },
        series: new Map(),
      };
      charts.set(id, draft);
    }
    const seriesId = [entity, p.ref.model, p.baseline ? "b" : "", p.zombies ?? "", side ? "s" : ""].join("|");
    let series = draft.series.get(seriesId);
    if (!series) {
      series = {
        id: seriesId,
        label,
        entity,
        model: p.ref.model,
        baseline: p.baseline,
        zombies: p.zombies,
        smooth: !p.baseline && p.section !== "gate" && p.ref.key !== "league/stage",
        line: null,
        lo: null,
        hi: null,
        band: null,
      };
      draft.series.set(seriesId, series);
    }
    const raw = rawId(p.ref.model, p.ref.key);
    series[p.role] = raw;
    if (p.band) series.band = p.band;
    draft.def.raw.push(raw);
  }

  const sections = new Map<string, SectionDef>();
  for (const { def, series } of charts.values()) {
    def.series = [...series.values()].sort(
      (a, b) =>
        Number(a.baseline) - Number(b.baseline) ||
        (ENTITY_RANK[a.entity] ?? 3) - (ENTITY_RANK[b.entity] ?? 3) ||
        (a.zombies ?? 0) - (b.zombies ?? 0) ||
        a.label.localeCompare(b.label) ||
        a.model.localeCompare(b.model),
    );
    // Same label twice (two models logging one key): tell them apart.
    const count = new Map<string, number>();
    for (const s of def.series) count.set(s.label, (count.get(s.label) ?? 0) + 1);
    for (const s of def.series) {
      if ((count.get(s.label) ?? 0) < 2) continue;
      const same = def.series.filter((o) => o.label === s.label);
      const byEntity = new Set(same.map((o) => o.entity)).size === same.length;
      s.label = `${s.label} (${byEntity ? s.entity : s.model})`;
    }
    def.search = [def.id, ...def.raw].join(" ").toLowerCase();
    let section = sections.get(def.section);
    if (!section) {
      section = { id: def.section, label: sectionLabel(def.section), charts: [] };
      sections.set(def.section, section);
    }
    section.charts.push(def);
  }
  const out = [...sections.values()].sort(
    (a, b) => sectionRank(a.id) - sectionRank(b.id) || a.id.localeCompare(b.id),
  );
  for (const s of out) s.charts.sort((a, b) => a.id.localeCompare(b.id));
  return out;
}

/** Whether a chart matches the search box (every whitespace-separated term, as a substring). */
export function matchesQuery(chart: ChartDef, query: string): boolean {
  const terms = query.toLowerCase().split(/\s+/).filter(Boolean);
  return terms.every((t) => chart.search.includes(t));
}
