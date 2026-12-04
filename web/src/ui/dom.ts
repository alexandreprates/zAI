// DOM builders shared by every screen: `h`, badges, chips, segmented controls and the
// empty / loading / error states. Class names are defined in `styles/components.css`.

import { glyph, type GlyphName } from "./glyphs";

export type Child = Node | string | number | null | undefined | false;
export type Props = Record<string, unknown>;

/**
 * Creates an element. Props: `class`, `text`, `dataset` (object), `on<event>` (listener),
 * booleans (attribute present or absent), anything else as an attribute (`aria-*` values are
 * written as given, so pass `"true"` / `"false"` strings or booleans).
 */
export function h<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  props?: Props | null,
  ...children: Child[]
): HTMLElementTagNameMap[K] {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props ?? {})) {
    if (v === null || v === undefined) continue;
    if (k === "class") el.className = String(v);
    else if (k === "text") el.textContent = String(v);
    else if (k === "dataset") Object.assign(el.dataset, v as Record<string, string>);
    else if (k.startsWith("on") && typeof v === "function") {
      el.addEventListener(k.slice(2).toLowerCase(), v as EventListener);
    } else if (k.startsWith("aria-")) el.setAttribute(k, String(v));
    else if (typeof v === "boolean") el.toggleAttribute(k, v);
    else el.setAttribute(k, String(v));
  }
  append(el, ...children);
  return el;
}

export function append(el: Element, ...children: Child[]): void {
  for (const c of children) {
    if (c === null || c === undefined || c === false) continue;
    el.append(c instanceof Node ? c : String(c));
  }
}

export type BadgeKind = "survived" | "caught" | "starved" | "door" | "flag" | "pass" | "fail" | "neutral";

const BADGE_GLYPHS: Partial<Record<BadgeKind, GlyphName>> = {
  survived: "survived",
  caught: "caught",
  starved: "starved",
  door: "door",
  flag: "flag",
  pass: "pass",
  fail: "fail",
};

/** `.badge.<kind>`: its glyph plus optional text; `title` also labels a text-less badge. */
export function badge(kind: BadgeKind, text?: string | number, title?: string): HTMLSpanElement {
  const name = BADGE_GLYPHS[kind];
  const label = title ?? (text === undefined ? kind : undefined);
  const el = h("span", { class: `badge ${kind}`, title: title ?? null });
  if (name) el.append(glyph(name, text === undefined ? label : undefined));
  if (text !== undefined) el.append(String(text));
  return el;
}

export interface ChipOptions {
  pressed?: boolean;
  /** Count shown after the label in `--text-3`. */
  count?: number;
  title?: string;
  onClick?: (pressed: boolean, ev: MouseEvent) => void;
}

/** `.chip` toggle button (`aria-pressed`); clicking flips it and calls `onClick`. */
export function chip(label: string, opts: ChipOptions = {}): HTMLButtonElement {
  const el = h("button", { class: "chip", type: "button", title: opts.title ?? null }, label);
  if (opts.count !== undefined) el.append(h("span", { class: "n", text: opts.count }));
  if (opts.pressed !== undefined) el.setAttribute("aria-pressed", String(opts.pressed));
  el.addEventListener("click", (ev) => {
    let next = true;
    if (el.hasAttribute("aria-pressed")) {
      next = el.getAttribute("aria-pressed") !== "true";
      el.setAttribute("aria-pressed", String(next));
    }
    opts.onClick?.(next, ev);
  });
  return el;
}

export interface SegOption<T extends string> {
  value: T;
  label: string;
  title?: string;
}

export interface Seg<T extends string> {
  el: HTMLDivElement;
  set(value: T): void;
}

/** `.seg` segmented control: one pressed button (`aria-pressed`) out of a few. */
export function seg<T extends string>(
  label: string,
  options: readonly SegOption<T>[],
  value: T,
  onChange: (value: T) => void,
): Seg<T> {
  const el = h("div", { class: "seg", role: "group", "aria-label": label });
  const buttons = options.map((o) => {
    const b = h("button", { type: "button", title: o.title ?? null, "aria-pressed": o.value === value }, o.label);
    b.addEventListener("click", () => {
      set(o.value);
      onChange(o.value);
    });
    el.append(b);
    return b;
  });
  function set(v: T): void {
    options.forEach((o, i) => buttons[i].setAttribute("aria-pressed", String(o.value === v)));
  }
  return { el, set };
}

/** Labelled control for toolbars: `<label class="field"><span>Label</span>control</label>`. */
export function field(label: string, control: HTMLElement): HTMLLabelElement {
  return h("label", { class: "field" }, h("span", { class: "field-label", text: label }), control);
}

/** Centred empty state: one sentence saying what to do, an optional detail line and action. */
export function emptyState(title: string, detail?: string, action?: HTMLElement): HTMLDivElement {
  return h(
    "div",
    { class: "empty" },
    h("p", { class: "empty-title", text: title }),
    detail ? h("p", { class: "empty-detail", text: detail }) : null,
    action ?? null,
  );
}

/** Inline error panel with the cause in monospace and an optional Retry button. */
export function errorPanel(message: string, cause?: string, onRetry?: () => void): HTMLDivElement {
  return h(
    "div",
    { class: "error-panel", role: "alert" },
    h("div", { class: "error-text" }, h("div", { text: message }), cause ? h("code", { text: cause }) : null),
    onRetry ? h("button", { class: "btn ghost", type: "button", onclick: onRetry }, "Retry") : null,
  );
}

/** `count` pulsing skeleton blocks of class `.skeleton.<shape>`. */
export function skeletons(count: number, shape: string): HTMLDivElement[] {
  return Array.from({ length: count }, () => h("div", { class: `skeleton ${shape}`, "aria-hidden": "true" }));
}

/** Dot shown next to a run that logged in the last two minutes. */
export function liveDot(): HTMLSpanElement {
  return h("span", { class: "live-dot", title: "Live: logged in the last 2 minutes", role: "img", "aria-label": "live" });
}

export function clear(el: Element): void {
  el.replaceChildren();
}

/** Reads a JSON value from localStorage (`zai.` prefix added); `fallback` when absent or bad. */
export function loadPref<T>(name: string, fallback: T): T {
  try {
    const raw = localStorage.getItem(`zai.${name}`);
    return raw === null ? fallback : (JSON.parse(raw) as T);
  } catch {
    return fallback;
  }
}

export function savePref(name: string, value: unknown): void {
  try {
    localStorage.setItem(`zai.${name}`, JSON.stringify(value));
  } catch {
    // Storage full or disabled: preferences just do not persist.
  }
}
