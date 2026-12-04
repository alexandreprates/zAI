/**
 * Keyboard shortcuts. Screens register bindings while they are mounted; the `?` overlay lists
 * whatever is registered. Tokens are `KeyboardEvent.key` values (`"j"`, `"/"`, `"Escape"`,
 * `"ArrowLeft"`, `"Space"`), `"Shift+ArrowLeft"` for shifted non-character keys, and two-key
 * chords separated by a space (`"g r"`). Bindings are ignored while typing in a form control
 * unless `inInputs` is set; the binding registered last wins.
 */

export interface KeyBinding {
  keys: string;
  /** Shown in the help overlay. */
  label: string;
  /** Heading in the help overlay (default "General"). */
  group?: string;
  inInputs?: boolean;
  /** Return `false` to let the event through (not handled). */
  run: (ev: KeyboardEvent) => void | boolean;
}

const bindings: KeyBinding[] = [];
let chord: string | null = null;
let chordTimer: number | undefined;

/** Adds bindings; returns the function that removes them (call it on unmount). */
export function registerKeys(list: KeyBinding[]): () => void {
  bindings.push(...list);
  return () => {
    for (const b of list) {
      const i = bindings.indexOf(b);
      if (i >= 0) bindings.splice(i, 1);
    }
  };
}

/** Registered bindings, in registration order. */
export function listKeys(): readonly KeyBinding[] {
  return bindings;
}

/** The token of a key event, or `null` for modifier-only and Ctrl/Alt/Meta combinations. */
export function keyToken(ev: KeyboardEvent): string | null {
  if (ev.ctrlKey || ev.altKey || ev.metaKey) return null;
  if (["Shift", "Control", "Alt", "Meta"].includes(ev.key)) return null;
  if (ev.key === " ") return ev.shiftKey ? "Shift+Space" : "Space";
  if (ev.key.length === 1) return ev.key.toLowerCase() === ev.key.toUpperCase() ? ev.key : ev.key.toLowerCase();
  return ev.shiftKey ? `Shift+${ev.key}` : ev.key;
}

function typing(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  if (target.isContentEditable) return true;
  if (target instanceof HTMLTextAreaElement || target instanceof HTMLSelectElement) return true;
  return target instanceof HTMLInputElement && !["checkbox", "radio", "button", "range"].includes(target.type);
}

function onKeyDown(ev: KeyboardEvent): void {
  const key = keyToken(ev);
  if (key === null) return;
  const inInput = typing(ev.target);
  const token = chord ? `${chord} ${key}` : key;
  window.clearTimeout(chordTimer);
  chord = null;
  for (let i = bindings.length - 1; i >= 0; i--) {
    const b = bindings[i];
    if (b.keys !== token || (inInput && !b.inInputs)) continue;
    if (b.run(ev) === false) continue;
    ev.preventDefault();
    return;
  }
  // First key of a chord ("g" of "g r").
  if (!inInput && !token.includes(" ") && bindings.some((b) => b.keys.startsWith(`${key} `))) {
    chord = key;
    chordTimer = window.setTimeout(() => (chord = null), 1200);
  }
}

let installed = false;

/** Installs the document listener (once). */
export function initKeys(): void {
  if (installed) return;
  installed = true;
  document.addEventListener("keydown", onKeyDown);
}
