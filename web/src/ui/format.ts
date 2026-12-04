// Number and time formatting shared by every screen (pure).

/** Drops float noise (`0.30000000000000004` -> `0.3`). */
function tidy(v: number, digits = 6): string {
  return String(Number(v.toPrecision(digits)));
}

/** Training steps: `273.2 M`, `12.3 k`, `512`. */
export function fmtSteps(n: number): string {
  const a = Math.abs(n);
  if (a >= 1e6) return `${(n / 1e6).toFixed(1)} M`;
  if (a >= 1e3) return `${(n / 1e3).toFixed(1)} k`;
  return String(Math.round(n));
}

/** Axis ticks: `250M`, `1.5k`, `0.25`. */
export function fmtAxis(v: number): string {
  const a = Math.abs(v);
  if (a >= 1e9) return `${tidy(v / 1e9)}G`;
  if (a >= 1e6) return `${tidy(v / 1e6)}M`;
  if (a >= 1e4) return `${tidy(v / 1e3)}k`;
  return tidy(v);
}

/** A metric value for legends and tables, about 4 significant digits. */
export function fmtValue(v: number | null | undefined): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "–";
  const a = Math.abs(v);
  if (Number.isInteger(v) && a < 1e4) return String(v);
  if (a >= 1e9) return `${(v / 1e9).toFixed(2)}G`;
  if (a >= 1e6) return `${(v / 1e6).toFixed(2)}M`;
  if (a >= 1e4) return `${(v / 1e3).toFixed(1)}k`;
  if (a >= 100) return v.toFixed(1);
  if (a >= 10) return v.toFixed(2);
  if (a >= 1) return v.toFixed(3);
  if (a >= 0.001) return v.toFixed(4);
  return v.toExponential(2);
}

/** Signed value (`+0.137`, `-0.002`). */
export function fmtSigned(v: number | null | undefined): string {
  const s = fmtValue(v);
  return v !== null && v !== undefined && Number.isFinite(v) && v > 0 ? `+${s}` : s;
}

/** `m:ss` (or `h:mm:ss`) of a duration in seconds. */
export function fmtClock(seconds: number): string {
  const s = Math.max(0, Math.floor(seconds));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const ss = String(s % 60).padStart(2, "0");
  return h > 0 ? `${h}:${String(m).padStart(2, "0")}:${ss}` : `${m}:${ss}`;
}

/** Elapsed wall time for axes and readouts: `45s`, `12m`, `3.5h`, `2.1d`. */
export function fmtElapsed(seconds: number): string {
  const a = Math.abs(seconds);
  if (a >= 2 * 86400) return `${tidy(seconds / 86400, 3)}d`;
  if (a >= 3600) return `${tidy(seconds / 3600, 3)}h`;
  if (a >= 60) return `${tidy(seconds / 60, 3)}m`;
  return `${tidy(seconds, 3)}s`;
}

/** How long ago a unix time (seconds) was: `just now`, `5 min ago`, `2 h ago`, `3 d ago`. */
export function relTime(unix: number, now: number = Date.now() / 1000): string {
  const s = Math.max(0, now - unix);
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.floor(s / 60)} min ago`;
  if (s < 2 * 86400) return `${Math.floor(s / 3600)} h ago`;
  return `${Math.floor(s / 86400)} d ago`;
}

/** A run that logged within the last two minutes is live. */
export function isLive(updated: number, now: number = Date.now() / 1000): boolean {
  return now - updated < 120;
}

/** Byte counts: `14.5 MB`, `281 kB`. */
export function fmtBytes(n: number): string {
  return n >= 1e6 ? `${(n / 1e6).toFixed(1)} MB` : `${Math.round(n / 1e3)} kB`;
}
