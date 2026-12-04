// The replay scrubber: track, fill, thumb, event markers (door closes and pickups seen so
// far), the "zombie close" band, an end marker in the outcome's colour and a hover tooltip.
// Dragging seeks continuously (the caller throttles what it sends).

import type { OutcomeName } from "../episodes";
import { h } from "../ui/dom";
import { fmtMmSs, nearestMarker, tickAtFraction, tickFraction, type Marker, type TickRange } from "./timeline";

export interface ScrubberOptions {
  /** A drag started (`true`) or ended (`false`). */
  onDrag(active: boolean): void;
  /** The tick under the pointer while dragging and, with `final`, where it was released. */
  onSeek(tick: number, final: boolean): void;
}

export interface Scrubber {
  el: HTMLElement;
  /** Length of the replay, in ticks, and seconds per tick. */
  setTotal(total: number, decisionDt: number): void;
  /** The playback position (ignored while dragging). */
  setTick(tick: number): void;
  setMarkers(markers: readonly Marker[], danger: readonly TickRange[]): void;
  /** Colour of the end marker; `null` hides it. */
  setEnd(outcome: OutcomeName | null): void;
  dragging(): boolean;
}

const MARKER_NAMES: Record<Marker["kind"], string> = { door: "door closed", food: "food picked up" };

export function createScrubber(opts: ScrubberOptions): Scrubber {
  const fill = h("div", { class: "fill" });
  const thumb = h("div", { class: "thumb" });
  const marks = h("div", { class: "marks" });
  const end = h("div", { class: "mark end", hidden: true });
  const tip = h("div", { class: "tooltip", hidden: true });
  const el = h(
    "div",
    {
      class: "scrub",
      role: "slider",
      tabindex: "0",
      "aria-label": "Position in the replay",
      "aria-valuemin": "0",
      "aria-valuemax": "0",
      "aria-valuenow": "0",
    },
    h("div", { class: "track" }),
    marks,
    fill,
    end,
    thumb,
    tip,
  );

  let total = 0;
  let dt = 0;
  let tick = 0;
  let drag = false;
  let markers: readonly Marker[] = [];

  function place(t: number): void {
    const pct = `${tickFraction(t, total) * 100}%`;
    fill.style.width = pct;
    thumb.style.left = pct;
    el.setAttribute("aria-valuenow", String(t));
    el.setAttribute("aria-valuetext", `${fmtMmSs(t * dt)} of ${fmtMmSs(total * dt)}`);
  }

  function tickAt(ev: PointerEvent): number {
    const box = el.getBoundingClientRect();
    return tickAtFraction(box.width > 0 ? (ev.clientX - box.left) / box.width : 0, total);
  }

  function showTip(ev: PointerEvent): void {
    if (total <= 0) return;
    const t = tickAt(ev);
    const box = el.getBoundingClientRect();
    // A marker within 6 px of the pointer names itself.
    const near = nearestMarker(markers, t, box.width > 0 ? (6 / box.width) * total : 0);
    tip.textContent = near ? `${fmtMmSs(near.tick * dt)} · ${MARKER_NAMES[near.kind]}` : fmtMmSs(t * dt);
    tip.hidden = false;
    const x = Math.max(0, Math.min(box.width, ev.clientX - box.left));
    tip.style.left = `${Math.max(tip.offsetWidth / 2, Math.min(box.width - tip.offsetWidth / 2, x))}px`;
  }

  el.addEventListener("pointerdown", (ev) => {
    if (ev.button !== 0 || total <= 0) return;
    ev.preventDefault();
    el.focus({ preventScroll: true });
    el.setPointerCapture(ev.pointerId);
    drag = true;
    el.classList.add("dragging");
    opts.onDrag(true);
    const t = tickAt(ev);
    place(t);
    opts.onSeek(t, false);
    showTip(ev);
  });
  el.addEventListener("pointermove", (ev) => {
    showTip(ev);
    if (!drag) return;
    const t = tickAt(ev);
    place(t);
    opts.onSeek(t, false);
  });
  const release = (ev: PointerEvent): void => {
    if (!drag) return;
    drag = false;
    el.classList.remove("dragging");
    tick = tickAt(ev);
    place(tick);
    opts.onSeek(tick, true);
    opts.onDrag(false);
  };
  el.addEventListener("pointerup", release);
  el.addEventListener("pointercancel", release);
  el.addEventListener("pointerleave", () => {
    if (!drag) tip.hidden = true;
  });
  el.addEventListener("lostpointercapture", () => (tip.hidden = true));

  return {
    el,
    setTotal(nextTotal: number, decisionDt: number): void {
      total = Math.max(0, nextTotal);
      dt = decisionDt;
      el.setAttribute("aria-valuemax", String(total));
      el.toggleAttribute("aria-disabled", total <= 0);
      if (!drag) place(tick);
    },
    setTick(next: number): void {
      tick = next;
      if (!drag) place(tick);
    },
    setMarkers(next: readonly Marker[], danger: readonly TickRange[]): void {
      markers = next;
      marks.replaceChildren(
        ...danger.map(([from, to]) => {
          const band = h("div", { class: "danger" });
          band.style.left = `${tickFraction(from, total) * 100}%`;
          band.style.width = `${Math.max(0, tickFraction(to + 1, total) - tickFraction(from, total)) * 100}%`;
          return band;
        }),
        ...next.map((m) => {
          const mark = h("div", { class: `mark ${m.kind}` });
          mark.style.left = `${tickFraction(m.tick, total) * 100}%`;
          return mark;
        }),
      );
    },
    setEnd(outcome: OutcomeName | null): void {
      end.hidden = outcome === null;
      end.className = `mark end ${outcome ?? ""}`;
    },
    dragging: () => drag,
  };
}
