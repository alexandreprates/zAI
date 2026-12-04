// The match player: a stage with the 2D and 3D views (three.js is loaded the first time 3D is
// selected), the HUD beside it, the transport bar and the WebSocket stream of a replay or a
// live match. Screens put it next to a browser and give it the episode's neighbours.
//
// Stream protocol (`crates/zai-server/src/ws.rs`): MessagePack frames in (`init`, then one
// `snapshot` per decision and after every command), JSON commands out (`speed`, `pause`,
// `play`, and for replays `seek` to a decision tick).

import { Stream, type Command } from "../api";
import { outcomeName, type OutcomeName } from "../episodes";
import { compass, headingYaw } from "../firstperson";
import { registerKeys, type KeyBinding } from "../keys";
import type { CameraMode, Scene3D } from "../scene3d";
import { TopDown } from "../topdown";
import type { InitFrame, SnapshotFrame } from "../types";
import { setReconnecting } from "../ui/conn";
import { badge, h, loadPref, savePref, seg, type BadgeKind, type Seg } from "../ui/dom";
import { glyph, type GlyphName } from "../ui/glyphs";
import { createScrubber, type Scrubber } from "./scrubber";
import {
  addEventMarkers,
  addTick,
  carrySpeed,
  clampTick,
  fmtMmSs,
  inDanger,
  nearestZombie,
  seekBySeconds,
  SPEEDS,
  stepSpeed,
  throttle,
  type Marker,
  type TickRange,
} from "./timeline";

export type PlayerMode = "replay" | "live";
type ViewMode = "2d" | "3d";

const CAMERA_MODES: readonly CameraMode[] = ["follow", "orbit", "first"];
const MAX_RECONNECTS = 3;
const SEEK_INTERVAL_MS = 100;
const AUTOPLAY_DELAY_S = 3;
const TOAST_MS = 2000;
const NOISE_FLASH_MS = 1500;
const LOW_HUNGER_S = 20;

export interface OverlayAction {
  label: string;
  primary?: boolean;
  run(): void;
}

export interface OverlaySpec {
  title: string;
  detail?: string;
  /** Outcome (or other) badge above the title. */
  badge?: { kind: BadgeKind; text: string };
  actions: OverlayAction[];
}

export interface PlayerOptions {
  mode: PlayerMode;
  /** Previous / next episode of the list the player sits next to. */
  onPrev?(): void;
  onNext?(): void;
  /** Every `init` frame (a live match sends one per episode). */
  onInit?(init: InitFrame): void;
  /** Every snapshot, after the player handled it. */
  onSnapshot?(snapshot: SnapshotFrame, init: InitFrame): void;
  /** The socket closed unexpectedly. Resolve `false` to stop reconnecting (a live match that
   * is over: the screen shows its own overlay). */
  onStreamClosed?(): Promise<boolean>;
  /** The stage was cleared of overlays by the user (Esc). */
  onOverlayClosed?(): void;
}

export interface OpenOptions {
  /** Replay: start paused at this tick (the `?t=` deep link). */
  startTick?: number | null;
  /** Replay: the outcome from its summary, for the scrubber's end marker before the end. */
  outcome?: OutcomeName | null;
}

function iconButton(name: GlyphName, label: string, onClick: () => void, cls = "btn ghost icon"): HTMLButtonElement {
  const b = h("button", { class: cls, type: "button", title: label, "aria-label": label }, glyph(name));
  b.addEventListener("click", onClick);
  return b;
}

/** Keys that also act on the focused control: let the control have them. */
function onControl(ev: KeyboardEvent, tags: readonly string[]): boolean {
  const t = ev.target;
  return t instanceof HTMLElement && tags.includes(t.tagName);
}

export class Player {
  /** `.player`: stage, HUD and transport bar. */
  readonly el: HTMLElement;

  private readonly opts: PlayerOptions;
  private readonly view = new TopDown();
  private scene3d: Scene3D | null = null;
  private viewMode: ViewMode;
  private camera: CameraMode;
  private xray: boolean;
  private speedPref: number;
  private autoplay: boolean;

  private stream: Stream | null = null;
  private path: string | null = null;
  private init: InitFrame | null = null;
  private last: SnapshotFrame | null = null;
  private attempts = 0;
  private reconnectTimer: number | undefined;
  /** Applied by the next `init`: where to seek and whether to stay paused there. */
  private pendingSeek: { tick: number; paused: boolean } | null = null;
  private knownOutcome: OutcomeName | null = null;
  private markers: Marker[] = [];
  private danger: TickRange[] = [];
  private ended = false;
  private endDismissed = false;
  private autoplayTimer: number | undefined;
  private toastTimer: number | undefined;
  private noiseAt = 0;
  private dragWasPlaying = false;
  private hasNext = false;
  private destroyed = false;
  /** Live: the episode whose end was already announced. */
  private announced = -1;
  /** What the overlay currently shows: the end-of-replay panel or one set by the screen. */
  private overlayKind: "none" | "end" | "custom" | "lost" = "none";

  // --- elements ---------------------------------------------------------------------------------
  private readonly stage = h("div", { class: "stage" });
  private readonly view2d = h("div", { class: "view view-2d" });
  private readonly view3d = h("div", { class: "view view-3d", hidden: true });
  private readonly overlay = h("div", { class: "stage-overlay", hidden: true });
  private readonly toastEl = h("div", { class: "toast", role: "status", hidden: true });
  private readonly note = h("div", { class: "stage-note", role: "status", hidden: true });

  private readonly hud = h("div", { class: "hud", "aria-label": "Match state" });
  private readonly hudOutcome = h("div", { class: "hud-outcome", hidden: true });
  private readonly hudTime = h("span");
  private readonly hudTick = h("span", { class: "muted" });
  private readonly hudMeter = h("span", { class: "meter" }, h("i"));
  private readonly hudHunger = h("span");
  private readonly hudCarried = h("span");
  private readonly hudZombies = h("span");
  private readonly hudNearest = h("span");
  private readonly hudFood = h("span");
  private readonly hudSpeed = h("span");
  private readonly hudSeen = h("span");
  private readonly hudHeading = h("span");
  private readonly hudNoise = h("div", { class: "hud-row wide noise fp" });
  private fpRows: HTMLElement[] = [];

  private readonly playBtn: HTMLButtonElement;
  private readonly prevBtn: HTMLButtonElement | null = null;
  private readonly nextBtn: HTMLButtonElement | null = null;
  private readonly stepBack: HTMLButtonElement | null = null;
  private readonly stepFwd: HTMLButtonElement | null = null;
  private readonly timeNow = h("span", { class: "now", text: "00:00" });
  private readonly timeTotal = h("span", { class: "total" });
  private readonly scrub: Scrubber | null = null;
  private readonly speedSel = h("select", { class: "select speed", "aria-label": "Playback speed", title: "Playback speed ([ slower, ] faster)" });
  private readonly viewSeg: Seg<ViewMode>;
  private readonly cameraSeg: Seg<CameraMode>;
  private readonly xrayBtn: HTMLButtonElement;
  private readonly sendSeek = throttle((tick: number) => this.send({ cmd: "seek", tick }), SEEK_INTERVAL_MS);
  private readonly unregisterKeys: () => void;

  constructor(opts: PlayerOptions) {
    this.opts = opts;
    const replay = opts.mode === "replay";
    this.viewMode = loadPref<string>("view", "2d") === "3d" ? "3d" : "2d";
    const camera = loadPref<string>("camera", "follow") as CameraMode;
    this.camera = CAMERA_MODES.includes(camera) ? camera : "follow";
    this.xray = loadPref<boolean>("xray", false) === true;
    const speed = loadPref<number>("speed", 1);
    this.speedPref = SPEEDS.includes(speed) ? speed : 1;
    this.autoplay = loadPref<boolean>("autoplayNext", false) === true;

    this.stage.append(this.view2d, this.view3d, this.note, this.toastEl, this.overlay);
    this.buildHud();

    // --- transport bar ---------------------------------------------------------------------------
    this.playBtn = iconButton("play", "Play (Space)", () => this.togglePlay(), "btn primary icon");
    const transport = h("div", { class: "transport-row" });
    if (replay) {
      this.prevBtn = iconButton("prev", "Previous episode (K or P)", () => this.opts.onPrev?.());
      this.stepBack = iconButton("step-back", "Back one decision (Shift+Left)", () => this.step(-1));
      this.stepFwd = iconButton("step-fwd", "Forward one decision (Shift+Right)", () => this.step(1));
      this.nextBtn = iconButton("next", "Next episode (J or N)", () => this.opts.onNext?.());
      transport.append(this.prevBtn, this.stepBack, this.playBtn, this.stepFwd, this.nextBtn);
    } else {
      transport.append(this.playBtn);
    }
    const time = h("span", { class: "time" }, this.timeNow);
    if (replay) time.append(" / ", this.timeTotal);
    transport.append(time);
    if (replay) {
      this.scrub = createScrubber({
        onDrag: (active) => this.onDrag(active),
        onSeek: (tick, final) => {
          this.sendSeek.call(tick);
          if (final) this.sendSeek.flush();
        },
      });
      transport.append(this.scrub.el);
    } else {
      transport.append(h("span", { class: "spacer" }));
    }
    this.fillSpeeds(null);
    this.speedSel.addEventListener("change", () => this.setSpeed(Number(this.speedSel.value)));
    transport.append(this.speedSel);

    this.viewSeg = seg<ViewMode>(
      "View",
      [
        { value: "2d", label: "2D", title: "Top-down map (V)" },
        { value: "3d", label: "3D", title: "3D scene (V)" },
      ],
      this.viewMode,
      (v) => void this.setView(v),
    );
    this.cameraSeg = seg<CameraMode>(
      "3D camera",
      [
        { value: "follow", label: "Follow", title: "Orbit around the human (C cycles)" },
        { value: "orbit", label: "Orbit", title: "Free camera (C cycles)" },
        { value: "first", label: "First person", title: "Through the human's eyes: only what it sees (C cycles)" },
      ],
      this.camera,
      (c) => this.setCamera(c),
    );
    this.xrayBtn = h(
      "button",
      { class: "chip", type: "button", "aria-pressed": String(this.xray), title: "First person: show the zombies the human cannot see, translucent (X)" },
      "X-ray",
    );
    this.xrayBtn.addEventListener("click", () => this.setXray(!this.xray));
    const views = h(
      "div",
      { class: "transport-row views" },
      this.viewSeg.el,
      this.cameraSeg.el,
      this.xrayBtn,
      h("span", { class: "spacer" }),
      iconButton("fullscreen", "Fullscreen (F)", () => this.toggleFullscreen()),
    );
    const bar = h("div", { class: "transport", role: "toolbar", "aria-label": "Playback" }, transport, views);

    this.el = h("div", { class: `player ${opts.mode}` }, this.stage, this.hud, bar);
    this.unregisterKeys = registerKeys(this.keys());

    void this.view.mount(this.view2d).then(() => {
      if (this.destroyed) return;
      if (this.init) this.view.setInit(this.init);
      if (this.last) this.view.pushSnapshot(this.last);
      this.view.setActive(this.viewMode === "2d");
    });
    void this.setView(this.viewMode);
    this.render();
  }

  // --- public -----------------------------------------------------------------------------------

  /** Opens a stream (`/ws/replay/{id}` or `/ws/match/{id}`), replacing the current one. */
  open(path: string, o: OpenOptions = {}): void {
    this.closeStream();
    this.path = path;
    this.init = this.last = null;
    this.attempts = 0;
    this.markers = [];
    this.danger = [];
    this.ended = false;
    this.endDismissed = false;
    this.announced = -1;
    this.knownOutcome = o.outcome ?? null;
    this.pendingSeek = o.startTick !== null && o.startTick !== undefined ? { tick: o.startTick, paused: true } : null;
    this.hideOverlay();
    this.view.clear();
    this.scene3d?.clear();
    this.scrub?.setTotal(0, 0);
    this.scrub?.setTick(0);
    this.scrub?.setMarkers([], []);
    this.scrub?.setEnd(null);
    this.setNote("Connecting");
    this.connect();
    this.render();
  }

  /** Closes the stream and empties the stage. */
  close(): void {
    this.closeStream();
    this.path = null;
    this.init = this.last = null;
    this.hideOverlay();
    this.setNote(null);
    this.view.clear();
    this.scene3d?.clear();
    this.render();
  }

  destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    this.closeStream();
    this.unregisterKeys();
    window.clearTimeout(this.toastTimer);
    if (document.fullscreenElement === this.el) void document.exitFullscreen().catch(() => undefined);
    this.view.destroy();
    this.scene3d?.destroy();
    this.el.remove();
  }

  isOpen(): boolean {
    return this.path !== null;
  }

  /** The tick on screen (0 before the first frame). */
  currentTick(): number {
    return this.last?.tick ?? 0;
  }

  /** Replay: jumps to a tick and pauses there. */
  seekTo(tick: number): void {
    if (!this.init) {
      this.pendingSeek = { tick, paused: true };
      return;
    }
    this.send({ cmd: "pause" });
    this.send({ cmd: "seek", tick: clampTick(tick, this.total()) });
  }

  /** Replay: the outcome from its summary, once known (colours the scrubber's end marker). */
  setOutcome(outcome: OutcomeName | null): void {
    if (outcome === null || outcome === this.knownOutcome) return;
    this.knownOutcome = outcome;
    this.scrub?.setEnd(outcome);
  }

  /** Whether the list has an episode before / after this one. */
  setNeighbours(prev: boolean, next: boolean): void {
    this.hasNext = next;
    if (this.prevBtn) this.prevBtn.disabled = !prev;
    if (this.nextBtn) this.nextBtn.disabled = !next;
    if (this.overlayKind === "end") this.showEnd();
  }

  /** Covers the stage with a panel (match finished, stopped or failed). */
  showOverlay(spec: OverlaySpec): void {
    this.cancelAutoplay();
    this.overlayKind = "custom";
    this.renderOverlay(spec, "");
    this.render();
  }

  hideOverlay(): void {
    this.cancelAutoplay();
    this.overlayKind = "none";
    this.overlay.hidden = true;
    this.overlay.replaceChildren();
    this.render();
  }

  /** A short message over the stage (the end of a live episode). */
  toast(text: string, kind?: BadgeKind): void {
    window.clearTimeout(this.toastTimer);
    this.toastEl.replaceChildren(kind ? badge(kind) : "", text);
    this.toastEl.hidden = false;
    this.toastTimer = window.setTimeout(() => (this.toastEl.hidden = true), TOAST_MS);
  }

  // --- stream -----------------------------------------------------------------------------------

  private connect(): void {
    if (this.path === null || this.destroyed) return;
    this.stream = new Stream(
      this.path,
      (frame) => (frame.type === "init" ? this.onInit(frame) : this.onSnapshot(frame)),
      () => void this.onClose(),
    );
  }

  private closeStream(): void {
    window.clearTimeout(this.reconnectTimer);
    this.cancelAutoplay();
    this.sendSeek.cancel();
    this.stream?.close();
    this.stream = null;
    setReconnecting("match stream", false);
  }

  private send(c: Command): void {
    this.stream?.send(c);
  }

  private async onClose(): Promise<void> {
    const path = this.path;
    this.stream = null;
    if (this.opts.onStreamClosed) {
      const again = await this.opts.onStreamClosed().catch(() => true);
      if (this.destroyed || this.path !== path) return;
      if (!again) {
        this.setNote(null);
        return;
      }
    }
    // Come back where playback was, in the state it was in.
    if (this.opts.mode === "replay" && this.last) {
      this.pendingSeek = { tick: this.last.tick, paused: this.last.paused || this.ended };
    }
    this.attempts += 1;
    if (this.attempts > MAX_RECONNECTS) {
      setReconnecting("match stream", false);
      this.setNote(null);
      this.overlayKind = "lost";
      this.renderOverlay(
        {
          title: "Connection lost",
          detail: this.init ? "The stream closed and did not come back." : "The stream could not be opened.",
          actions: [
            {
              label: "Retry",
              primary: true,
              run: () => {
                this.attempts = 0;
                this.hideOverlay();
                this.setNote("Connecting");
                this.connect();
              },
            },
          ],
        },
        "",
      );
      return;
    }
    setReconnecting("match stream", true);
    this.setNote(`Reconnecting (${this.attempts} of ${MAX_RECONNECTS})`);
    this.reconnectTimer = window.setTimeout(() => this.connect(), 600 * 2 ** (this.attempts - 1));
  }

  private onInit(frame: InitFrame): void {
    const previous = this.init;
    this.init = frame;
    this.attempts = 0;
    setReconnecting("match stream", false);
    this.setNote(null);
    if (this.overlayKind === "lost") this.hideOverlay();
    this.view.setInit(frame);
    this.scene3d?.setInit(frame);
    if (this.opts.mode === "replay") {
      this.scrub?.setTotal(frame.total_ticks ?? 0, frame.decision_dt);
      this.scrub?.setMarkers(this.markers, this.danger);
      this.scrub?.setEnd(this.knownOutcome);
      if (this.speedPref !== 1) this.send({ cmd: "speed", value: this.speedPref });
      if (this.pendingSeek) {
        if (this.pendingSeek.paused) this.send({ cmd: "pause" });
        this.send({ cmd: "seek", tick: clampTick(this.pendingSeek.tick, this.total()) });
        this.pendingSeek = null;
      }
    } else if (previous && previous.episode !== frame.episode) {
      this.last = null; // a new episode of the live match
    }
    this.opts.onInit?.(frame);
    this.render();
  }

  private onSnapshot(frame: SnapshotFrame): void {
    const init = this.init;
    if (!init) return;
    this.last = frame;
    this.view.pushSnapshot(frame);
    this.scene3d?.pushSnapshot(frame);

    if (this.opts.mode === "replay") {
      let changed = addEventMarkers(this.markers, frame.tick, frame.events);
      if (frame.outcome === "running" && inDanger(frame.human, frame.zombies)) {
        changed = addTick(this.danger, frame.tick) || changed;
      }
      if (changed) this.scrub?.setMarkers(this.markers, this.danger);
      const total = this.total();
      const ended = total > 0 && frame.tick >= total;
      if (ended) {
        const outcome = outcomeName(frame.outcome);
        if (outcome && outcome !== this.knownOutcome) {
          this.knownOutcome = outcome;
          this.scrub?.setEnd(outcome);
        }
      }
      if (ended !== this.ended) {
        this.ended = ended;
        if (!ended) {
          this.endDismissed = false;
          if (this.overlayKind === "end") this.hideOverlay();
        }
      }
      if (ended && this.overlayKind === "none" && !this.endDismissed && !this.scrub?.dragging()) this.showEnd();
    } else if (frame.outcome !== "running" && this.announced !== init.episode) {
      this.announced = init.episode;
      const outcome = outcomeName(frame.outcome);
      this.toast(`Episode ${init.episode}: ${outcome ?? frame.outcome}`, outcome ?? undefined);
    }
    this.render();
    this.opts.onSnapshot?.(frame, init);
  }

  private total(): number {
    return this.init?.total_ticks ?? 0;
  }

  // --- commands ---------------------------------------------------------------------------------

  private togglePlay(): void {
    if (!this.last) return;
    if (this.ended) {
      this.restart();
      return;
    }
    this.send(this.last.paused ? { cmd: "play" } : { cmd: "pause" });
  }

  private restart(): void {
    if (this.opts.mode !== "replay" || !this.init) return;
    this.send({ cmd: "seek", tick: 0 });
    this.send({ cmd: "play" });
  }

  private step(dir: 1 | -1): void {
    if (this.opts.mode !== "replay" || !this.last) return;
    this.send({ cmd: "pause" });
    this.send({ cmd: "seek", tick: clampTick(this.last.tick + dir, this.total()) });
  }

  private jump(seconds: number): void {
    if (this.opts.mode !== "replay" || !this.last || !this.init) return;
    this.send({ cmd: "seek", tick: seekBySeconds(this.last.tick, seconds, this.init.decision_dt, this.total()) });
  }

  private setSpeed(value: number): void {
    if (!Number.isFinite(value)) return;
    if (this.opts.mode === "replay" && value > 0) {
      this.speedPref = value;
      savePref("speed", value);
    }
    this.send({ cmd: "speed", value });
    this.fillSpeeds(value);
  }

  private onDrag(active: boolean): void {
    if (!this.last) return;
    if (active) {
      this.dragWasPlaying = !this.last.paused && !this.ended;
      if (this.dragWasPlaying) this.send({ cmd: "pause" });
      return;
    }
    if (this.dragWasPlaying) this.send({ cmd: "play" });
  }

  // --- views ------------------------------------------------------------------------------------

  private async setView(mode: ViewMode): Promise<void> {
    this.viewMode = mode;
    savePref("view", mode);
    this.viewSeg.set(mode);
    if (mode === "3d" && !this.scene3d) {
      const { Scene3D } = await import("../scene3d");
      if (this.destroyed) return;
      if (!this.scene3d) {
        const scene = new Scene3D();
        scene.mount(this.view3d);
        scene.setCameraMode(this.camera);
        scene.setXray(this.xray);
        // Catch up with the stream: the static map and the latest state.
        if (this.init) scene.setInit(this.init);
        if (this.last) scene.pushSnapshot(this.last);
        this.scene3d = scene;
      }
    }
    if (this.viewMode !== mode) return; // switched again while loading
    this.view2d.hidden = mode !== "2d";
    this.view3d.hidden = mode !== "3d";
    this.view.setActive(mode === "2d");
    this.scene3d?.setActive(mode === "3d");
    this.render();
  }

  private setCamera(camera: CameraMode): void {
    this.camera = camera;
    savePref("camera", camera);
    this.cameraSeg.set(camera);
    this.scene3d?.setCameraMode(camera);
    this.render();
  }

  private setXray(on: boolean): void {
    this.xray = on;
    savePref("xray", on);
    this.xrayBtn.setAttribute("aria-pressed", String(on));
    this.scene3d?.setXray(on);
  }

  private toggleFullscreen(): void {
    if (document.fullscreenElement === this.el) void document.exitFullscreen().catch(() => undefined);
    else void this.el.requestFullscreen?.().catch(() => undefined);
  }

  // --- overlays ---------------------------------------------------------------------------------

  private setNote(text: string | null): void {
    this.note.hidden = text === null;
    this.note.textContent = text ?? "";
  }

  private renderOverlay(spec: OverlaySpec, cls: string, extra?: HTMLElement): void {
    const panel = h("div", { class: "panel", role: "dialog", "aria-label": spec.title });
    if (spec.badge) panel.append(h("div", { class: "overlay-badge" }, badge(spec.badge.kind, spec.badge.text)));
    panel.append(h("p", { class: "overlay-title", text: spec.title }));
    if (spec.detail) panel.append(h("p", { class: "muted", text: spec.detail }));
    const actions = h("div", { class: "overlay-actions" });
    for (const a of spec.actions) {
      const b = h("button", { class: a.primary ? "btn primary" : "btn", type: "button" }, a.label);
      b.addEventListener("click", () => a.run());
      actions.append(b);
    }
    if (spec.actions.length > 0) panel.append(actions);
    if (extra) panel.append(extra);
    this.overlay.className = `stage-overlay ${cls}`;
    this.overlay.replaceChildren(panel);
    this.overlay.hidden = false;
  }

  /** End of a replay: the last frame stays visible behind a small panel. */
  private showEnd(): void {
    if (!this.last) return;
    this.cancelAutoplay();
    this.overlayKind = "end";
    const outcome = outcomeName(this.last.outcome);
    const check = h("input", { type: "checkbox" });
    check.checked = this.autoplay;
    const countdown = h("span", { class: "muted" });
    check.addEventListener("change", () => {
      this.autoplay = check.checked;
      savePref("autoplayNext", this.autoplay);
      this.cancelAutoplay();
      countdown.textContent = "";
      if (this.autoplay) schedule();
    });
    const schedule = (): void => {
      if (!this.autoplay || !this.hasNext) return;
      let left = AUTOPLAY_DELAY_S;
      const tick = (): void => {
        if (left <= 0) {
          this.cancelAutoplay();
          this.opts.onNext?.();
          return;
        }
        countdown.textContent = `in ${left} s`;
        left -= 1;
        this.autoplayTimer = window.setTimeout(tick, 1000);
      };
      tick();
    };
    const actions: OverlayAction[] = [{ label: "Replay again (R)", primary: !this.hasNext, run: () => this.restart() }];
    if (this.hasNext) actions.push({ label: "Next episode (N)", primary: true, run: () => this.opts.onNext?.() });
    this.renderOverlay(
      {
        title: `Episode over at ${fmtMmSs(this.last.time)}`,
        badge: outcome ? { kind: outcome, text: outcome } : undefined,
        actions,
      },
      "end",
      h("label", { class: "check" }, check, "Autoplay next", countdown),
    );
    schedule();
  }

  private cancelAutoplay(): void {
    window.clearTimeout(this.autoplayTimer);
    this.autoplayTimer = undefined;
  }

  /** Esc: closes the end-of-replay panel (not the ones a screen put up, which need a choice). */
  private dismissOverlay(): boolean {
    if (document.fullscreenElement === this.el) return false; // the browser leaves fullscreen
    if (this.overlayKind !== "end") return false;
    this.endDismissed = true;
    this.hideOverlay();
    this.opts.onOverlayClosed?.();
    return true;
  }

  // --- rendering --------------------------------------------------------------------------------

  private buildHud(): void {
    const row = (label: string, cls: string, ...value: HTMLElement[]): HTMLElement =>
      h("div", { class: `hud-row ${cls}` }, h("span", { class: "k", text: label }), h("span", { class: "v" }, ...value));
    this.fpRows = [
      row("Speed", "fp", this.hudSpeed),
      row("Seen", "fp", this.hudSeen),
      row("Heading", "fp", this.hudHeading),
      this.hudNoise,
    ];
    this.hud.append(
      this.hudOutcome,
      row("Time", "", this.hudTime, this.hudTick),
      row("Hunger", "hunger", this.hudMeter, this.hudHunger),
      row("Carried", "", this.hudCarried),
      row("Zombies", "", this.hudZombies),
      row("Nearest", "", this.hudNearest),
      row("Food", "", this.hudFood),
      ...this.fpRows,
    );
  }

  private fillSpeeds(current: number | null): void {
    const values = [...SPEEDS];
    // A live match can run at speeds the list does not have (0 is "as fast as possible").
    if (current !== null && !values.includes(current)) values.push(current);
    const want = String(current ?? this.speedPref);
    if (this.speedSel.options.length === values.length && this.speedSel.value === want) return;
    this.speedSel.replaceChildren(...values.map((v) => new Option(v > 0 ? `${v}x` : "max", String(v))));
    this.speedSel.value = want;
  }

  private render(): void {
    const s = this.last;
    const init = this.init;
    const replay = this.opts.mode === "replay";
    const live3d = this.viewMode === "3d";
    const first = live3d && this.camera === "first";
    this.cameraSeg.el.hidden = !live3d;
    this.xrayBtn.hidden = !first;
    for (const el of this.fpRows) el.hidden = !first;

    const ready = s !== null && init !== null;
    // A screen's overlay (the live match is over) leaves nothing to play or pause.
    const over = this.overlayKind === "custom";
    this.playBtn.disabled = !ready || over;
    this.speedSel.disabled = !ready || over;
    if (this.stepBack) this.stepBack.disabled = !ready || s.tick <= 0;
    if (this.stepFwd) this.stepFwd.disabled = !ready || this.ended;
    this.hud.classList.toggle("idle", !ready);
    if (!ready) {
      this.setPlayIcon(true, "Play (Space)");
      this.timeNow.textContent = "00:00";
      this.timeTotal.textContent = "00:00";
      this.hudOutcome.hidden = true;
      for (const el of [this.hudTime, this.hudTick, this.hudHunger, this.hudCarried, this.hudZombies, this.hudNearest, this.hudFood]) {
        el.textContent = "";
      }
      (this.hudMeter.firstElementChild as HTMLElement).style.width = "0";
      return;
    }

    const paused = s.paused || over || (replay && this.ended);
    this.setPlayIcon(paused, replay && this.ended ? "Replay again (Space)" : paused ? "Play (Space)" : "Pause (Space)");
    this.timeNow.textContent = fmtMmSs(s.time);
    if (replay) this.timeTotal.textContent = fmtMmSs(this.total() * init.decision_dt);
    this.scrub?.setTick(s.tick);
    this.fillSpeeds(s.speed);

    // HUD
    const outcome = outcomeName(s.outcome);
    this.hudOutcome.hidden = outcome === null;
    if (outcome && this.hudOutcome.dataset.outcome !== outcome) {
      this.hudOutcome.replaceChildren(badge(outcome, outcome));
    }
    this.hudOutcome.dataset.outcome = outcome ?? "";
    this.hudTime.textContent = fmtMmSs(s.time);
    this.hudTick.textContent = ` tick ${s.tick}`;
    const interval = init.config.human.hunger_interval_s;
    (this.hudMeter.firstElementChild as HTMLElement).style.width = `${Math.max(0, Math.min(1, s.human.hunger / interval)) * 100}%`;
    this.hudMeter.classList.toggle("low", s.human.hunger < LOW_HUNGER_S);
    this.hudHunger.textContent = `${s.human.hunger.toFixed(0)} s`;
    this.hudCarried.textContent = String(s.human.carried);
    this.hudZombies.textContent = String(s.zombies.length);
    const nearest = nearestZombie(s.human, s.zombies);
    this.hudNearest.textContent = Number.isFinite(nearest) ? `${nearest.toFixed(1)} m` : "–";
    this.hudFood.textContent = String(s.food.length);
    if (first) {
      this.hudSpeed.textContent = `${Math.round(carrySpeed(s.human.carried) * 100)}%`;
      this.hudSeen.textContent = `${s.seen_zombies?.length ?? 0} zombies, ${s.seen_food?.length ?? 0} food`;
      this.hudHeading.textContent = compass(headingYaw(s.human.hx, s.human.hy, 0));
      // The human's own noise (pickup, door) flashes; walking is constant and not shown.
      const loud = s.events.filter(([kind]) => kind > 0);
      if (loud.length > 0) {
        const [kind, , , radius] = loud[loud.length - 1];
        const g = glyph("ring");
        g.classList.add(kind === 1 ? "noise-food" : "noise-door");
        this.hudNoise.replaceChildren(g, `${kind === 1 ? "pickup" : "door"} noise · ${radius.toFixed(0)} m`);
        this.noiseAt = performance.now();
      } else if (performance.now() - this.noiseAt > NOISE_FLASH_MS) {
        this.hudNoise.replaceChildren();
      }
    }
  }

  private playIcon: "play" | "pause" | null = null;

  private setPlayIcon(paused: boolean, label: string): void {
    const icon = paused ? "play" : "pause";
    if (this.playIcon !== icon) {
      this.playIcon = icon;
      this.playBtn.replaceChildren(glyph(icon));
    }
    if (this.playBtn.title !== label) {
      this.playBtn.title = label;
      this.playBtn.setAttribute("aria-label", label);
    }
  }

  // --- keyboard ---------------------------------------------------------------------------------

  private keys(): KeyBinding[] {
    const replay = this.opts.mode === "replay";
    const group = "Player";
    /** Runs `fn` when a stream is showing; otherwise the key is not ours. */
    const when = (fn: () => void | boolean) => (): void | boolean => (this.last ? fn() : false);
    const seekKey = (fn: () => void) => (ev: KeyboardEvent): void | boolean =>
      this.last && !onControl(ev, ["INPUT"]) ? fn() : false;
    const list: KeyBinding[] = [
      {
        keys: "Space",
        label: "Play or pause",
        group,
        run: (ev) => (this.last && !onControl(ev, ["BUTTON", "A", "SUMMARY", "INPUT"]) ? this.togglePlay() : false),
      },
      { keys: "[", label: "Slower", group, run: when(() => this.setSpeed(stepSpeed(this.last?.speed ?? 1, -1))) },
      { keys: "]", label: "Faster", group, run: when(() => this.setSpeed(stepSpeed(this.last?.speed ?? 1, 1))) },
      { keys: "v", label: "2D or 3D view", group, run: when(() => void this.setView(this.viewMode === "2d" ? "3d" : "2d")) },
      {
        keys: "c",
        label: "Cycle the 3D camera",
        group,
        run: when(() => {
          if (this.viewMode !== "3d") return false;
          this.setCamera(CAMERA_MODES[(CAMERA_MODES.indexOf(this.camera) + 1) % CAMERA_MODES.length]);
        }),
      },
      {
        keys: "x",
        label: "X-ray (first person)",
        group,
        run: when(() => {
          if (this.viewMode !== "3d" || this.camera !== "first") return false;
          this.setXray(!this.xray);
        }),
      },
      { keys: "f", label: "Fullscreen", group, run: when(() => this.toggleFullscreen()) },
      { keys: "Escape", label: "Close the end-of-replay panel", group, run: () => this.dismissOverlay() },
    ];
    if (replay) {
      list.push(
        { keys: "ArrowLeft", label: "Back 5 s", group, run: seekKey(() => this.jump(-5)) },
        { keys: "ArrowRight", label: "Forward 5 s", group, run: seekKey(() => this.jump(5)) },
        { keys: "Shift+ArrowLeft", label: "Back one decision", group, run: seekKey(() => this.step(-1)) },
        { keys: "Shift+ArrowRight", label: "Forward one decision", group, run: seekKey(() => this.step(1)) },
        { keys: "Home", label: "Go to the start", group, run: seekKey(() => this.send({ cmd: "seek", tick: 0 })) },
        { keys: "End", label: "Go to the end", group, run: seekKey(() => this.send({ cmd: "seek", tick: this.total() })) },
        { keys: "r", label: "Restart the replay", group, run: when(() => this.restart()) },
      );
    }
    return list;
  }
}
