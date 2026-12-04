import { Application, Container, Graphics } from "pixi.js";

import { fearLevel } from "./fear";
import type { InitFrame, SnapshotFrame } from "./types";
import { reducedMotion } from "./ui/motion";

// "Night field station" map: moss ink ground, bone walls, human blue, zombie lime; an open
// door is passable and so recessive, a closed one orange. Noise rings: walk, pickup, door.
const COLORS = {
  background: 0x0d1110,
  ground: 0x151a19,
  grid: 0x1f2624,
  border: 0x3d4844,
  wall: 0xcfc9b8,
  doorOpen: 0x4a5651,
  doorClosed: 0xe08a4f,
  food: 0xe8c547,
  fear: 0xffffff,
  humanScared: 0xffd83a,
  human: 0x5b9df0,
  vision: 0x5b9df0,
  zombie: 0xa6c93a,
  noise: [0x868d82, 0xe8c547, 0xe08a4f],
};

/** Spacing of the ground grid, in metres. */
const GRID_M = 10;

interface Ring {
  x: number;
  y: number;
  radius: number;
  kind: number;
  born: number;
}

const RING_MS = 900;
/** Reduced motion: rings are drawn at their full radius for this long, without expanding. */
const STATIC_RING_MS = 500;

/** Top-down renderer with interpolation between decision-step snapshots. */
export class TopDown {
  private app = new Application();
  private world = new Container();
  private mapLayer = new Graphics();
  private foodLayer = new Graphics();
  private ringLayer = new Graphics();
  private visionLayer = new Graphics();
  /** Noise rings and the vision cone reach past the map: they are clipped to it. */
  private clipped = new Container();
  private clip = new Graphics();
  private entityLayer = new Graphics();
  private observer: ResizeObserver | null = null;
  private init: InitFrame | null = null;
  private prev: SnapshotFrame | null = null;
  private curr: SnapshotFrame | null = null;
  private currAt = 0;
  private lastDoors = -1;
  private rings: Ring[] = [];
  private scale = 1;
  private ready = false;
  private destroyed = false;

  async mount(el: HTMLElement): Promise<void> {
    await this.app.init({ resizeTo: el, background: COLORS.background, antialias: true });
    if (this.destroyed) {
      this.app.destroy(true, { children: true });
      return;
    }
    this.ready = true;
    el.appendChild(this.app.canvas);
    this.clipped.addChild(this.ringLayer, this.visionLayer);
    this.clipped.mask = this.clip;
    this.world.addChild(this.mapLayer, this.foodLayer, this.clip, this.clipped, this.entityLayer);
    this.app.stage.addChild(this.world);
    // Pixi follows window resizes only; the stage also changes size with the page layout.
    this.observer = new ResizeObserver(() => {
      if (this.ready && el.clientWidth > 0 && el.clientHeight > 0) this.app.resize();
    });
    this.observer.observe(el);
    this.app.renderer.on("resize", () => this.layout());
    this.app.ticker.add(() => this.draw());
  }

  /** Starts or stops drawing (the hidden view does not draw); resizes on show, since the
   * container had no size while hidden. */
  setActive(active: boolean): void {
    if (!this.ready) return;
    if (active) {
      this.app.resize();
      this.app.ticker.start();
    } else {
      this.app.ticker.stop();
    }
  }

  /** Releases the WebGL context and removes the canvas (also when `mount` is still pending). */
  destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    this.observer?.disconnect();
    if (this.ready) this.app.destroy(true, { children: true });
    this.ready = false;
  }

  /** Forgets the current match, leaving an empty stage. */
  clear(): void {
    this.init = this.prev = this.curr = null;
    this.rings = [];
    if (!this.ready) return;
    for (const g of [this.mapLayer, this.foodLayer, this.ringLayer, this.visionLayer, this.entityLayer]) g.clear();
  }

  setInit(frame: InitFrame): void {
    this.init = frame;
    this.prev = this.curr = null;
    this.lastDoors = -1;
    this.rings = [];
    this.layout();
  }

  pushSnapshot(frame: SnapshotFrame): void {
    const now = performance.now();
    // A jump backwards (seek, new episode) must not interpolate across it.
    const continuous = this.curr !== null && frame.tick === this.curr.tick + 1;
    this.prev = continuous ? this.curr : frame;
    this.curr = frame;
    this.currAt = now;
    for (const [kind, x, y, radius] of frame.events) this.rings.push({ kind, x, y, radius, born: now });
    if (frame.doors !== this.lastDoors) {
      this.lastDoors = frame.doors;
      this.drawMap();
    }
    this.drawFood();
  }

  private layout(): void {
    if (!this.init || !this.ready) return;
    const { width, height } = this.app.screen;
    const size = this.init.map_size;
    this.scale = (Math.min(width, height) * 0.94) / size;
    this.world.position.set((width - size * this.scale) / 2, (height - size * this.scale) / 2);
    this.drawMap();
    this.drawFood();
  }

  /** World (y up) to local screen coordinates (y down). */
  private sx(x: number): number {
    return x * this.scale;
  }
  private sy(y: number): number {
    return ((this.init?.map_size ?? 0) - y) * this.scale;
  }

  private drawMap(): void {
    if (!this.ready) return;
    const g = this.mapLayer.clear();
    if (!this.init) return;
    const size = this.init.map_size * this.scale;
    g.rect(0, 0, size, size).fill(COLORS.ground);
    for (let m = GRID_M; m < this.init.map_size; m += GRID_M) {
      const p = Math.round(m * this.scale) + 0.5;
      g.moveTo(p, 0).lineTo(p, size).moveTo(0, p).lineTo(size, p);
    }
    g.stroke({ width: 1, color: COLORS.grid });
    g.rect(0, 0, size, size).stroke({ width: 1, color: COLORS.border });
    this.clip.clear().rect(0, 0, size, size).fill(0xffffff);
    const line = (s: number[], color: number, width: number) =>
      g.moveTo(this.sx(s[0]), this.sy(s[1])).lineTo(this.sx(s[2]), this.sy(s[3])).stroke({ width, color });
    this.init.houses.forEach((h, i) => {
      for (const w of h.walls) line(w, COLORS.wall, Math.max(1.5, 0.35 * this.scale));
      h.doors.forEach((d, k) => {
        const closed = this.lastDoors >= 0 && (this.lastDoors >> (2 * i + k)) & 1;
        const width = Math.max(1.5, 0.5 * this.scale);
        line(d, closed ? COLORS.doorClosed : COLORS.doorOpen, closed ? 1.5 * width : width);
      });
    });
  }

  private drawFood(): void {
    if (!this.ready) return;
    const g = this.foodLayer.clear();
    if (!this.curr) return;
    // Food is drawn smaller and fainter than the agents so a pack of zombies reads at a glance.
    const r = Math.max(1.5, 0.3 * this.scale);
    for (const [x, y] of this.curr.food) g.circle(this.sx(x), this.sy(y), r);
    g.fill({ color: COLORS.food, alpha: 0.75 });
  }

  private draw(): void {
    const g = this.entityLayer.clear();
    const rg = this.ringLayer.clear();
    const vg = this.visionLayer.clear();
    if (!this.init || !this.curr || !this.prev) return;
    const now = performance.now();
    const interval = this.curr.speed > 0 ? (this.init.decision_dt * 1000) / this.curr.speed : 0;
    const t = interval > 0 && !this.curr.paused ? Math.min(1, (now - this.currAt) / interval) : 1;
    const lerp = (a: number, b: number) => a + (b - a) * t;

    // Noise rings expand to their radius and fade; with reduced motion they are static.
    const still = reducedMotion();
    const life = still ? STATIC_RING_MS : RING_MS;
    this.rings = this.rings.filter((r) => now - r.born < life);
    for (const ring of this.rings) {
      const k = (now - ring.born) / life;
      const grow = still ? 1 : Math.min(1, k * 1.5);
      rg.circle(this.sx(ring.x), this.sy(ring.y), ring.radius * this.scale * grow).stroke({
        width: 1.5,
        color: COLORS.noise[ring.kind] ?? COLORS.noise[0],
        alpha: still ? 0.7 : 0.7 * (1 - k),
      });
    }

    // Human with its vision cone.
    const p = this.prev.human;
    const c = this.curr.human;
    const hx = this.sx(lerp(p.x, c.x));
    const hy = this.sy(lerp(p.y, c.y));
    const vr = this.init.config.human.vision_radius_m * this.scale;
    const fov = (this.init.config.human.vision_fov_deg * Math.PI) / 180;
    const heading = Math.atan2(c.hy, c.hx);
    if (fov >= 2 * Math.PI - 1e-3) {
      vg.circle(hx, hy, vr).fill({ color: COLORS.vision, alpha: 0.08 }).stroke({ color: COLORS.vision, width: 1, alpha: 0.35 });
    } else {
      // Screen y is flipped, so world angles are negated.
      vg.moveTo(hx, hy)
        .arc(hx, hy, vr, -heading - fov / 2, -heading + fov / 2)
        .lineTo(hx, hy)
        .fill({ color: COLORS.vision, alpha: 0.08 })
        .stroke({ color: COLORS.vision, width: 1, alpha: 0.35 });
    }
    const er = Math.max(5, this.init.config.entity_radius_m * this.scale * 2);
    // Cosmetic: the human turns yellowish, with an exclamation mark, while a zombie is close
    // (`fear.ts`).
    const over = this.curr.outcome === "caught" || this.curr.outcome === "starved";
    const fear = over ? 0 : fearLevel(c, this.curr.zombies);
    g.circle(hx, hy, er).fill(mix(COLORS.human, COLORS.humanScared, 0.6 * fear));
    if (fear > 0) {
      const top = hy - er - 12;
      g.roundRect(hx - 1.5, top, 3, 7, 1.5).circle(hx, top + 10, 1.6);
      g.fill({ color: COLORS.fear, alpha: 0.35 + 0.65 * fear });
    }

    // Zombies; the ones the human sees get an outline.
    const at = (i: number): [number, number] => {
      const z = this.curr!.zombies[i];
      const pz = this.prev!.zombies[i] ?? z;
      return [this.sx(lerp(pz[0], z[0])), this.sy(lerp(pz[1], z[1]))];
    };
    this.curr.zombies.forEach((_, i) => g.circle(...at(i), er));
    // A ground-coloured ring keeps a pack countable.
    g.fill(COLORS.zombie).stroke({ color: COLORS.ground, width: 1 });
    for (const i of this.curr.seen_zombies ?? []) {
      if (i < this.curr.zombies.length) g.circle(...at(i), er + 2.5);
    }
    g.stroke({ color: COLORS.human, width: 1.5 });
  }
}

/** Linear mix of two 0xRRGGBB colors, `t` in [0, 1]. */
function mix(a: number, b: number, t: number): number {
  const ch = (shift: number) => {
    const x = (a >> shift) & 0xff;
    const y = (b >> shift) & 0xff;
    return Math.round(x + (y - x) * t) << shift;
  };
  return ch(16) | ch(8) | ch(0);
}
