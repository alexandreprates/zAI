/** How scared the human looks (viewer only, the models never see it): pure helpers,
 * unit-tested with vitest (`fear.test.ts`). */

/** Nearest zombie at or inside this distance: full fear. */
export const FEAR_NEAR_M = 5;
/** Nearest zombie at or beyond this distance: no fear. */
export const FEAR_FAR_M = 15;

/** Fear in [0, 1] from the distance to the nearest zombie, whether the human sees it or not
 * (the expression is for the spectator). */
export function fearLevel(
  human: { x: number; y: number },
  zombies: readonly (readonly number[])[],
  near = FEAR_NEAR_M,
  far = FEAR_FAR_M,
): number {
  let nearest = Infinity;
  for (const z of zombies) nearest = Math.min(nearest, Math.hypot(z[0] - human.x, z[1] - human.y));
  if (nearest >= far) return 0;
  if (nearest <= near) return 1;
  return (far - nearest) / (far - near);
}

/** Moves `current` towards `target` at `rate` per second, so the expression eases in and out. */
export function easeFear(current: number, target: number, dtMs: number, rate = 4): number {
  const step = (Math.max(0, dtMs) / 1000) * rate;
  return current + Math.max(-step, Math.min(step, target - current));
}
