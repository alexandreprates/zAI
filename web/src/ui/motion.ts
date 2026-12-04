// The user's reduced-motion preference: static noise rings and no fear tremble in the map
// views (CSS animations are switched off in `styles/components.css`).

const query = typeof matchMedia === "function" ? matchMedia("(prefers-reduced-motion: reduce)") : null;

/** Whether `prefers-reduced-motion: reduce` is set right now. */
export function reducedMotion(): boolean {
  return query?.matches ?? false;
}
