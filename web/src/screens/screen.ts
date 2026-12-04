// The contract every screen module follows. `main.ts` mounts one screen at a time into the
// `<main id="screen">` element and keeps it while only the query (or, for the players, the
// selected replay / match) changes.

import type { Route } from "../router";

export interface Screen {
  /** The route changed but still belongs to this screen (same run and tab): apply it. */
  update?(route: Route): void;
  /** Remove listeners, timers, subscriptions and plots; the element is emptied afterwards. */
  unmount(): void;
}

export interface ScreenModule {
  mount(el: HTMLElement, route: Route): Screen;
}

export type RunRoute = Extract<Route, { name: "run" }>;
