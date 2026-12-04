// Episodes of a run (`#/runs/{id}/episodes[/{replayId}]?kind=&outcome=&door=1&z=&it=a-b&t=`):
// the run header, the episode browser and the player (`replayScreen.ts`).

import type { Route } from "../router";
import { mountReplayScreen } from "./replayScreen";
import type { Screen } from "./screen";

export function mount(el: HTMLElement, route: Route): Screen {
  return mountReplayScreen(el, route);
}
