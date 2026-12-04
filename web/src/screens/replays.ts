// Standalone replays (`#/replays[/{replayId}]?q=&outcome=&door=1&t=`): the replays of live
// matches (`match_id` is not a run id), grouped by match, beside the player (`replayScreen.ts`).

import type { Route } from "../router";
import { mountReplayScreen } from "./replayScreen";
import type { Screen } from "./screen";

export function mount(el: HTMLElement, route: Route): Screen {
  return mountReplayScreen(el, route);
}
