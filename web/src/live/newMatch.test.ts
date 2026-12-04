import { describe, expect, it } from "vitest";

import type { ModelInfo } from "../types";
import { matchRequest } from "./newMatch";

const model = (id: string, side: "human" | "zombie", stage: string, config: Record<string, unknown>): ModelInfo => ({
  id,
  side,
  run_id: id,
  iteration: 1,
  steps: 1,
  stage,
  hidden: 64,
  obs_dim: 10,
  obs_version: 2,
  created_at: 0,
  config,
});

const MODELS = [
  model("h1", "human", "s1", { map_size_m: 100, zombie_count: 12 }),
  model("z1", "zombie", "s0_small", { map_size_m: 75, zombie_count: 9 }),
];

const base = { human: "scripted", zombies: "scripted", stage: "", deterministic: false, autoRestart: true, zombieCount: "", foodCount: "", seed: "" };

describe("new match request", () => {
  it("sends bots on the server default map", () => {
    expect(matchRequest(base, MODELS)).toEqual({ human: "scripted", zombies: "scripted", deterministic: false, auto_restart: true, config: {} });
  });

  it("uses the selected model's stage config, zombies first", () => {
    const body = matchRequest({ ...base, human: "policy:h1", zombies: "policy:z1", stage: "s0_small" }, MODELS);
    expect(body.human).toEqual({ policy: "h1" });
    expect(body.zombies).toEqual({ policy: "z1" });
    expect(body.config).toEqual({ map_size_m: 75, zombie_count: 9 });
  });

  it("falls back to any model of the stage and applies the overrides and seed", () => {
    const body = matchRequest({ ...base, stage: "s1", zombieCount: "16", foodCount: "0", seed: "7", deterministic: true, autoRestart: false }, MODELS);
    expect(body).toEqual({
      human: "scripted",
      zombies: "scripted",
      deterministic: true,
      auto_restart: false,
      config: { map_size_m: 100, zombie_count: 16, food_count: 0 },
      seed: 7,
    });
  });
});
