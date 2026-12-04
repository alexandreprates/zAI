import { describe, expect, it } from "vitest";

import { countEpisodes, exactSeeds, episodeIndex, episodeKind, episodeLabel, episodeName, episodeZombies, outcomeName, pairEpisodes, splitReplays } from "./episodes";

const r = (id: string, match_id = "league-m6-stage1-seed1", episode = 0) => ({ id, match_id, episode });

const TRAIN = r("league-m6-stage1-seed1-it002450-e1", undefined, 2450);
const DOOR = r("league-m6-stage1-seed1-door-h0014-z0013-z8-100");
const DOOR_SCR = r("league-m6-stage1-seed1-door-h0014-zombie-scr-z8-29");
const FLAG = r("league-s1-zlr-exp1-flag-z8-77", "league-s1-zlr-exp1");
const LIVE = r("m42-ep3", "m42", 3);

describe("episode classification", () => {
  it("tells the kinds apart by the id", () => {
    expect([TRAIN, DOOR, DOOR_SCR, FLAG, LIVE].map(episodeKind)).toEqual(["train", "door", "door", "flag", "other"]);
  });

  it("handles run ids the arena truncated in the prefix", () => {
    const cut = r("a-very-long-league-run-id-th-door-h0001-z0002-z12-7", "a-very-long-league-run-id-that-goes-on");
    expect(episodeKind(cut)).toBe("door");
    expect(episodeName(cut)).toBe("door-h0001-z0002-z12-7");
  });

  it("extracts the episode index and zombie count", () => {
    expect(episodeIndex(TRAIN.id)).toBe(1);
    expect(episodeIndex(DOOR.id)).toBeNull();
    expect(episodeZombies(DOOR.id)).toBe(8);
    expect(episodeZombies(FLAG.id)).toBe(8);
    expect(episodeZombies(TRAIN.id)).toBeNull();
  });

  it("labels episodes", () => {
    expect(episodeLabel(TRAIN)).toBe("it 2450 #1");
    expect(episodeLabel(FLAG)).toBe("flag-z8-77");
    expect(episodeName(LIVE)).toBe("ep3");
  });

  it("reads truncated as survived", () => {
    expect(outcomeName("truncated")).toBe("survived");
    expect(outcomeName("caught")).toBe("caught");
    expect(outcomeName("starved")).toBe("starved");
    expect(outcomeName("running")).toBeNull();
  });

  it("counts by kind", () => {
    expect(countEpisodes([TRAIN, TRAIN, DOOR, FLAG, LIVE])).toEqual({ total: 5, train: 2, door: 1, flag: 1, other: 1 });
  });

  it("finds the door episodes of a cross-play pair", () => {
    const all = [TRAIN, DOOR, DOOR_SCR, FLAG];
    expect(pairEpisodes(all, "h0014", "z0013")).toEqual([DOOR]);
    expect(pairEpisodes(all, "h0014", "zombie-scripted")).toEqual([DOOR_SCR]);
    expect(pairEpisodes(all, "h0014", "z0001")).toEqual([]);
  });

  it("splits run episodes from standalone replays", () => {
    const { byRun, standalone } = splitReplays([TRAIN, DOOR, FLAG, LIVE], new Set(["league-m6-stage1-seed1", "league-s1-zlr-exp1"]));
    expect(byRun.get("league-m6-stage1-seed1")).toEqual([TRAIN, DOOR]);
    expect(byRun.get("league-s1-zlr-exp1")).toEqual([FLAG]);
    expect(standalone).toEqual([LIVE]);
  });
});

describe("exact seeds", () => {
  it("reads 64-bit seeds from the raw list without rounding", () => {
    const json = JSON.stringify([
      { id: "a-e0", match_id: "a", episode: 0, created_at: 1, seed: 7, human: "policy" },
      { id: "b-e1", match_id: "b", episode: 1, created_at: 2, seed: 0, human: "scripted" },
    ]).replace('"seed":0', '"seed":6441788926566659463');
    const seeds = exactSeeds(json);
    expect(seeds.get("a-e0")).toBe("7");
    expect(seeds.get("b-e1")).toBe("6441788926566659463");
    expect(seeds.size).toBe(2);
  });
});
