import numpy as np
import zai_sim

from arena.ablations import INTERACT_CLOSE_DOOR, MixedTeam, NoDoors, difference, rates
from zai_env.config import config_dir, load_config
from zai_env.vec import OUTCOME_CAUGHT, OUTCOME_STARVED, OUTCOME_TRUNCATED


class Recorder:
    def __init__(self, value=0):
        self.value, self.masks, self.resets = value, [], 0

    def act(self, obs, mask=None):
        self.masks.append(mask)
        shape = (obs.shape[0], 2) if mask is not None else obs.shape[:2]
        return np.full(shape, self.value, dtype=np.int64)

    def reset(self, ended):
        self.resets += 1


def test_no_doors_masks_only_the_close_action():
    inner = Recorder()
    mask = np.ones((3, zai_sim.MOVE_ACTIONS + zai_sim.INTERACT_ACTIONS), dtype=bool)
    NoDoors(inner).act(np.zeros((3, 4), dtype=np.float32), mask)
    seen = inner.masks[0]
    closed = zai_sim.MOVE_ACTIONS + INTERACT_CLOSE_DOOR
    assert not seen[:, closed].any() and seen.sum() == mask.sum() - 3
    assert mask.all(), "the caller's mask is left alone"


def test_mixed_team_swaps_every_other_zombie():
    learned, scripted = Recorder(1), Recorder(7)
    team = MixedTeam(learned, scripted)
    actions = team.act(np.zeros((2, 5, 3), dtype=np.float32))
    assert actions.tolist() == [[1, 7, 1, 7, 1]] * 2
    team.reset(np.zeros(2, dtype=bool))
    assert learned.resets == 1 and scripted.resets == 1


def test_rates_and_difference():
    r = rates([np.array([OUTCOME_CAUGHT, OUTCOME_TRUNCATED]), np.array([OUTCOME_STARVED] * 2)])
    assert r == {"episodes": 4, "survived": 0.25, "caught": 0.25, "starved": 0.5}
    d = difference(0.6, 0.5, 1000, 1000)
    assert abs(d["value"] - 0.1) < 1e-9 and d["lo"] > 0.05 and d["hi"] < 0.15
    assert difference(0.52, 0.5, 100, 100)["lo"] < 0, "two points on 100 episodes is noise"


def test_training_env_can_mask_the_close_door_action():
    from zai_rl.bots import ScriptedZombies
    from zai_rl.envs import CLOSE_DOOR_ACTION, HumanTrainingEnv

    cfg = load_config(config_dir() / "s0_small.yaml", env_overrides=False)

    def zombies(c, e, k, s):
        return ScriptedZombies(c, e, k, seed=s)

    masked = HumanTrainingEnv(cfg, [2], 4, zombies, seed=3, mask_close_door=True)
    batch = masked.reset()
    assert not batch.mask[:, CLOSE_DOOR_ACTION].any() and batch.mask.any()
    step = masked.step(np.zeros((4, 2), dtype=np.int64))
    assert not step.next.mask[:, CLOSE_DOOR_ACTION].any()
    assert CLOSE_DOOR_ACTION == zai_sim.MOVE_ACTIONS + INTERACT_CLOSE_DOOR


def test_probes_use_the_settings_of_the_current_stage():
    from arena.probe import stage_settings

    config = {
        "env_config": "a.yaml",
        "zombie_counts": [6, 9, 12],
        "num_envs": 1024,
        "stages": [
            {"name": "a", "env_config": "a.yaml", "zombie_counts": [6, 9, 12], "num_envs": None},
            {"name": "b", "env_config": "b.yaml", "zombie_counts": [8, 12, 16], "num_envs": 768},
        ],
    }
    first = stage_settings({"config": config, "stage_index": 0})
    assert (first["env_config"], first["num_envs"]) == ("a.yaml", 1024)
    second = stage_settings({"config": config, "stage_index": 1})
    assert second["env_config"] == "b.yaml" and second["zombie_counts"] == [8, 12, 16]
    assert second["num_envs"] == 768 and config["env_config"] == "a.yaml"
    assert stage_settings({"config": {"env_config": "c.yaml", "num_envs": 8}})["num_envs"] == 8
