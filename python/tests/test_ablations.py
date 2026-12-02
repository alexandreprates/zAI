import numpy as np
import zai_sim

from arena.ablations import INTERACT_CLOSE_DOOR, MixedTeam, NoDoors, difference, rates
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
