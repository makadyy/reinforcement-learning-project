import numpy as np

from app.environment import guided_encoder as ge
from app.environment.env import WarehouseEnv
from app.training.guided_rl import GuidedExpectedSARSA, make_policies, run_episode


def test_encoder_round_trip_and_bounds():
    assert ge.GUIDED_STATE_SPACE == 8640
    for feats in ([0, 0, 0, 0, 0, 0, 0, 0], [7, 1, 1, 1, 4, 2, 2, 2], [3, 1, 0, 1, 2, 1, 0, 1]):
        assert list(ge.decode(ge.encode(feats))) == feats


def test_policy_chooses_action_not_advisor(tmp_path):
    """The learned policy, not the advisor, picks actions: a Q-table that prefers WAIT
    must make the robot wait even when the advisor proposes a move."""
    env = WarehouseEnv(2, "easy", shaping=False, task_allocation="cost_balanced")
    advisor = ge.RouteAdvisor()
    policies = make_policies(0)
    for p in policies.policies.values():
        p.epsilon = 0.0
        for s in range(ge.GUIDED_STATE_SPACE):
            row = p.row(s)
            row[:] = -1.0
            row[4] = 1.0  # WAIT
    row = run_episode(policies, env, advisor, seed=940000, difficulty="easy", learn=False)
    assert not row["success"]
    assert row["agreement"] < 0.5


def test_checkpoint_round_trip(tmp_path):
    a = GuidedExpectedSARSA(seed=1)
    a.row(5)[2] = 3.0
    path = tmp_path / "expected_sarsa_robot_1.npz"
    a.save(str(path), meta={"training_seed": 1})
    b = GuidedExpectedSARSA(seed=2)
    b.load(str(path))
    assert np.isclose(b.Q[5][2], 3.0)
