"""Regression coverage for the restored 16x16 forklift visual contract."""
from app.environment.env import DIFFICULTY, WarehouseEnv


def test_forklift_count_matches_the_pre_16x16_difficulty_contract():
    assert DIFFICULTY["easy"]["moving_obstacles"] == 1
    assert DIFFICULTY["medium"]["moving_obstacles"] == 2
    assert DIFFICULTY["hard"]["moving_obstacles"] == 3
    for difficulty, expected in (("easy", 1), ("medium", 2), ("hard", 3)):
        env = WarehouseEnv(num_robots=2, difficulty=difficulty, shaping=False)
        env.reset(seed=20261208)
        assert len(env.obstacles) == expected


def test_forklift_patrol_reverses_at_both_route_ends():
    class NeverPause:
        def random(self):
            return 1.0

    env = WarehouseEnv(num_robots=2, difficulty="hard", shaping=False)
    env.reset(seed=20261209)
    env.rng["obstacles"] = NeverPause()
    env.cfg["obstacle_pause_prob"] = 0.0
    env.cfg["obstacle_move_period"] = 1
    obstacle = env.obstacles[0]
    obstacle.idx = len(obstacle.route) - 1
    obstacle.pos = obstacle.route[-1]
    obstacle.next = obstacle.pos
    obstacle.direction = 1
    env._plan_obstacles()
    assert obstacle.direction == -1
    assert obstacle.next == obstacle.route[-2]
    env._advance_obstacles()
    assert obstacle.idx == len(obstacle.route) - 2

    obstacle.idx = 0
    obstacle.pos = obstacle.route[0]
    obstacle.next = obstacle.pos
    obstacle.direction = -1
    env._plan_obstacles()
    assert obstacle.direction == 1
    assert obstacle.next == obstacle.route[1]


def test_forklift_cargo_cycle_is_visual_only_and_does_not_change_robot_state():
    env = WarehouseEnv(num_robots=2, difficulty="easy", shaping=False)
    env.reset(seed=20261210)
    obstacle = env.obstacles[0]
    obstacle.direction = 1
    obstacle.idx = obstacle.cargo_pickup_idx
    obstacle.pos = obstacle.route[obstacle.idx]
    obstacle.next = obstacle.pos  # isolate the cargo presentation from movement
    before = env.observe("robot_1")
    obstacle.cargo_state = "loading"
    env._advance_obstacles()
    assert obstacle.cargo_state == "loaded"
    # Cargo is UI-only: it is not added to the RL state encoder.
    assert env.observe("robot_1") == before


def test_snapshot_exposes_forklift_cargo_state_for_rendering_only():
    env = WarehouseEnv(num_robots=2, difficulty="easy", shaping=False)
    env.reset(seed=20261211)
    snap = env.snapshot()
    assert len(snap["obstacles"]) == 1
    assert snap["obstacles"][0]["cargo_state"] in {"empty", "loading", "loaded", "unloading"}
