from collections import Counter
import math

from app.environment.env import MOVES, WarehouseEnv
from app.environment.layout import DELIVERIES, PICKUPS
from app.environment.routing import forklift_forecast
from app.training.navigation_reference import ReferenceController
from app.training.train import MIXED_DIFFICULTY_PATTERN, mixed_difficulty_for_episode


def _task_pairs(env):
    return sorted((package.pickup, package.delivery)
                  for robot in env.robots.values() for package in robot.queue)


def test_cost_balanced_allocator_preserves_package_set_and_per_robot_count(monkeypatch):
    monkeypatch.setattr(WarehouseEnv, "_ensure_active_targets_unique", lambda self: None)
    random_env = WarehouseEnv(2, "hard", shaping=False, task_allocation="random")
    balanced_env = WarehouseEnv(2, "hard", shaping=False, task_allocation="cost_balanced")
    for seed in (930000, 930001, 930002, 930003, 930004):
        random_env.reset(seed=seed)
        balanced_env.reset(seed=seed)
        assert _task_pairs(balanced_env) == _task_pairs(random_env)
        assert {rid: len(robot.queue) for rid, robot in balanced_env.robots.items()} == {
            rid: len(robot.queue) for rid, robot in random_env.robots.items()
        }
        assert balanced_env.allocation_summary["robot_1"]["estimated_route_time"] > 0
        assert balanced_env.allocation_summary["robot_2"]["estimated_route_time"] > 0


def test_balanced_deadlines_keep_existing_tightness_formula():
    env = WarehouseEnv(2, "medium", shaping=False, task_allocation="cost_balanced")
    env.reset(seed=930000)
    for robot in env.robots.values():
        position = env.robots[robot.id].pos
        elapsed_moves = 0
        for package in robot.queue:
            pickup = PICKUPS[package.pickup]
            delivery = DELIVERIES[package.delivery]
            from app.environment.layout import STATIC_DIST
            elapsed_moves += STATIC_DIST[pickup][position]
            elapsed_moves += STATIC_DIST[delivery][pickup] + 2
            expected_deadline = int(math.ceil(env.cfg["deadline_tightness"] * elapsed_moves)) + 10
            assert package.deadline == expected_deadline
            position = delivery


def test_forklift_forecast_first_tick_matches_environment_yield_resolution():
    env = WarehouseEnv(2, "hard", shaping=False)
    env.reset(seed=930000)
    occupied = {robot.pos for robot in env.robots.values()}
    expected = {obstacle.pos if obstacle.next is None or obstacle.next in occupied else obstacle.next
                for obstacle in env.obstacles}
    forecast, _edges = forklift_forecast(env, 1)
    assert forecast[1] == expected


def test_time_aware_controller_chooses_valid_actions_and_avoids_joint_conflicts():
    env = WarehouseEnv(2, "medium", shaping=False, task_allocation="cost_balanced")
    env.reset(seed=930000)
    controller = ReferenceController("time_aware")
    for _ in range(20):
        if env.done():
            break
        actions = controller.act_all(env)
        for rid, action in actions.items():
            assert env.valid_actions(rid)[action]
        current = {rid: env.robots[rid].pos for rid in actions}
        destinations = {}
        for rid, action in actions.items():
            if action in MOVES:
                dx, dy = MOVES[action]
                destinations[rid] = (current[rid][0] + dx, current[rid][1] + dy)
            else:
                destinations[rid] = current[rid]
        if len(actions) == 2:
            first, second = actions
            assert not (destinations[first] == destinations[second]
                        and destinations[first] != current[first])
            assert not (destinations[first] == current[second]
                        and destinations[second] == current[first]
                        and current[first] != current[second])
        result = env.step(actions)
        assert all(row["outcome"] != "failure_collision" for row in result.values())


def test_mixed_training_pattern_exposes_every_difficulty_and_has_declared_ratio():
    assert len(MIXED_DIFFICULTY_PATTERN) == 10
    assert Counter(mixed_difficulty_for_episode(index) for index in range(10)) == {
        "easy": 4, "medium": 3, "hard": 3
    }
    assert {mixed_difficulty_for_episode(index) for index in range(500)} == {
        "easy", "medium", "hard"
    }
