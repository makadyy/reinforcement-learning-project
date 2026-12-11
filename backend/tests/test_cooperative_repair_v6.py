from __future__ import annotations

import json

import numpy as np

from app.environment.env import ACTIONS, MOVES, Obstacle, WarehouseEnv
from app.training import experiments


def _place_robots(env, first=(5, 6), second=(7, 6)):
    env.robots["robot_1"].pos = first
    env.robots["robot_2"].pos = second
    env.obstacles = []
    env.events = []


def test_active_robot_occupied_cell_is_removed_from_action_mask():
    env = WarehouseEnv(2, "easy", shaping=False)
    env.reset(seed=701)
    _place_robots(env, first=(5, 6), second=(6, 6))

    assert env.valid_actions("robot_1")[3] is False  # RIGHT enters robot_2's cell
    assert env.valid_actions("robot_2")[2] is False  # LEFT enters robot_1's cell

    result = env.step({"robot_1": 3, "robot_2": 2})
    assert all(env.robots[rid].status == "active" for rid in env.robot_ids)
    assert env.robots["robot_1"].pos == (5, 6)
    assert env.robots["robot_2"].pos == (6, 6)


def test_two_robots_contending_for_same_empty_cell_are_serialized_without_crash():
    env = WarehouseEnv(2, "easy", shaping=False)
    env.reset(seed=702)
    _place_robots(env)

    env.step({"robot_1": 3, "robot_2": 2})  # both request (6, 6)

    one, two = env.robots["robot_1"], env.robots["robot_2"]
    assert one.status == two.status == "active"
    assert one.pos != two.pos
    assert sum((one.pos == (6, 6), two.pos == (6, 6))) == 1
    assert one.yielded_moves + two.yielded_moves == 1
    assert any(event["type"] == "robot_yield" for event in env.tick_events)


def test_predicted_forklift_destination_is_removed_from_robot_action_mask():
    env = WarehouseEnv(2, "easy", shaping=False)
    env.reset(seed=703)
    _place_robots(env, first=(5, 6), second=(14, 15))
    forklift = Obstacle("TEST_FORKLIFT", [(7, 6), (6, 6)], 0, 1, (7, 6), (6, 6))
    forklift._next_idx = 1
    env.obstacles = [forklift]

    assert env.valid_actions("robot_1")[3] is False
    env.step({"robot_1": 3, "robot_2": 4})

    robot = env.robots["robot_1"]
    assert robot.status == "active"
    assert robot.pos == (5, 6)
    assert robot.collisions == 0
    assert robot.invalid_actions == 1


def test_forklift_yields_when_its_next_cell_is_occupied_by_a_stationary_robot():
    env = WarehouseEnv(2, "easy", shaping=False)
    env.reset(seed=705)
    _place_robots(env, first=(5, 6), second=(14, 15))
    forklift = Obstacle("TEST_FORKLIFT", [(5, 6), (6, 6)], 1, 1, (6, 6), (5, 6))
    forklift._next_idx = 0
    env.obstacles = [forklift]

    env.step({"robot_1": 4, "robot_2": 4})

    assert env.robots["robot_1"].status == "active"
    assert env.robots["robot_1"].pos == (5, 6)
    assert env.robots["robot_1"].collisions == 0
    assert forklift.pos == (6, 6)


def test_action_mask_uses_forklift_yield_destination_when_teammate_blocks_its_plan():
    env = WarehouseEnv(2, "easy", shaping=False)
    env.reset(seed=707)
    _place_robots(env, first=(6, 6), second=(5, 5))
    forklift = Obstacle("TEST_FORKLIFT", [(5, 5), (5, 6)], 1, 1, (5, 6), (5, 5))
    forklift._next_idx = 0
    env.obstacles = [forklift]

    assert env.valid_actions("robot_1")[2] is False
    env.step({"robot_1": 2, "robot_2": 4})

    assert env.robots["robot_1"].status == "active"
    assert env.robots["robot_1"].pos == (6, 6)
    assert forklift.pos == (5, 6)
    assert all(robot.collisions == 0 for robot in env.robots.values())


def test_low_battery_action_mask_forces_progress_toward_selected_charger():
    from app.environment.layout import CHARGERS, STATIC_DIST

    env = WarehouseEnv(2, "easy", shaping=False)
    env.reset(seed=706)
    _place_robots(env, first=(3, 0), second=(14, 15))
    robot = env.robots["robot_1"]
    robot.battery = 15.0
    charger = env.navigation_target_cell(robot)
    assert charger in CHARGERS
    assert charger != env.target_cell(robot)
    mask = env.valid_actions("robot_1")
    legal_moves = [action for action in MOVES if mask[action]]
    assert legal_moves
    # Engineering change (docs/engineering/OMNISTOCK_FINAL_ENGINEERING_REPORT.md):
    # the mask enforces energy *feasibility*, not strict monotone progress.
    # Strict progress froze robots head-on with a forklift in 1-wide aisles.
    # Invariant 1: at least one legal move makes progress toward the charger.
    assert any(STATIC_DIST[charger][(robot.pos[0] + MOVES[a][0], robot.pos[1] + MOVES[a][1])]
               < STATIC_DIST[charger][robot.pos] for a in legal_moves)
    # Invariant 2: every legal move keeps the charger reachable on the battery
    # left after paying for that move.
    for a in legal_moves:
        cell = (robot.pos[0] + MOVES[a][0], robot.pos[1] + MOVES[a][1])
        assert STATIC_DIST[charger][cell] * 2 <= robot.battery - 2


def test_experiment_training_uses_two_isolated_q_tables():
    agent, rows, curve = experiments.train_agent("q_learning", episodes=2, seed=704, curriculum=False)
    one = agent.policy_for("robot_1")
    two = agent.policy_for("robot_2")
    assert one is not two
    assert one.Q is not two.Q
    assert len(rows) == 2
    assert "robot_success_by_id" in rows[-1]
    assert curve and "q_table_size_by_robot" in curve[-1]


def test_paired_experiment_checkpoint_loader_rejects_missing_robot_policy(tmp_path, monkeypatch):
    from app.algorithms.agents import QLearning, RobotPolicySet

    monkeypatch.setattr(experiments, "CKPT", str(tmp_path))
    pair = RobotPolicySet({"robot_1": QLearning(seed=1), "robot_2": QLearning(seed=2)})
    pair.save(str(tmp_path / "q_learning.npz"), {"seed": 9})
    loaded = experiments.load_policy("q_learning")
    assert set(loaded.policies) == {"robot_1", "robot_2"}
    (tmp_path / "q_learning_robot_2.npz").unlink()
    try:
        experiments.load_policy("q_learning")
    except FileNotFoundError as exc:
        assert "robot_2" in str(exc)
    else:
        raise AssertionError("loader accepted an incomplete robot policy pair")


def test_report_store_prunes_only_reports_beyond_retention_limit(tmp_path):
    from app.services.reporting import ReportStore

    store = ReportStore(tmp_path, keep=30)
    ids = []
    for episode in range(1, 34):
        report = store.persist({"episode": episode, "success": False, "robots": []})
        ids.append(report["report_id"])
    assert len(list(tmp_path.glob("episode_*.json"))) == 30
    assert store.get(ids[-1]) is not None
    assert store.get(ids[0]) is None


def test_two_robot_coordination_stress_has_no_robot_robot_terminal_collisions():
    from app.environment.layout import STATIC_DIST

    def greedy_route_action(env, robot_id):
        robot = env.robots[robot_id]
        target = env.navigation_target_cell(robot)
        if target is None:
            return 4  # WAIT
        if env.should_charge_here(robot):
            return 5  # CHARGE
        if robot.pos == env.target_cell(robot):
            return 7 if robot.carrying else 6  # DELIVER / PICKUP
        mask = env.valid_actions(robot_id)
        choices = []
        for action, (dx, dy) in MOVES.items():
            if mask[action]:
                next_cell = (robot.pos[0] + dx, robot.pos[1] + dy)
                choices.append((STATIC_DIST[target].get(next_cell, 10**6), action))
        return min(choices)[1] if choices else 4

    for seed in range(20):
        env = WarehouseEnv(2, "easy", shaping=True)
        env.reset(seed=8000 + seed)
        env.obstacles = []
        env.events = []
        while not env.done() and env.step_count < env.cfg["max_steps"]:
            actions = {rid: greedy_route_action(env, rid) for rid in env.active_ids()}
            env.step(actions)
        assert all(robot.collisions == 0 for robot in env.robots.values())
        assert env.robots["robot_1"].pos != env.robots["robot_2"].pos


def test_episode_recorder_report_contains_robot_failure_and_battery_trajectory(tmp_path):
    from app.services.reporting import EpisodeRecorder, ReportStore

    env = WarehouseEnv(2, "easy", shaping=False)
    env.reset(seed=8050)
    config = {"agent": "sarsa", "online_learning": False, "adaptive_difficulty": False}
    recorder = EpisodeRecorder(1, config, env.snapshot(), env.tick_events)
    robot = env.robots["robot_2"]
    robot.status = "timeout"
    robot.failure_reason = "episode_step_limit_reached"
    robot.failure_step = 220
    robot.failure_position = robot.pos
    robot.battery = 27.0
    snapshot = env.snapshot()
    recorder.observe(snapshot, {"robot_1": "WAIT", "robot_2": "WAIT"}, [])
    report = recorder.finish(env, snapshot, False)
    saved = ReportStore(tmp_path, keep=30).persist(report)

    second = saved["robots"][1]
    assert second["failure_reason"] == "episode_step_limit_reached"
    assert second["failure_step"] == 220
    assert second["battery_end"] == 27.0
    assert len(second["trajectory"]) >= 2


def test_online_vs_fixed_experiment_saves_child_pair_and_robot_metrics(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from app.algorithms.agents import QLearning, RobotPolicySet

    ckpt_dir = tmp_path / "checkpoints"
    result_dir = tmp_path / "results"
    exp_ckpt_dir = ckpt_dir / "experiments"
    ckpt_dir.mkdir(parents=True)
    monkeypatch.setattr(experiments, "CKPT", str(ckpt_dir))
    monkeypatch.setattr(experiments, "RESULTS", str(result_dir))
    monkeypatch.setattr(experiments, "EXPERIMENT_ROOT", result_dir / "experiments")
    monkeypatch.setattr(experiments, "EXPERIMENT_CHECKPOINTS", exp_ckpt_dir)
    parent = RobotPolicySet({"robot_1": QLearning(seed=11), "robot_2": QLearning(seed=12)})
    parent.policy_for("robot_1").Q[1] = np.ones(8, dtype=np.float32)
    parent.policy_for("robot_2").Q[2] = np.ones(8, dtype=np.float32)
    parent.save(str(ckpt_dir / "q_learning.npz"), {"episodes": 200})

    args = SimpleNamespace(policy="q_learning", difficulty="easy", adapt_episodes=1,
                           eval_episodes=1, epsilon=0.02, train_seed=8100, eval_seed=8200)
    experiments.cmd_online_vs_fixed(args)

    child_files = list((exp_ckpt_dir / "online_vs_fixed").glob("*_robot_*.npz"))
    assert len(child_files) == 2
    child_metadata = [json.loads(path.with_suffix(".json").read_text(encoding="utf-8")) for path in child_files]
    assert all(meta["lineage_type"] == "online_experiment_child" for meta in child_metadata)
    assert all("parent_sha256_by_robot" in meta for meta in child_metadata)
    result_files = list((result_dir / "experiments" / "online_vs_fixed").glob("*.json"))
    payload = json.loads(result_files[0].read_text(encoding="utf-8"))
    assert "per_robot_success" in payload["fixed_summary"]
    assert "outcomes_by_robot" in payload["online_summary"]


def test_experiment_policy_loader_rejects_mismatched_pair_metadata(tmp_path, monkeypatch):
    from app.algorithms.agents import QLearning, RobotPolicySet

    monkeypatch.setattr(experiments, "CKPT", tmp_path)
    RobotPolicySet({"robot_1": QLearning(seed=41), "robot_2": QLearning(seed=42)}).save(
        str(tmp_path / "q_learning.npz"), {"seed": 55, "episodes": 120}
    )
    meta_path = tmp_path / "q_learning_robot_2.json"
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    metadata["seed"] = 56
    meta_path.write_text(json.dumps(metadata), encoding="utf-8")

    try:
        experiments.load_policy("q_learning")
    except ValueError as exc:
        assert "inconsistent seed/episode" in str(exc)
    else:
        raise AssertionError("experiment loader accepted a mismatched policy pair")
