import json
from pathlib import Path

import numpy as np
import pytest

from app.algorithms.agents import QLearning, RobotPolicySet, task_terminal
from app.training import train


def test_task_deadline_truncation_is_terminal_for_learning():
    assert task_terminal(terminated=True, truncated=False) is True
    assert task_terminal(terminated=False, truncated=True) is True
    assert task_terminal(terminated=False, truncated=False) is False


def test_episode_updates_use_each_robots_own_terminal_flag():
    class RecordingPolicy:
        algorithm = "expected_sarsa"
        epsilon = 0.0

        def __init__(self):
            self.terminal_updates = []

        def act(self, _state, _mask, _epsilon=None):
            return 0

        def bootstrap(self, _state, _mask, _action):
            return 0.0

        def update(self, _state, _action, _reward, _next_state, terminal,
                   _mask2=None, _action2=None, _bootstrap_value=None):
            self.terminal_updates.append(terminal)

    class FakeEnv:
        robot_ids = ("robot_1", "robot_2")

        def __init__(self):
            self.robots = {}
            self.step_index = 0
            self.step_count = 0

        def reset(self, seed=None, difficulty=None):
            from types import SimpleNamespace
            self.robots = {
                rid: SimpleNamespace(status="active", failure_reason=None,
                                     deliveries=0, total_reward=0.0)
                for rid in self.robot_ids
            }
            self.step_index = 0
            self.step_count = 0
            return {rid: rid for rid in self.robot_ids}

        def active_ids(self):
            return [rid for rid in self.robot_ids if self.robots[rid].status == "active"]

        def valid_actions(self, _rid):
            return [True] * 8

        def done(self):
            return not self.active_ids()

        def step(self, _actions):
            self.step_index += 1
            self.step_count = self.step_index
            if self.step_index == 1:
                self.robots["robot_1"].status = "crashed"
                self.robots["robot_1"].failure_reason = "fixture_failure"
                return {
                    "robot_1": {"obs": "r1-terminal", "reward": 0.0, "shaping": 0.0,
                                 "terminated": True, "truncated": False,
                                 "outcome": "fixture_failure"},
                    "robot_2": {"obs": "r2-live", "reward": 0.0, "shaping": 0.0,
                                 "terminated": False, "truncated": False, "outcome": None},
                }
            self.robots["robot_2"].status = "finished"
            return {
                "robot_2": {"obs": "r2-terminal", "reward": 0.0, "shaping": 0.0,
                             "terminated": True, "truncated": False, "outcome": "success"},
            }

    policies = {rid: RecordingPolicy() for rid in ("robot_1", "robot_2")}

    class FakePolicySet:
        algorithm = "expected_sarsa"

        @staticmethod
        def policy_for(robot_id):
            return policies[robot_id]

    train.run_episode(FakePolicySet(), FakeEnv(), learn=True)

    assert policies["robot_1"].terminal_updates == [True]
    assert policies["robot_2"].terminal_updates == [False, True]


def test_training_episode_seeds_are_outside_full_500_seed_evaluation_suite():
    evaluation_seeds = set(range(900_000, 900_500))
    training_seeds = [train.derive_training_episode_seed(9, episode, evaluation_seeds)
                      for episode in range(500)]
    assert not (set(training_seeds) & evaluation_seeds)
    assert len(training_seeds) == len(set(training_seeds))
    assert training_seeds == [train.derive_training_episode_seed(9, episode, evaluation_seeds)
                              for episode in range(500)]


def test_training_worker_receives_and_avoids_its_complete_evaluation_suite(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "CANDIDATES", str(tmp_path))
    colliding_seed = train.derive_training_episode_seed(123, 0)
    name, curve, _elapsed, _transitions, _candidate_dir = train.train_one(
        ("q_learning", 1, 123, {colliding_seed}, "isolated-run")
    )
    assert name == "q_learning"
    assert curve
    metadata = json.loads((tmp_path / "isolated-run" / "q_learning" / "q_learning_robot_1.json").read_text(encoding="utf-8"))
    assert metadata["episodes"] == 1
    assert metadata["seed"] == 123


def _policy_pair(seed, robot1_row, robot2_row):
    first, second = QLearning(seed=seed), QLearning(seed=seed + 1)
    first.Q[1] = np.full(8, robot1_row, dtype=np.float32)
    second.Q[2] = np.full(8, robot2_row, dtype=np.float32)
    return RobotPolicySet({"robot_1": first, "robot_2": second})


def test_candidate_pair_promotion_rolls_back_exact_bytes_after_mid_pair_failure(tmp_path, monkeypatch):
    checkpoints = tmp_path / "checkpoints"
    candidates = checkpoints / "candidates"
    candidates.mkdir(parents=True)
    monkeypatch.setattr(train, "CKPT", str(checkpoints))
    monkeypatch.setattr(train, "CANDIDATES", str(candidates))

    _policy_pair(1, 10, 20).save(str(checkpoints / "q_learning.npz"), {"seed": 1, "episodes": 10})
    _policy_pair(2, 30, 40).save(str(candidates / "q_learning.npz"), {"seed": 2, "episodes": 20})
    artifacts = [checkpoints / f"q_learning_{rid}{ext}"
                 for rid in ("robot_1", "robot_2") for ext in (".npz", ".json")]
    original_bytes = {path: path.read_bytes() for path in artifacts}

    real_replace = train.os.replace
    injected = False

    def fail_on_robot1_metadata_once(source, destination):
        nonlocal injected
        # Path.name is platform independent; this is the intended second replacement.
        if Path(destination).name == "q_learning_robot_1.json" and not injected:
            injected = True
            raise OSError("simulated failure replacing Robot 1 metadata")
        return real_replace(source, destination)

    monkeypatch.setattr(train.os, "replace", fail_on_robot1_metadata_once)
    with pytest.raises(OSError, match="simulated failure"):
        train.promote_candidate("q_learning")
    assert injected is True

    assert {path: path.read_bytes() for path in artifacts} == original_bytes
    assert not list(checkpoints.glob(".promotion_q_learning_*"))

    # The original pair remains integrity-checked and usable after rollback.
    from app.services import simulation

    monkeypatch.setattr(simulation, "CKPT", str(checkpoints))
    registry = simulation.PolicyRegistry()
    assert registry.trained("q_learning") is True
    pair = registry.get("q_learning")
    assert pair.policy_for("robot_1").Q[1].tolist() == [10.0] * 8
    assert pair.policy_for("robot_2").Q[2].tolist() == [20.0] * 8
    metadata = [json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
                for path in artifacts if path.suffix == ".npz"]
    assert len({item["policy_pair_id"] for item in metadata}) == 1
