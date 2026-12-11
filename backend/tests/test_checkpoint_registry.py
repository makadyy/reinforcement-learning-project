import json

import numpy as np
import pytest

from app.algorithms.agents import ALGORITHMS
from app.services import simulation as simulation_module


def test_registry_requires_valid_independent_pair_and_checksum(tmp_path, monkeypatch):
    from app.algorithms.agents import QLearning, RobotPolicySet

    monkeypatch.setattr(simulation_module, "CKPT", str(tmp_path))
    first, second = QLearning(seed=3), QLearning(seed=4)
    first.Q[7] = np.arange(8, dtype=np.float32)
    second.Q[8] = np.arange(8, dtype=np.float32) + 10
    RobotPolicySet({"robot_1": first, "robot_2": second}).save(
        str(tmp_path / "q_learning.npz"), {"episodes": 12}
    )

    registry = simulation_module.PolicyRegistry()
    assert registry.trained("q_learning") is True
    metadata = registry.meta("q_learning")
    assert metadata["encoder"] == "se-1.3"
    assert metadata["schema_version"] == 4
    assert metadata["task_allocation"] == "cost_balanced_v1"
    assert metadata["state_feature_order"]
    assert metadata["state_radices"]
    assert metadata["action_space_version"] == "warehouse-actions-v1"
    policies = registry.get("q_learning")
    assert policies.policy_for("robot_1").Q[7].tolist() == list(map(float, range(8)))
    assert policies.policy_for("robot_2").Q[8].tolist() == [10.0 + i for i in range(8)]

    # Corrupt one member: the complete policy pair becomes unavailable.
    path = tmp_path / "q_learning_robot_2.npz"
    with path.open("r+b") as stream:
        stream.seek(-1, 2)
        value = stream.read(1)
        stream.seek(-1, 2)
        stream.write(bytes([value[0] ^ 1]))
    assert registry.trained("q_learning") is False
    with pytest.raises(LookupError, match="AGENT_NOT_TRAINED"):
        registry.get("q_learning")


def test_registry_rejects_incomplete_or_wrong_schema_metadata(tmp_path, monkeypatch):
    from app.algorithms.agents import RobotPolicySet

    monkeypatch.setattr(simulation_module, "CKPT", str(tmp_path))
    for name, agent_cls in ALGORITHMS.items():
        first, second = agent_cls(seed=1), agent_cls(seed=2)
        RobotPolicySet({"robot_1": first, "robot_2": second}).save(
            str(tmp_path / f"{name}.npz"), {"episodes": 1}
        )

    registry = simulation_module.PolicyRegistry()
    assert registry.trained("ensemble") is True

    meta_path = tmp_path / "sarsa_robot_1.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["layout_id"] = "wrong-layout"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    assert registry.trained("sarsa") is False
    assert registry.trained("ensemble") is False


def test_registry_never_promotes_legacy_shared_table_to_two_robot_policy(tmp_path, monkeypatch):
    monkeypatch.setattr(simulation_module, "CKPT", str(tmp_path))
    legacy = ALGORITHMS["q_learning"](seed=7)
    legacy.Q[5] = np.ones(8, dtype=np.float32)
    legacy.save(str(tmp_path / "q_learning.npz"))

    registry = simulation_module.PolicyRegistry()
    assert registry.trained("q_learning") is False
    with pytest.raises(LookupError, match="AGENT_NOT_TRAINED"):
        registry.get("q_learning")


def test_online_child_checkpoint_preserves_parent_lineage(tmp_path, monkeypatch):
    from app.algorithms.agents import SARSA
    from app.services import simulation as simulation_module

    monkeypatch.setattr(simulation_module, "CKPT", str(tmp_path))
    parent = SARSA(seed=5)
    parent.Q[19] = np.arange(8, dtype=np.float32)

    class Registry:
        def get(self, _name):
            return parent
        def meta(self, _name):
            return {"sha256": "parent-checkpoint-digest"}

    service = simulation_module.SimulationService()
    service.registry = Registry()
    service.config.update({"agent": "sarsa", "online_learning": True})
    child = service._policy()
    assert isinstance(child, SARSA)
    assert service.online_lineage["parent_sha256"] == "parent-checkpoint-digest"
    assert child is not parent and child.Q is not parent.Q

    service.online_updates = 17
    service.online_lineage["episodes"] = 2
    saved_path = service._persist_online_child()
    saved_meta = json.loads((tmp_path / "online_sessions" / f"{service.online_lineage['child_id']}.json").read_text())
    assert saved_path.endswith(".npz")
    assert saved_meta["lineage_type"] == "online_child"
    assert saved_meta["parent_checkpoint"] == "sarsa"
    assert saved_meta["parent_sha256"] == "parent-checkpoint-digest"
    assert saved_meta["online_updates"] == 17
    assert saved_meta["online_episodes"] == 2
    assert ALGORITHMS["sarsa"]().load(saved_path).Q[19].tolist() == list(map(float, range(8)))


def test_adaptive_difficulty_uses_full_window_and_neutral_band():
    from app.services.simulation import adaptive_difficulty_transition

    assert adaptive_difficulty_transition("easy", [True] * 4, window=5) is None
    assert adaptive_difficulty_transition("easy", [True] * 3 + [False] * 2, window=5) is None
    assert adaptive_difficulty_transition("easy", [True] * 5, window=5) == "medium"
    assert adaptive_difficulty_transition("medium", [False] * 5, window=5) == "easy"
    assert adaptive_difficulty_transition("hard", [False] * 5, window=5) == "medium"
    assert adaptive_difficulty_transition("hard", [True] * 5, window=5) is None


def test_experiment_seed_derivation_and_summary_are_reproducible():
    from app.training.experiments import derive_seed, summarize

    assert derive_seed(1234, 7) == derive_seed(1234, 7)
    assert derive_seed(1234, 7) != derive_seed(1234, 8)
    rows = [
        {"success": True, "robot_success": 1.0, "reward": 20.0, "deliveries": 2, "steps": 10,
         "robot_success_by_id": {"robot_1": True, "robot_2": True},
         "outcomes": {"robot_1": "success", "robot_2": "success"}},
        {"success": False, "robot_success": 0.5, "reward": 0.0, "deliveries": 1, "steps": 20,
         "robot_success_by_id": {"robot_1": True, "robot_2": False},
         "outcomes": {"robot_1": "success", "robot_2": "timeout"}},
    ]
    summary = summarize(rows)
    assert summary["episodes"] == 2
    assert summary["success"]["mean"] == 0.5
    assert summary["reward"]["mean"] == 10.0
    assert summary["outcomes"] == {"success": 3, "timeout": 1}
    assert summary["per_robot_success"] == {"robot_1": 1.0, "robot_2": 0.5}
    assert summary["outcomes_by_robot"]["robot_2"] == {"success": 1, "timeout": 1}


def test_registry_loads_only_complete_robot_specific_checkpoint_pairs(tmp_path, monkeypatch):
    from app.algorithms.agents import QLearning, RobotPolicySet

    monkeypatch.setattr(simulation_module, "CKPT", str(tmp_path))
    first, second = QLearning(seed=21), QLearning(seed=22)
    first.Q[111] = np.ones(8, dtype=np.float32)
    second.Q[222] = np.full(8, 2.0, dtype=np.float32)
    RobotPolicySet({"robot_1": first, "robot_2": second}).save(
        str(tmp_path / "q_learning.npz"), {"episodes": 500, "seed": 7}
    )

    registry = simulation_module.PolicyRegistry()
    assert registry.trained("q_learning") is True
    meta = registry.meta("q_learning")
    assert meta["independent_policy"] is True
    assert meta["q_table_size_by_robot"] == {"robot_1": 1, "robot_2": 1}
    paired = registry.get("q_learning")
    assert paired.policy_for("robot_1").Q[111].tolist() == [1.0] * 8
    assert paired.policy_for("robot_2").Q[222].tolist() == [2.0] * 8

    # An incomplete pair must never silently fall back to a shared policy.
    (tmp_path / "q_learning_robot_2.npz").unlink()
    assert registry.trained("q_learning") is False


def test_registry_rejects_checkpoint_members_from_different_training_pairs(tmp_path, monkeypatch):
    from app.algorithms.agents import QLearning, RobotPolicySet

    monkeypatch.setattr(simulation_module, "CKPT", str(tmp_path))
    RobotPolicySet({"robot_1": QLearning(seed=31), "robot_2": QLearning(seed=32)}).save(
        str(tmp_path / "q_learning.npz"), {"episodes": 80, "seed": 101}
    )
    # Rewriting one member creates a valid checksum, but a different pair ID.
    # The registry must still reject the mismatched pair instead of silently
    # combining policies that were not trained together.
    QLearning(seed=33).save(str(tmp_path / "q_learning_robot_2.npz"), {
        "episodes": 80, "seed": 101, "robot_id": "robot_2",
        "independent_policy": True, "policy_pair_id": "wrong-pair",
    })
    registry = simulation_module.PolicyRegistry()
    assert registry.trained("q_learning") is False
