"""Runtime integration of the se-2.1-guided Expected SARSA checkpoint (ft51b)."""
import asyncio
import hashlib
import json
import os
import shutil

import numpy as np
import pytest

from app.algorithms.agents import ALGORITHMS
from app.environment import guided_encoder as ge
from app.services import simulation as simulation_module
from app.services.guided_registry import (EXPERIMENTS_DIR, GUIDED_AGENT_ID, GuidedCheckpointError,
                                          GuidedRegistry, activate_checkpoint, resolve_inside)

FT51B = os.path.join(EXPERIMENTS_DIR, "checkpoints", "ft51b")
FT51B_SHA = {"robot_1": "7ea550f29ba9bb3e4d965efa52bea4a0897593ba456b9d9852ba2b74e8ee0665",
             "robot_2": "73b344b398ff9a17d3769d1279ea7ae8a5dda641808c7f02962d75efc1eaee25"}


def _sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def _copy_experiments(tmp_path):
    """A private copy of the active manifest + ft51b so tests can corrupt it safely."""
    root = tmp_path / "omnistock_rl"
    shutil.copytree(FT51B, root / "checkpoints" / "ft51b")
    (root / "eval").mkdir()
    shutil.copy(os.path.join(EXPERIMENTS_DIR, "eval", "final_ft51b.json"), root / "eval" / "final_ft51b.json")
    shutil.copy(os.path.join(EXPERIMENTS_DIR, "active_checkpoint.json"), root / "active_checkpoint.json")
    return root


def _service(monkeypatch, tmp_path, experiments=None):
    monkeypatch.setattr(simulation_module, "CKPT", str(tmp_path / "legacy_ckpt"))
    monkeypatch.setattr(simulation_module, "ROOT", str(tmp_path))
    if experiments is not None:
        monkeypatch.setattr(simulation_module, "GuidedRegistry", lambda: GuidedRegistry(str(experiments)))
    return simulation_module.SimulationService()


def _q_digest(policy_set):
    h = hashlib.sha256()
    for rid in sorted(policy_set.policies):
        for k, v in sorted(policy_set.policies[rid].Q.items()):
            h.update(int(k).to_bytes(8, "little") + v.tobytes())
    return h.hexdigest()


# 1 ------------------------------------------------------------------------------
def test_active_ft51b_manifest_is_accepted():
    status = GuidedRegistry().status()
    assert status["available"], status["reason"]
    meta = status["meta"]
    assert meta["checkpoint_id"] == "ft51b"
    assert meta["encoder"] == "se-2.1-guided" and meta["theoretical_state_space"] == 8640
    assert meta["sha256_by_robot"] == FT51B_SHA
    assert meta["training_seed"] == 95 and meta["training_episodes"] == 1500
    assert meta["alpha"] == 0.02 and meta["gamma"] == 0.99
    assert meta["legacy_unpaired_metadata"] is True
    arts = GuidedRegistry().artifacts()
    assert arts["status"] == "ok"
    assert len(arts["training_history"]) == 1500
    assert arts["evaluation"]["levels"]["hard"]["team_count"] == 404


# 2 ------------------------------------------------------------------------------
@pytest.mark.parametrize("robot", ["robot_1", "robot_2"])
def test_corrupted_table_marks_policy_unavailable(tmp_path, robot):
    root = _copy_experiments(tmp_path)
    path = root / "checkpoints" / "ft51b" / f"expected_sarsa_{robot}.npz"
    data = bytearray(path.read_bytes())
    data[-10] ^= 0xFF
    path.write_bytes(bytes(data))
    status = GuidedRegistry(str(root)).status()
    assert status["available"] is False and "SHA-256" in status["reason"]
    reg = simulation_module.PolicyRegistry(GuidedRegistry(str(root)))
    with pytest.raises(LookupError):
        reg.get(GUIDED_AGENT_ID)


def test_changed_manifest_sha_marks_policy_unavailable(tmp_path):
    root = _copy_experiments(tmp_path)
    manifest = json.loads((root / "active_checkpoint.json").read_text())
    manifest["sha256_by_robot"]["robot_2"] = "0" * 64
    (root / "active_checkpoint.json").write_text(json.dumps(manifest))
    status = GuidedRegistry(str(root)).status()
    assert status["available"] is False and "manifest" in status["reason"]


# 3 ------------------------------------------------------------------------------
def test_robot_files_cannot_be_swapped(tmp_path):
    root = _copy_experiments(tmp_path)
    d = root / "checkpoints" / "ft51b"
    for ext in (".npz", ".json"):
        os.replace(d / f"expected_sarsa_robot_1{ext}", d / f"tmp{ext}")
        os.replace(d / f"expected_sarsa_robot_2{ext}", d / f"expected_sarsa_robot_1{ext}")
        os.replace(d / f"tmp{ext}", d / f"expected_sarsa_robot_2{ext}")
    status = GuidedRegistry(str(root)).status()
    assert status["available"] is False and "robot_id" in status["reason"]


def test_pair_metadata_must_match_and_pair_ids_are_enforced(tmp_path):
    root = _copy_experiments(tmp_path)
    meta_path = root / "checkpoints" / "ft51b" / "expected_sarsa_robot_2.json"
    meta = json.loads(meta_path.read_text())
    meta["gamma"] = 0.98
    meta_path.write_text(json.dumps(meta))
    status = GuidedRegistry(str(root)).status()
    assert status["available"] is False and "gamma" in status["reason"]

    meta["gamma"] = 0.99
    meta["policy_pair_id"] = "abc"
    meta["independent_policy"] = True
    meta_path.write_text(json.dumps(meta))
    status = GuidedRegistry(str(root)).status()
    assert status["available"] is False and "policy_pair_id" in status["reason"]


def test_manifest_paths_cannot_escape_experiments_dir(tmp_path):
    with pytest.raises(GuidedCheckpointError):
        resolve_inside(str(tmp_path), "../outside")
    with pytest.raises(GuidedCheckpointError):
        resolve_inside(str(tmp_path), "C:/Users/x/ckpt")


def test_promotion_requires_dev_seed_report(tmp_path):
    root = _copy_experiments(tmp_path)
    holdout = root / "eval" / "final_ft51b.json"  # seed_start 990000 -> must be refused
    with pytest.raises(GuidedCheckpointError):
        activate_checkpoint(str(root / "checkpoints" / "ft51b"), str(holdout), experiments_dir=str(root))
    assert json.loads((root / "active_checkpoint.json").read_text())["checkpoint_id"] == "ft51b"


# 4 + 5 --------------------------------------------------------------------------
def test_live_guided_observations_and_actions_come_from_q_tables(monkeypatch, tmp_path):
    service = _service(monkeypatch, tmp_path)
    assert service.config["agent"] == GUIDED_AGENT_ID
    service._new_episode()
    env = service.env
    native = {rid: env.observe(rid) for rid in env.active_ids()}
    check_advisor = ge.RouteAdvisor()
    for rid, sid in service._obs.items():
        assert isinstance(sid, (int, np.integer)) and 0 <= sid < ge.GUIDED_STATE_SPACE
        assert sid == ge.observe(env, rid, check_advisor)[0]
    assert service._obs != native or all(s < ge.GUIDED_STATE_SPACE for s in native.values())

    # Force a Q-table that always prefers WAIT: the executed action must be WAIT even
    # though the advisor proposes moves -> the advisor never overrides the policy.
    agent = service.agent
    for policy in agent.policies.values():
        policy.Q = {s: np.where(np.arange(8) == 4, 1.0, -1.0).astype(np.float32)
                    for s in range(ge.GUIDED_STATE_SPACE)}
    sent = []
    original_step = env.step
    monkeypatch.setattr(env, "step", lambda acts: (sent.append(dict(acts)), original_step(acts))[1])
    for _ in range(5):
        asyncio.run(service._tick_locked())
    advice_moves = sum(1 for _ in sent)
    assert advice_moves == 5
    assert all(a == 4 for acts in sent for a in acts.values())
    for rid, sid in service._obs.items():
        assert 0 <= sid < ge.GUIDED_STATE_SPACE
    service.registry.guided._cache = None  # drop the mutated tables


# 6 ------------------------------------------------------------------------------
def test_legacy_agents_and_ensembles_do_not_include_guided_policy():
    assert GUIDED_AGENT_ID not in ALGORITHMS
    # Every registered family (tabular, ensemble, guided, HRL) forks an isolated online child.
    assert set(simulation_module.ONLINE_ELIGIBLE) >= set(ALGORITHMS) | {GUIDED_AGENT_ID, "ensemble", "ensemble_vote"}
    reg = simulation_module.PolicyRegistry()
    # Ensembles depend only on the three legacy se-1.3 pairs.
    assert reg.trained("ensemble") == all(reg.trained(n) for n in ALGORITHMS)


# 7 ------------------------------------------------------------------------------
def test_guided_online_learning_uses_isolated_child(monkeypatch, tmp_path):
    before = {rid: _sha(os.path.join(FT51B, f"expected_sarsa_{rid}.npz")) for rid in FT51B_SHA}
    service = _service(monkeypatch, tmp_path)
    asyncio.run(service.configure(online_learning=True))
    service._new_episode()
    parent = service.registry.get(GUIDED_AGENT_ID)
    parent_digest = _q_digest(parent)
    assert service.agent is service.online_agent and service.agent is not parent
    for _ in range(40):
        if service.env.done():
            break
        asyncio.run(service._tick_locked())
    assert service.online_updates > 0
    assert all(0 <= s < ge.GUIDED_STATE_SPACE for s in service._obs.values())
    assert _q_digest(parent) == parent_digest
    service._persist_online_child()
    child = tmp_path / "legacy_ckpt" / "online_sessions"
    saved = list(child.glob("*_robot_1.json"))
    assert saved and json.loads(saved[0].read_text())["encoder"] == "se-2.1-guided"
    after = {rid: _sha(os.path.join(FT51B, f"expected_sarsa_{rid}.npz")) for rid in FT51B_SHA}
    assert before == after == FT51B_SHA


def test_trainer_writes_paired_metadata(tmp_path):
    from app.training.guided_rl import train
    train(3, 7, str(tmp_path / "run"), log_every=1000)
    metas = [json.loads((tmp_path / "run" / f"expected_sarsa_{rid}.json").read_text()) for rid in FT51B_SHA]
    assert metas[0]["policy_pair_id"] and metas[0]["policy_pair_id"] == metas[1]["policy_pair_id"]
    assert all(m["independent_policy"] is True for m in metas)
