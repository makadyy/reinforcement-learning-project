"""Central registry, solo/paired variants, ensembles, adaptive controller, online identity, training jobs."""
import asyncio
import json
import os
import shutil

import numpy as np
import pytest

from app.algorithms.agents import EnsembleAgent, SARSA
from app.environment import guided_encoder as ge
from app.services import simulation as simulation_module
from app.services.adaptive import AdaptiveDifficultyController
from app.services.guided_registry import GUIDED_AGENT_ID, GuidedRegistry
from app.services.model_registry import ModelRegistry, VariantUnavailable, runtime_fingerprint
from app.training import compact_rl
from tests.test_guided_runtime import FT51B_SHA, _copy_experiments, _sha

FT51B_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "experiments", "omnistock_rl", "checkpoints", "ft51b")


def _splits(root):
    shutil.copy(compact_rl.SPLITS_PATH, root / "seed_splits.json")


def _train(root, algorithm, robots, name, seed=5, episodes=3):
    out = root / "checkpoints" / name
    compact_rl.train(algorithm, robots, episodes, seed, str(out), log_every=10 ** 9)
    return out


def _bound_report(root, ckpt, split, start, name, n=2):
    rep = compact_rl.evaluate({"kind": "checkpoint", "ckpt": str(ckpt)}, start=start, n=n, workers=1)
    rep["seed_split"] = split
    path = root / "eval" / name
    path.write_text(json.dumps(rep))
    return path


# --- encoders -----------------------------------------------------------------------
def test_solo_encoder_is_versioned_and_has_no_teammate_feature():
    assert ge.SOLO_ENCODER_VERSION != ge.GUIDED_ENCODER_VERSION
    assert "teammate_near" not in ge.SOLO_FEATURE_ORDER
    assert ge.SOLO_STATE_SPACE == ge.GUIDED_STATE_SPACE // 3
    from app.environment.env import WarehouseEnv
    env = WarehouseEnv(2, "easy")
    env.reset(seed=3)
    with pytest.raises(ValueError):
        ge.observe_with(ge.SOLO_ENCODER_VERSION, env, "robot_1", ge.RouteAdvisor())


def test_paired_compact_observation_matches_ft51b_encoder():
    from app.environment.env import WarehouseEnv
    env = WarehouseEnv(2, "medium")
    env.reset(seed=11)
    adv = ge.RouteAdvisor()
    for rid in env.active_ids():
        assert ge.observe_with(ge.GUIDED_ENCODER_VERSION, env, rid, adv) == ge.observe(env, rid, adv)


# --- algorithms -----------------------------------------------------------------------
def test_tabular_targets():
    from app.algorithms.agents import ExpectedSARSA, QLearning
    mask = np.ones(8, bool)
    for cls in (QLearning, SARSA, ExpectedSARSA):
        a = cls(alpha=0.5, gamma=0.9, epsilon=0.2)
        a.Q[2] = np.array([1, 3, 0, 0, 0, 0, 0, 0], np.float32)
        a.update(1, 0, 1.0, 2, False, mask2=mask, a2=0)
        boot = {"q_learning": 3.0, "sarsa": 1.0,
                "expected_sarsa": 0.2 / 8 * 4 + 0.8 * 3.0}[a.algorithm]
        assert a.Q[1][0] == pytest.approx(0.5 * (1.0 + 0.9 * boot))
        a.update(1, 1, 2.0, None, True)
        assert a.Q[1][1] == pytest.approx(1.0)        # terminal: target = r


def test_sarsa_training_executes_the_action_it_bootstrapped(monkeypatch):
    """On-policy SARSA: the next action used in the update is the one executed next tick."""
    from app.environment.env import WarehouseEnv
    policies = compact_rl.make_policy_set("sarsa", 1, 3)
    used, executed = [], []
    pol = policies.policies["robot_1"]
    orig_update = pol.update

    def spy_update(s, a, r, s2, terminated, mask2=None, a2=None, bootstrap_value=None):
        if a2 is not None:
            used.append(a2)
        executed.append(a)
        return orig_update(s, a, r, s2, terminated, mask2=mask2, a2=a2, bootstrap_value=bootstrap_value)

    monkeypatch.setattr(pol, "update", spy_update)
    env = WarehouseEnv(1, "easy", shaping=True, task_allocation="cost_balanced")
    compact_rl.run_episode(policies, env, ge.RouteAdvisor(), ge.SOLO_ENCODER_VERSION, 1_100_001, "easy",
                           learn=True, eps=0.3)
    assert used and used[:-1] == executed[1:len(used)]


# --- ensembles -----------------------------------------------------------------------
def _member(q):
    m = SARSA()
    m.Q[7] = np.array(q, np.float32)
    return m


def test_q_average_and_majority_vote_are_deterministic_and_distinct():
    mask = np.ones(8, bool)
    members = [_member([0, 5, 0, 0, 0, 0, 0, 0]), _member([0, 4, 0, 0, 0, 0, 0, 0]), _member([9, 0, 0, 0, 0, 0, 0, 0])]
    avg = EnsembleAgent(members, "q_average")
    vote = EnsembleAgent(members, "majority_vote")
    assert {avg.act(7, mask) for _ in range(20)} == {0}          # mean Q: a0=3.0 > a1=3.0? -> tie -> lowest
    assert {vote.act(7, mask) for _ in range(20)} == {1}         # two members vote a1
    assert vote.last_decision["member_actions"] == [1, 1, 0]
    tie = EnsembleAgent([_member([0, 2, 0, 0, 0, 0, 0, 0]), _member([0, 0, 3, 0, 0, 0, 0, 0])], "majority_vote")
    assert tie.act(7, mask) == 2                                  # vote tie -> higher mean Q
    unseen = EnsembleAgent(members, "q_average")
    assert unseen.act(999, mask) == 4                             # deterministic WAIT fallback


def test_incompatible_ensemble_members_are_rejected(tmp_path):
    solo = compact_rl.make_policy_set("sarsa", 1, 1)
    paired = compact_rl.make_policy_set("q_learning", 2, 1)
    with pytest.raises(ValueError):
        compact_rl.make_ensemble([solo, paired], "q_average")


def test_ensemble_online_update_changes_children_only():
    members = [_member([1, 0, 0, 0, 0, 0, 0, 0]), _member([0, 1, 0, 0, 0, 0, 0, 0])]
    import copy
    parent = EnsembleAgent(members, "q_average")
    child = copy.deepcopy(parent)
    child.update(7, 0, 5.0, None, True)
    assert all(m.Q[7][0] != p.Q[7][0] for m, p in zip(child.members, parent.members))
    assert parent.members[0].Q[7][0] == 1.0 and parent.members[1].Q[7][0] == 0.0


# --- registry -----------------------------------------------------------------------
def test_registry_variant_lifecycle_promote_load_and_reject(tmp_path):
    root = _copy_experiments(tmp_path)
    _splits(root)
    reg = ModelRegistry(str(root), guided=GuidedRegistry(str(root)))
    with pytest.raises(VariantUnavailable, match="solo"):
        reg.load("sarsa", 1)
    ckpt = _train(root, "sarsa", 1, "sarsa_solo_t")
    dev = _bound_report(root, ckpt, "development", 960000, "dev.json")
    gate = _bound_report(root, ckpt, "promotion_gate", 970000, "gate.json")
    manifest = reg.promote("sarsa", 1, str(ckpt), str(dev), str(gate))
    policy, meta = reg.load("sarsa", 1)
    assert meta["encoder"] == ge.SOLO_ENCODER_VERSION and meta["num_robots"] == 1
    assert meta["sha256_by_robot"] == manifest["sha256_by_robot"] == {"robot_1": _sha(ckpt / "sarsa_robot_1.npz")}
    ev = reg.evaluation("sarsa", 1)
    assert ev["development_binding"]["status"] == "sha256_verified" and ev["promotion_gate"] is not None
    # A solo checkpoint can never satisfy the paired variant.
    with pytest.raises(VariantUnavailable):
        reg.load("sarsa", 2)
    # Tamper with the model file -> rejected, no stale cache.
    npz = ckpt / "sarsa_robot_1.npz"
    npz.write_bytes(npz.read_bytes() + b"\0")
    with pytest.raises(VariantUnavailable):
        reg.load("sarsa", 1)


def test_promotion_rejects_report_of_other_checkpoint_and_wrong_split(tmp_path):
    root = _copy_experiments(tmp_path)
    _splits(root)
    reg = ModelRegistry(str(root), guided=GuidedRegistry(str(root)))
    a = _train(root, "q_learning", 1, "a", seed=5)
    b = _train(root, "q_learning", 1, "b", seed=6)
    dev_a = _bound_report(root, a, "development", 960000, "dev_a.json")
    gate_a = _bound_report(root, a, "promotion_gate", 970000, "gate_a.json")
    with pytest.raises(Exception, match="different checkpoint"):
        reg.promote("q_learning", 1, str(b), str(dev_a), str(gate_a))
    bad_gate = _bound_report(root, a, "promotion_gate", 990000, "gate_holdout.json")
    with pytest.raises(Exception, match="outside split"):
        reg.promote("q_learning", 1, str(a), str(dev_a), str(bad_gate))
    assert not (root / "variants" / "q_learning__solo.json").exists()


def test_paired_guided_variant_is_ft51b_and_cannot_be_replaced(tmp_path):
    root = _copy_experiments(tmp_path)
    reg = ModelRegistry(str(root), guided=GuidedRegistry(str(root)))
    _, meta = reg.load(GUIDED_AGENT_ID, 2)
    assert meta["sha256_by_robot"] == FT51B_SHA and meta["certified_baseline"] is True
    with pytest.raises(Exception, match="certified"):
        reg.promote(GUIDED_AGENT_ID, 2, str(root / "checkpoints" / "ft51b"), "x", "y")


def test_ensemble_manifest_pins_members_and_detects_member_change(tmp_path):
    root = _copy_experiments(tmp_path)
    _splits(root)
    reg = ModelRegistry(str(root), guided=GuidedRegistry(str(root)))
    for i, alg in enumerate(("q_learning", "sarsa", "expected_sarsa")):
        c = _train(root, alg, 2, f"{alg}_p", seed=20 + i)
        reg.promote(alg, 2, str(c), str(_bound_report(root, c, "development", 960000, f"d{i}.json")),
                    str(_bound_report(root, c, "promotion_gate", 970000, f"g{i}.json")))
    reg.write_ensemble_manifests(2)
    pol, meta = reg.load("ensemble_vote", 2)
    assert meta["strategy"] == "majority_vote" and set(meta["members"]) == {"q_learning", "sarsa", "expected_sarsa"}
    assert all(isinstance(p, EnsembleAgent) for p in pol.policies.values())
    # Swap a member's promoted checkpoint: the pinned composite no longer matches.
    c2 = _train(root, "sarsa", 2, "sarsa_p2", seed=33)
    reg.promote("sarsa", 2, str(c2), str(_bound_report(root, c2, "development", 960000, "d9.json")),
                str(_bound_report(root, c2, "promotion_gate", 970000, "g9.json")))
    with pytest.raises(VariantUnavailable, match="pinned"):
        reg.load("ensemble", 2)


def test_malformed_variant_manifest_is_a_controlled_rejection(tmp_path):
    root = _copy_experiments(tmp_path)
    (root / "variants").mkdir()
    (root / "variants" / "sarsa__solo.json").write_text("[1, 2, 3]")
    reg = ModelRegistry(str(root), guided=GuidedRegistry(str(root)))
    st = reg.status("sarsa", 1)
    assert st["available"] is False and "object" in st["reason"]
    (root / "variants" / "sarsa__solo.json").write_text('{"schema_version": 1, "policy_id": "sarsa", "num_robots": 1, '
                                                       '"checkpoint_path": "../../etc", "checkpoint_id": "x", '
                                                       '"encoder": "se-2.1-guided-solo", "algorithm": "sarsa", "sha256_by_robot": {}}')
    assert reg.status("sarsa", 1)["available"] is False
    view = reg.policies_view()
    assert {p["id"] for p in view} >= {"q_learning", "sarsa", "expected_sarsa", "ensemble", "ensemble_vote",
                                       GUIDED_AGENT_ID, "hierarchical_smdp"}


# --- adaptive environment -----------------------------------------------------------------
def test_adaptive_controller_hysteresis_cooldown_and_bounds():
    c = AdaptiveDifficultyController(window=5, min_observations=5, cooldown=2)
    for _ in range(4):
        assert c.record("easy", True, 100, 1.0) is None              # min observations
    assert c.record("easy", True, 100, 1.0) == "medium"
    assert c.cooldown_remaining == 2 and len(c.history) == 0
    for _ in range(5):
        assert c.record("medium", True, 100, 1.0) in (None, "hard")
    c2 = AdaptiveDifficultyController()
    for ok in (True, False, True, False, True):                    # 60 %: hysteresis band
        assert c2.record("medium", ok, 50, 0.8) is None
    assert "hysteresis" in c2.last_decision["reason"]
    c3 = AdaptiveDifficultyController()
    for _ in range(5):
        nxt = c3.record("easy", False, -50, 0.1)
    assert nxt is None and "easiest" in c3.last_decision["reason"]
    with pytest.raises(ValueError):
        AdaptiveDifficultyController(up_success=0.3, down_success=0.5)


def test_adaptive_changes_only_apply_to_next_episode(monkeypatch, tmp_path):
    from tests.test_guided_runtime import _service
    service = _service(monkeypatch, tmp_path)
    asyncio.run(service.configure(adaptive_difficulty=True))
    service.adaptive = AdaptiveDifficultyController(window=1, min_observations=1, cooldown=0)
    service._new_episode()
    assert service.env.difficulty == "easy"
    for _ in range(3000):
        asyncio.run(service._tick_locked())
        if service.session["episodes"] == 1:
            break
    assert service.session["episodes"] == 1
    if service.last_episode["success"]:
        assert service.config["difficulty"] == "medium" and service.env.difficulty == "easy"
        service._new_episode()
        assert service.env.difficulty == "medium"


# --- online identity (liveMatch fix) --------------------------------------------------
def test_online_child_identity_never_claims_parent_file_match(monkeypatch, tmp_path):
    from tests.test_guided_runtime import _service
    service = _service(monkeypatch, tmp_path)
    asyncio.run(service.configure(online_learning=True))
    service._new_episode()
    ident = service.session_view()["loaded_policy"]
    assert ident["online_child"] is True and ident["runtime_weights"] == "online_child"
    assert ident["sha256_by_robot"] == FT51B_SHA                     # parent files, labelled as parent
    assert ident["weights_identical_to_parent"] is True              # measured before any update
    for _ in range(30):
        asyncio.run(service._tick_locked())
    assert service.online_updates > 0
    ident = service.session_view()["loaded_policy"]
    assert ident["child_updates"] == service.online_updates
    assert ident["weights_identical_to_parent"] is False
    assert ident["child_fingerprint"] != ident["parent_fingerprint"]
    assert {r: _sha(os.path.join(FT51B_DIR, f"expected_sarsa_{r}.npz")) for r in FT51B_SHA} == FT51B_SHA


def test_frozen_runtime_reports_frozen_checkpoint(monkeypatch, tmp_path):
    from tests.test_guided_runtime import _service
    service = _service(monkeypatch, tmp_path)
    service._new_episode()
    ident = service.session_view()["loaded_policy"]
    assert ident["runtime_weights"] == "frozen_checkpoint" and ident["weights_identical_to_parent"] is True
    assert ident["parent_fingerprint"] == runtime_fingerprint(service.agent)


# --- training jobs -----------------------------------------------------------------------
def test_training_job_validation_rejects_bad_requests(tmp_path):
    from app.services.training_jobs import TrainingJobs
    jobs = TrainingJobs(str(tmp_path / "jobs"))
    for bad in ({"kind": "train", "algorithm": "dqn", "num_robots": 1, "episodes": 5, "seed": 1},
                {"kind": "train", "algorithm": "sarsa", "num_robots": 3, "episodes": 5, "seed": 1},
                {"kind": "evaluate", "checkpoint": "../../x", "split": "development"},
                {"kind": "evaluate", "checkpoint": "checkpoints/ft51b", "split": "final_holdout_ft51b"}):
        with pytest.raises(ValueError):
            jobs.validate(bad)
    with pytest.raises(KeyError):
        jobs.get("../../etc")


def test_training_job_runs_in_a_separate_process_and_reports_real_progress(tmp_path, monkeypatch):
    import time
    from app.services import training_jobs as tj
    monkeypatch.setattr(tj, "EXPERIMENTS_DIR", str(tmp_path))
    (tmp_path / "checkpoints").mkdir()
    jobs = tj.TrainingJobs(str(tmp_path / "jobs"))
    job = jobs.submit({"kind": "train", "family": "compact", "algorithm": "q_learning", "num_robots": 1,
                       "episodes": 4, "seed": 9})
    assert job["status"] in ("queued", "running")
    for _ in range(240):
        cur = jobs.get(job["id"])
        if cur["status"] in ("succeeded", "failed"):
            break
        time.sleep(0.5)
    assert cur["status"] == "succeeded", cur.get("error") or cur.get("log_tail")
    assert cur["progress"]["done"] == 4 and len(cur["progress"]["recent"]) == 4
    assert any(e.get("event") == "checkpoint_saved" for e in cur["events"])
    out = tmp_path / cur["result"]["checkpoint_dir"]
    assert (out / "q_learning_robot_1.npz").exists()


def test_ensemble_online_update_with_sarsa_member_needs_no_external_next_action():
    """Regression: online ensembles crashed because SARSA members got a2=None from the runtime."""
    from app.algorithms.agents import ExpectedSARSA, QLearning
    mask = np.ones(8, bool)
    members = [QLearning(), SARSA(), ExpectedSARSA()]
    for m in members:
        m.Q[3] = np.arange(8, dtype=np.float32)
    ens = EnsembleAgent(members, "q_average")
    assert np.isfinite(ens.bootstrap(3, mask, None))
    ens.update(2, 1, 1.0, 3, False, mask2=mask, a2=None)
    assert all(m.Q[2][1] != 0 for m in members)


def test_hrl_update_counter_helper_sums_per_robot_counters():
    from collections import Counter
    from app.services.simulation import _hrl_update_count

    class A:
        manager_updates = Counter({"robot_1": 2, "robot_2": 3})
        worker_updates = Counter({"robot_1": 5})
    assert _hrl_update_count(A()) == 10
