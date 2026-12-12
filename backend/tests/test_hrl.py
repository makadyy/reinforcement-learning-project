"""Tests for the hierarchical SMDP (options / manager-worker) policy package."""
import json
import os

import numpy as np
import pytest

from app.environment.env import BATTERY, PICKUP, WarehouseEnv
from app.hrl import options as op
from app.hrl.policy import HierarchicalPolicySet, checkpoint_identity
from app.hrl.train import run_episode, seed_split

SEED = 960_000  # development split only


def make(n_robots=1, difficulty="easy", seed=SEED):
    env = WarehouseEnv(n_robots, difficulty, shaping=True, task_allocation="cost_balanced")
    env.reset(seed=seed, difficulty=difficulty)
    pol = HierarchicalPolicySet(env.robot_ids, seed=7)
    pol.reset_episode(env)
    return env, pol


def force_option(pol, env, rid, option):
    s = op.manager_state(env, rid)
    row = pol.managers[rid].row(s)
    row[:] = -1.0
    row[option] = 1.0
    return s


# ---------------------------------------------------------------- options
def test_initiation_masks_only_impossible_options():
    env, _ = make(1)
    init = op.initiation(env, "robot_1")
    assert init[op.GO_TO_TASK_STATION] is True
    assert init[op.GO_CHARGE] is False          # full battery: charging is impossible
    env.robots["robot_1"].battery = 50.0
    assert op.initiation(env, "robot_1")[op.GO_CHARGE] is True


def test_termination_conditions():
    env, pol = make(1)
    rid = "robot_1"
    mask = env.valid_actions(rid)
    rt = op.OptionRuntime(option=op.GO_TO_TASK_STATION, ended=False, subgoal=env.target_cell(env.robots[rid]))
    assert op.termination_reason(env, rid, rt, None, mask) is None
    assert op.termination_reason(env, rid, rt, PICKUP, mask) == "subgoal_reached"
    rt.stall = op.BLOCKED_TICKS[op.GO_TO_TASK_STATION]
    assert op.termination_reason(env, rid, rt, None, mask) == "blocked"
    rt.stall, rt.tau = 0, op.MAX_DURATION[op.GO_TO_TASK_STATION]
    assert op.termination_reason(env, rid, rt, None, mask) == "timeout"
    hold = op.OptionRuntime(option=op.YIELD, ended=False, subgoal=env.robots[rid].pos, hold=True, tau=3)
    assert op.termination_reason(env, rid, hold, None, mask) is None
    hold.tau = op.MAX_DURATION[op.YIELD]
    assert op.termination_reason(env, rid, hold, None, mask) == "hold_complete"
    full = op.OptionRuntime(option=op.GO_CHARGE, ended=False, subgoal=(6, 0))
    env.robots[rid].battery = float(BATTERY["capacity"])
    assert op.termination_reason(env, rid, full, None, mask) == "charged"


def test_option_definition_is_versioned():
    d = op.options_definition()
    assert d["options_version"] == "omnistock-options-v1"
    assert [o["name"] for o in d["options"]] == ["GO_TO_TASK_STATION", "GO_CHARGE", "YIELD"]


# ---------------------------------------------------------------- worker
@pytest.mark.parametrize("n_robots", [1, 2])
def test_worker_actions_are_valid_primitives(n_robots):
    env, pol = make(n_robots, "medium")
    for _ in range(40):
        if env.done():
            break
        masks = {rid: env.valid_actions(rid) for rid in env.active_ids()}
        acts = pol.act_all(env, eps=0.3)
        assert set(acts) == set(env.active_ids())
        for rid, a in acts.items():
            assert 0 <= a < 8 and masks[rid][a]
        res = env.step(acts)
        pol.observe_transition(env, acts, res, learn=True)
    tel = pol.telemetry()
    for rid in env.robot_ids:
        assert set(tel[rid]) == {"option", "option_step", "manager_state", "last_termination",
                                 "options_started", "manager_updates", "worker_updates"}
        assert tel[rid]["worker_updates"] > 0


# ---------------------------------------------------------------- SMDP
def test_smdp_target_formula():
    gamma = 0.9
    rewards = [1.0, 2.0, 3.0]
    R = sum(gamma ** k * r for k, r in enumerate(rewards))
    assert HierarchicalPolicySet.smdp_target(R, gamma ** 3, 10.0, False) == pytest.approx(5.23 + 0.729 * 10.0)
    assert HierarchicalPolicySet.smdp_target(R, gamma ** 3, 10.0, True) == pytest.approx(5.23)


def test_smdp_accumulation_and_episode_end_mid_option():
    env, pol = make(1)
    rid = "robot_1"
    s0 = force_option(pol, env, rid, op.GO_TO_TASK_STATION)
    acts = pol.act_all(env, eps=0.0)
    assert pol.rt[rid].option == op.GO_TO_TASK_STATION and pol.rt[rid].start_state == s0
    g, alpha = pol.hyper["gamma_manager"], pol.hyper["alpha_manager"]
    seq = [(1.0, 0.5), (-2.0, 0.0), (3.0, -1.0)]          # (reward, shaping), hand-built
    for r, sh in seq:
        pol.observe_transition(env, acts, {rid: dict(reward=r, shaping=sh, terminated=False, truncated=False,
                                                     outcome=None)}, learn=True)
        assert not pol.rt[rid].ended
    assert pol.rt[rid].tau == 3
    assert pol.rt[rid].discount == pytest.approx(g ** 3)
    expected_R = sum(g ** k * (r + sh) for k, (r, sh) in enumerate(seq))
    assert pol.rt[rid].R == pytest.approx(expected_R)
    # Episode ends mid-option: terminal SMDP target = R (no bootstrap).
    env.robots[rid].status = "timeout"
    pol.observe_transition(env, acts, {rid: dict(reward=-5.0, shaping=0.0, terminated=False, truncated=True,
                                                 outcome="failure_timeout")}, learn=True)
    R = expected_R + g ** 3 * -5.0
    assert pol.rt[rid].ended
    assert pol.last_termination[rid] == "episode_end:failure_timeout"
    assert pol.manager_updates[rid] == 1
    q = pol.managers[rid].Q[s0][op.GO_TO_TASK_STATION]
    assert q == pytest.approx(1.0 + alpha * (R - 1.0), rel=1e-5)


def test_manager_update_bootstraps_with_gamma_tau():
    env, pol = make(1)
    rid = "robot_1"
    s, s2 = 5, 9
    pol.rt[rid] = op.OptionRuntime(option=op.GO_CHARGE, start_state=s, R=4.0, discount=0.99 ** 6, tau=6,
                                   ended=False)
    pol.managers[rid].row(s2)[:] = [2.0, 7.0, 100.0]
    target = pol._manager_update(rid, s2, [True, True, False], False)   # YIELD not initiable in s'
    assert target == pytest.approx(4.0 + 0.99 ** 6 * 7.0)
    assert pol.managers[rid].Q[s][op.GO_CHARGE] == pytest.approx(pol.hyper["alpha_manager"] * target, rel=1e-5)


def test_full_episode_ends_options():
    env = WarehouseEnv(1, "easy", shaping=True, task_allocation="cost_balanced")
    pol = HierarchicalPolicySet(["robot_1"], seed=3)
    row = run_episode(pol, env, SEED + 1, "easy", learn=True, eps=0.2)
    assert pol.last_termination["robot_1"].startswith("episode_end:")
    assert pol.rt["robot_1"].ended
    assert pol.manager_updates["robot_1"] == sum(row["option_counts"].values())


# ---------------------------------------------------------------- persistence
def _trained(n_robots=1, episodes=2):
    env = WarehouseEnv(n_robots, "easy", shaping=True, task_allocation="cost_balanced")
    pol = HierarchicalPolicySet(env.robot_ids, seed=5)
    for k in range(episodes):
        run_episode(pol, env, SEED + 10 + k, "easy", learn=True, eps=0.3)
    return pol


def test_save_load_round_trip_and_tamper_rejection(tmp_path):
    pol = _trained(2)
    d = tmp_path / "ckpt"
    pol.save(str(d), {"training_seed": 5, "training_episodes": 2})
    meta = json.loads((d / "metadata.json").read_text())
    assert set(meta["sha256_by_artifact"]) == set(pol._artifact_names())
    loaded = HierarchicalPolicySet.load(str(d))
    assert loaded.robot_ids == ["robot_1", "robot_2"] and loaded.algorithm == "hierarchical_smdp"
    for rid in pol.robot_ids:
        for s, v in pol.managers[rid].Q.items():
            np.testing.assert_array_equal(loaded.managers[rid].Q[s], v)
        for o in range(op.N_OPTIONS):
            assert set(loaded.workers[rid][o].Q) == set(pol.workers[rid][o].Q)
    ident = checkpoint_identity(str(d))
    assert ident["sha256_by_artifact"]["manager_robot_1.npz"] == meta["sha256_by_artifact"]["manager_robot_1.npz"]
    assert ident["metadata"]["policy_pair_id"] == meta["policy_pair_id"]
    # tamper a worker table
    p = d / "worker_robot_2_GO_CHARGE.npz"
    raw = p.read_bytes()
    p.write_bytes(raw + b"\0")
    with pytest.raises(ValueError, match="SHA-256"):
        HierarchicalPolicySet.load(str(d))
    p.write_bytes(raw)
    HierarchicalPolicySet.load(str(d))
    # tamper schema
    bad = dict(meta, options_version="omnistock-options-v0")
    (d / "metadata.json").write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        HierarchicalPolicySet.load(str(d))
    (d / "metadata.json").write_text(json.dumps(meta))
    os.remove(d / "options.json")
    with pytest.raises(ValueError):
        HierarchicalPolicySet.load(str(d))


def test_clone_isolation():
    parent = _trained(1, 1)
    snapshot = {o: {s: v.copy() for s, v in parent.workers["robot_1"][o].Q.items()} for o in range(op.N_OPTIONS)}
    mgr = {s: v.copy() for s, v in parent.managers["robot_1"].Q.items()}
    updates = (dict(parent.manager_updates), dict(parent.worker_updates))
    child = parent.clone()
    env = WarehouseEnv(1, "medium", shaping=True, task_allocation="cost_balanced")
    run_episode(child, env, SEED + 50, "medium", learn=True, eps=0.3)
    assert child.worker_updates["robot_1"] > updates[1]["robot_1"]
    assert (dict(parent.manager_updates), dict(parent.worker_updates)) == updates
    assert set(parent.managers["robot_1"].Q) == set(mgr)
    for s, v in mgr.items():
        np.testing.assert_array_equal(parent.managers["robot_1"].Q[s], v)
    for o in range(op.N_OPTIONS):
        assert set(parent.workers["robot_1"][o].Q) == set(snapshot[o])
        for s, v in snapshot[o].items():
            np.testing.assert_array_equal(parent.workers["robot_1"][o].Q[s], v)


# ---------------------------------------------------------------- episodes / seeds
@pytest.mark.parametrize("n_robots", [1, 2])
def test_short_episodes_run(n_robots):
    env = WarehouseEnv(n_robots, "easy", shaping=False, task_allocation="cost_balanced")
    pol = HierarchicalPolicySet(env.robot_ids, seed=1)
    row = run_episode(pol, env, SEED + 3, "easy", learn=False, eps=0.0)
    assert row["steps"] > 0 and set(row["outcomes"]) == set(env.robot_ids)
    assert pol.manager_updates == {} or sum(pol.manager_updates.values()) == 0
    assert sum(pol.worker_updates.values()) == 0


def test_seed_protocol():
    assert seed_split(960000, 200) == "development"
    assert seed_split(991000, 500) == "final_holdout"
    with pytest.raises(ValueError):
        seed_split(990000, 10)
