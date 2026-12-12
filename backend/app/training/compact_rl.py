"""Train / evaluate tabular RL policies on the compact advisor-guided encoders.

One code path for every algorithm (Q-Learning, SARSA, Expected SARSA) and robot
count (solo = se-2.1-guided-solo, paired = se-2.1-guided), plus deterministic
ensembles (Q-averaging, majority vote) over compatible members.

Why the compact encoder for every algorithm: the environment-native se-1.3
encoder (16.3e12 states) and the compact encoder *without* the route-advice
feature (se-2.1-unguided, checkpoint ablation61) both stay near 0 % team success
(final_ablation61.json). Algorithms are therefore compared on the encoder that
tabular RL can actually learn; the advisor stays an observation feature only and
never overrides the chosen action.

Usage (from backend/):
  python -m app.training.compact_rl train --algorithm sarsa --robots 1 --episodes 1800 --seed 201 --out ../experiments/omnistock_rl/checkpoints/sarsa_solo_s201
  python -m app.training.compact_rl eval --ckpt DIR --split development --report FILE
  python -m app.training.compact_rl eval --ensemble q_average --members DIR1,DIR2,DIR3 --split development --report FILE
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
import uuid
from collections import Counter, defaultdict

import numpy as np

from app.algorithms.agents import ALGORITHMS, EnsembleAgent, RobotPolicySet, task_terminal
from app.environment import guided_encoder as ge
from app.environment.env import WarehouseEnv
from app.environment.layout import CHARGERS

LEVELS = ("easy", "medium", "hard")
ALL_ROBOTS = ("robot_1", "robot_2")
EXPERIMENTS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "omnistock_rl"))
SPLITS_PATH = os.path.join(EXPERIMENTS, "seed_splits.json")
_CLASSES = {}


# ----------------------------------------------------------------------------- agents
def compact_agent_cls(algorithm, encoder):
    """Tabular agent class for (algorithm, compact encoder); metadata carries the encoder contract."""
    key = (algorithm, encoder)
    if key not in _CLASSES:
        spec = ge.ENCODER_SPECS[encoder]
        base = ALGORITHMS[algorithm]

        def encoder_signature(self, _spec=spec, _enc=encoder):
            return {"encoder": _enc, "state_radices": list(_spec["radices"]),
                    "state_feature_order": list(_spec["feature_order"]),
                    "theoretical_state_space": _spec["state_space"]}

        _CLASSES[key] = type(f"Compact{base.__name__}", (base,),
                             {"encoder_signature": encoder_signature, "compact_encoder": encoder})
    return _CLASSES[key]


def robot_ids_for(num_robots):
    return ALL_ROBOTS[:int(num_robots)]


def make_policy_set(algorithm, num_robots, seed, alpha=0.1, gamma=0.99):
    cls = compact_agent_cls(algorithm, ge.encoder_for(num_robots))
    return RobotPolicySet({rid: cls(alpha=alpha, gamma=gamma, epsilon=1.0, seed=seed + 1009 * i)
                           for i, rid in enumerate(robot_ids_for(num_robots))})


def checkpoint_files(ckpt):
    """{robot_id: (algorithm, npz path)} discovered from ``<algorithm>_<robot>.npz`` names."""
    found = {}
    for name in sorted(os.listdir(ckpt)):
        if not name.endswith(".npz"):
            continue
        for rid in ALL_ROBOTS:
            suffix = f"_{rid}.npz"
            if name.endswith(suffix) and name[:-len(suffix)] in ALGORITHMS:
                if rid in found:
                    raise ValueError(f"Two Q-tables for {rid} in {ckpt}")
                found[rid] = (name[:-len(suffix)], os.path.join(ckpt, name))
    if not found:
        raise ValueError(f"No <algorithm>_<robot>.npz Q-tables in {ckpt}")
    if len({alg for alg, _ in found.values()}) != 1:
        raise ValueError(f"Mixed algorithms in one checkpoint directory: {ckpt}")
    if tuple(found) != robot_ids_for(len(found)):
        raise ValueError(f"Checkpoint robots must be robot_1[,robot_2]: got {list(found)}")
    return found


def _is_certified_ft51b(ckpt):
    from app.services.guided_registry import GuidedRegistry, checkpoint_identity
    st = GuidedRegistry().status()
    if not st["available"]:
        return False
    try:
        return checkpoint_identity(ckpt)["sha256_by_robot"] == st["meta"]["sha256_by_robot"]
    except Exception:
        return False


def load_policy_set(ckpt):
    """Load and integrity-check a compact checkpoint directory (SHA, encoder, layout via TabularAgent.load)."""
    files = checkpoint_files(ckpt)
    metas = {}
    for rid, (_, path) in files.items():
        with open(os.path.splitext(path)[0] + ".json", encoding="utf-8") as f:
            metas[rid] = json.load(f)
    algorithm = next(iter(files.values()))[0]
    encoder = metas["robot_1"].get("encoder")
    if encoder not in ge.ENCODER_SPECS:
        raise ValueError(f"Unknown compact encoder {encoder!r}")
    if ge.ENCODER_SPECS[encoder]["num_robots"] != len(files):
        raise ValueError(f"{encoder} expects {ge.ENCODER_SPECS[encoder]['num_robots']} robot(s), checkpoint has {len(files)}")
    cls = compact_agent_cls(algorithm, encoder)
    policies = {}
    for rid, (_, path) in files.items():
        p = cls().load(path)
        if metas[rid].get("robot_id") != rid:
            raise ValueError(f"{path} metadata robot_id is {metas[rid].get('robot_id')!r}")
        p.epsilon = 0.0
        p.alpha = float(metas[rid].get("alpha", p.alpha))
        p.gamma = float(metas[rid].get("gamma", p.gamma))
        policies[rid] = p
    pair_ids = {m.get("policy_pair_id") for m in metas.values()}
    if len(files) > 1 and (len(pair_ids) != 1 or None in pair_ids):
        if not (pair_ids == {None} and _is_certified_ft51b(ckpt)):
            raise ValueError("Paired checkpoint robots do not share one policy_pair_id")
        # ft51b predates pair ids; its pairing is pinned by the certified guided manifest (SHA-checked).
    return RobotPolicySet(policies), {"algorithm": algorithm, "encoder": encoder, "metas": metas,
                                      "num_robots": len(files)}


def make_ensemble(member_sets, strategy):
    """Per-robot EnsembleAgent over compatible members (same encoder and robot set)."""
    robots = [tuple(s.policies) for s in member_sets]
    encoders = {getattr(p, "compact_encoder", None) for s in member_sets for p in s.policies.values()}
    if len(set(robots)) != 1 or len(encoders) != 1 or None in encoders:
        raise ValueError(f"Incompatible ensemble members: robots={robots}, encoders={encoders}")
    return RobotPolicySet({rid: EnsembleAgent([s.policies[rid] for s in member_sets], strategy)
                           for rid in robots[0]})


# ----------------------------------------------------------------------------- episodes
def run_episode(policies, env, advisor, encoder, seed, difficulty, learn, eps=0.0):
    """One episode. SARSA learns on-policy: the next action is chosen before the update and executed next tick."""
    advisor.reset()
    env.reset(seed=seed, difficulty=difficulty)
    on_policy = learn and getattr(policies, "algorithm", None) == "sarsa"
    agree = total = 0
    m = Counter()
    returns = Counter()
    max_stall = {rid: 0 for rid in env.robot_ids}
    was_at_charger = {rid: False for rid in env.robot_ids}
    obs = {rid: ge.observe_with(encoder, env, rid, advisor) for rid in env.active_ids()}
    pending = {}
    while not env.done():
        actions = {}
        for rid in env.active_ids():
            s, advice = obs[rid]
            mask = env.valid_actions(rid)
            a = pending.pop(rid, None)
            if a is None or not mask[a]:
                a = policies.act_for(rid, s, mask, eps)
            actions[rid] = a
            total += 1
            agree += int(a == advice)
            m["idle_ticks"] += int(a == 4)
        result = env.step(actions)
        for ev in env.tick_events:
            t, msg = ev.get("type"), ev.get("message", "")
            if t == "collision":
                m["collision_robot_forklift" if "forklift" in msg else "collision_robot_robot"] += 1
            elif t == "robot_yield":
                m["reservation_conflicts_resolved"] += 1
        for rid in actions:
            rob = env.robots[rid]
            m["charge_ticks"] += int(actions[rid] == 5)
            at = rob.pos in CHARGERS and actions[rid] == 5
            if at and not was_at_charger[rid]:
                m["charging_sessions"] += 1
            was_at_charger[rid] = at
            max_stall[rid] = max(max_stall[rid], rob.no_progress_steps)
        new_obs = {}
        for rid, row in result.items():
            returns[rid] += row["reward"]
            done = task_terminal(row["terminated"], row["truncated"])
            if not done and env.robots[rid].status == "active":
                new_obs[rid] = ge.observe_with(encoder, env, rid, advisor)
            if learn:
                s, _ = obs[rid]
                r = row["reward"] + row["shaping"]
                if done:
                    policies.update_for(rid, s, actions[rid], r, None, True)
                else:
                    s2 = new_obs[rid][0]
                    mask2 = env.valid_actions(rid)
                    a2 = None
                    if on_policy:
                        a2 = policies.act_for(rid, s2, mask2, eps)
                        pending[rid] = a2
                    policies.update_for(rid, s, actions[rid], r, s2, False, mask2=mask2, a2=a2)
        obs = new_obs
    finished = {rid: env.robots[rid].status == "finished" for rid in env.robot_ids}
    outcomes = {rid: ("success" if finished[rid] else env.robots[rid].failure_reason or env.robots[rid].status)
                for rid in env.robot_ids}
    m["deliveries"] = sum(r.deliveries for r in env.robots.values())
    m["packages"] = env.cfg["num_packages_per_robot"] * len(env.robot_ids)
    m["deadlock_episode"] = int(any(v >= 25 for v in max_stall.values())
                                or any(o == "episode_step_limit_reached" for o in outcomes.values()))
    m["energy_failures"] = sum(1 for o in outcomes.values() if "batter" in str(o) or "deplet" in str(o))
    return {"seed": seed, "difficulty": difficulty, "success": all(finished.values()), "metrics": dict(m),
            "deliveries_by_robot": {rid: env.robots[rid].deliveries for rid in env.robot_ids},
            "robot_success_by_id": finished, "outcomes": outcomes, "returns": dict(returns),
            "agreement": agree / max(1, total), "steps": env.step_count}


# ----------------------------------------------------------------------------- training
def train(algorithm, num_robots, episodes, seed, out, alpha=0.1, gamma=0.99, eps_start=1.0, eps_end=0.02,
          schedule="easy,medium,hard", log_every=100, progress=None, should_stop=None, init_from=None):
    """Train a candidate into ``out`` (must not exist). Returns the saved metadata.

    ``init_from``: fine-tune a COPY of an existing checkpoint (loaded and SHA-validated);
    the source files are only read, never written.
    """
    if os.path.exists(out) and os.listdir(out):
        raise FileExistsError(f"Refusing to overwrite existing checkpoint directory {out}")
    encoder = ge.encoder_for(num_robots)
    parent = None
    if init_from:
        policies, info = load_policy_set(init_from)
        if info["algorithm"] != algorithm or info["encoder"] != encoder or info["num_robots"] != int(num_robots):
            raise ValueError("fine-tune source does not match algorithm/encoder/robot count")
        for p in policies.policies.values():
            p.alpha, p.gamma = alpha, gamma
        parent = {"checkpoint": os.path.basename(os.path.normpath(init_from)),
                  "sha256_by_robot": {rid: m.get("sha256") for rid, m in info["metas"].items()}}
    else:
        policies = make_policy_set(algorithm, num_robots, seed, alpha, gamma)
    levels = schedule.split(",")
    advisor = ge.RouteAdvisor()
    envs = {d: WarehouseEnv(num_robots, d, shaping=True, task_allocation="cost_balanced") for d in LEVELS}
    history, recent, t0 = [], defaultdict(list), time.time()
    stopped = False
    for ep in range(episodes):
        if should_stop is not None and should_stop():
            stopped = True
            break
        frac = ep / max(1, episodes - 1)
        eps = max(eps_end, eps_start * (1 - frac / 0.6)) if frac < 0.6 else eps_end
        policies.epsilon = eps
        diff = levels[ep % len(levels)]
        ep_seed = int(seed * 1_000_000 + 100_000 + ep)     # never overlaps evaluation ranges (< 1e6)
        row = run_episode(policies, envs[diff], advisor, encoder, ep_seed, diff, learn=True, eps=eps)
        recent[diff].append(row["success"])
        rec = {"episode": ep, "difficulty": diff, "epsilon": round(eps, 4), "success": row["success"],
               "agreement": round(row["agreement"], 4), "return": round(sum(row["returns"].values()), 2),
               "deliveries": row["metrics"]["deliveries"],
               "robot_success": {k: bool(v) for k, v in row["robot_success_by_id"].items()}}
        history.append(rec)
        if progress is not None:
            progress(ep + 1, episodes, rec, policies)
        if (ep + 1) % log_every == 0:
            rates = {d: round(float(np.mean(v[-30:])), 3) for d, v in recent.items()}
            print(f"ep {ep+1} eps={eps:.3f} recent={rates} rows={policies.q_table_size} {time.time()-t0:.0f}s", flush=True)
    os.makedirs(out, exist_ok=True)
    pair_id = uuid.uuid4().hex
    meta = {"training_episodes": len(history), "requested_episodes": episodes, "stopped_early": stopped,
            "training_seed": seed, "guided": True, "num_robots": int(num_robots),
            "policy_family": "compact", "variant": "solo" if int(num_robots) == 1 else "paired",
            "training_seed_formula": "seed*1e6+100000+episode", "difficulty_schedule": f"round-robin {schedule}",
            "epsilon_schedule": f"linear {eps_start} -> {eps_end} over first 60%, then constant",
            "alpha": alpha, "gamma": gamma, "reward": "environment reward + potential shaping (env.shaping=True)",
            "task_allocation_mode": "cost_balanced", "train_time_s": round(time.time() - t0, 1),
            "policy_pair_id": pair_id, "independent_policy": True}
    if parent:
        meta["fine_tuned_from"] = parent
    for rid, policy in policies.policies.items():
        policy.epsilon = 0.0
        policy.save(os.path.join(out, f"{algorithm}_{rid}.npz"), meta=dict(meta, robot_id=rid))
    with open(os.path.join(out, "training_history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f)
    return meta


# ----------------------------------------------------------------------------- evaluation
def load_splits():
    with open(SPLITS_PATH, encoding="utf-8") as f:
        return json.load(f)


def split_range(split_id):
    s = load_splits()["splits"][split_id]
    return int(s["start"]), int(s["per_level"])


def _build(spec):
    if spec["kind"] == "checkpoint":
        policies, info = load_policy_set(spec["ckpt"])
        return policies, info["encoder"], info["num_robots"]
    members = [load_policy_set(d)[0] for d in spec["members"]]
    ens = make_ensemble(members, spec["strategy"])
    enc = next(iter(members[0].policies.values())).compact_encoder
    return ens, enc, len(ens.policies)


def _eval_chunk(args):
    spec, difficulty, seeds = args
    policies, encoder, n_robots = _build(spec)
    env = WarehouseEnv(n_robots, difficulty, shaping=False, task_allocation="cost_balanced")
    advisor = ge.RouteAdvisor()
    rows = []
    for s in seeds:
        t = time.perf_counter()
        row = run_episode(policies, env, advisor, encoder, s, difficulty, learn=False, eps=0.0)
        row["wall_s"] = time.perf_counter() - t
        rows.append(row)
    return rows


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 4), round(c + h, 4))


def spec_identity(spec):
    from app.services.guided_registry import checkpoint_identity
    if spec["kind"] == "checkpoint":
        return checkpoint_identity(spec["ckpt"])
    return {"ensemble_strategy": spec["strategy"],
            "members": [checkpoint_identity(d) for d in spec["members"]]}


def summarize(rows_by_level, robot_ids):
    out = {}
    for d, r in rows_by_level.items():
        n = len(r)
        team = sum(x["success"] for x in r)
        lv = {"n": n, "team_count": team, "team": team / n, "team_ci95": wilson(team, n)}
        for rid in robot_ids:
            k = sum(x["robot_success_by_id"][rid] for x in r)
            lv.update({f"{rid}_count": k, rid: k / n, f"{rid}_ci95": wilson(k, n)})
        q = dict(sum((Counter(x["metrics"]) for x in r), Counter()))
        steps = sum(x["steps"] for x in r)
        lv.update({
            "fairness_gap_pp": (round(abs(lv["robot_1_count"] - lv["robot_2_count"]) / n * 100, 2)
                                if len(robot_ids) == 2 else None),
            "advice_agreement": float(np.mean([x["agreement"] for x in r])),
            "quality_totals": q,
            "avg_return": float(np.mean([sum(x["returns"].values()) for x in r])),
            "deliveries_per_episode": float(np.mean([x["metrics"]["deliveries"] for x in r])),
            "delivery_completion": q.get("deliveries", 0) / max(1, q.get("packages", 0)),
            "throughput_deliveries_per_100_steps": 100 * q.get("deliveries", 0) / max(1, steps),
            "deliveries_by_robot": {rid: int(sum(x["deliveries_by_robot"][rid] for x in r)) for rid in robot_ids},
            "collisions": q.get("collision_robot_forklift", 0) + q.get("collision_robot_robot", 0),
            "deadlock_episodes": q.get("deadlock_episode", 0),
            "energy_failures": q.get("energy_failures", 0),
            "idle_ticks_per_episode": q.get("idle_ticks", 0) / n,
            "reservation_conflicts_resolved": q.get("reservation_conflicts_resolved", 0),
            "mean_steps": steps / n,
            "inference_ms_per_episode": 1000 * float(np.mean([x["wall_s"] for x in r])),
            "failures": {f"{k[0]}:{k[1]}": v for k, v in Counter(
                (rid, o) for x in r for rid, o in x["outcomes"].items() if o != "success").items()},
            "failing_seeds": sorted(x["seed"] for x in r if not x["success"]),
        })
        out[d] = lv
    return out


def evaluate(spec, split_id=None, start=None, n=None, levels=LEVELS, workers=6):
    if split_id is not None:
        start, n = split_range(split_id)
    identity = spec_identity(spec)
    _, _, n_robots = _build(spec)
    jobs = [(spec, d, list(range(start + i, start + n, workers))) for d in levels for i in range(workers)]
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers) as pool:
            chunks = pool.map(_eval_chunk, jobs)
    else:
        chunks = [_eval_chunk(j) for j in jobs]
    if spec_identity(spec) != identity:
        raise RuntimeError("Checkpoint files changed during evaluation; report discarded")
    rows = defaultdict(list)
    for (_, d, _), chunk in zip(jobs, chunks):
        rows[d] += chunk
    robot_ids = robot_ids_for(n_robots)
    return {"policy_spec": {k: v for k, v in spec.items()}, "num_robots": n_robots,
            "seed_start": start, "seed_end": start + n - 1, "episodes_per_level": n,
            "seed_split": split_id or ("final_holdout" if start >= 990000 else "development"),
            "evaluation_mode": "greedy epsilon=0, learn=False", "checkpoint_identity": identity,
            "levels": summarize({d: rows[d] for d in levels}, robot_ids)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "finetune", "eval"])
    ap.add_argument("--from", dest="init_from")
    ap.add_argument("--algorithm", choices=sorted(ALGORITHMS))
    ap.add_argument("--robots", type=int, choices=[1, 2], default=2)
    ap.add_argument("--episodes", type=int, default=1800)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out")
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--eps-start", type=float, default=1.0)
    ap.add_argument("--eps-end", type=float, default=0.02)
    ap.add_argument("--schedule", default="easy,medium,hard")
    ap.add_argument("--ckpt")
    ap.add_argument("--ensemble", choices=["q_average", "majority_vote"])
    ap.add_argument("--members")
    ap.add_argument("--split")
    ap.add_argument("--start", type=int)
    ap.add_argument("--n", type=int)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--report")
    a = ap.parse_args(argv)
    if a.mode in ("train", "finetune"):
        if a.mode == "finetune":
            _, info = load_policy_set(a.init_from)
            a.algorithm, a.robots = info["algorithm"], info["num_robots"]
        meta = train(a.algorithm, a.robots, a.episodes, a.seed, a.out, alpha=a.alpha, gamma=a.gamma,
                     eps_start=a.eps_start, eps_end=a.eps_end, schedule=a.schedule,
                     init_from=a.init_from if a.mode == "finetune" else None)
        print(json.dumps({"out": a.out, **meta}))
        return
    spec = ({"kind": "ensemble", "strategy": a.ensemble, "members": a.members.split(",")} if a.ensemble
            else {"kind": "checkpoint", "ckpt": a.ckpt})
    rep = evaluate(spec, split_id=a.split, start=a.start, n=a.n, workers=a.workers)
    text = json.dumps(rep, indent=2)
    if a.report:
        with open(a.report, "w", encoding="utf-8") as f:
            f.write(text)
    print(json.dumps({d: (v["team_count"], v["n"]) for d, v in rep["levels"].items()}))


if __name__ == "__main__":
    main()
