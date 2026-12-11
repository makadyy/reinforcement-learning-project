"""Training and evaluation of the se-2.0-guided tabular RL policy (Expected SARSA).

The learned policy picks every primitive action itself (epsilon-greedy during
training, greedy at evaluation) from its own Q-table over the se-2.0-guided
state. The route advisor only contributes one observation feature; nothing
overrides the chosen action. Evaluation reports advice-agreement so the
dependence on the engineered feature is visible.

Usage (from backend/):
  python -m app.training.guided_rl train --episodes 600 --seed 1 --out data/checkpoints/guided_run1
  python -m app.training.guided_rl eval  --ckpt data/checkpoints/guided_run1 --start 990000 --n 500
  python -m app.training.guided_rl train --unguided ...   (ablation)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import uuid
from collections import Counter, defaultdict

import numpy as np

from app.algorithms.agents import ExpectedSARSA, RobotPolicySet, task_terminal
from app.environment import guided_encoder as ge
from app.environment.env import WarehouseEnv
from app.environment.layout import CHARGERS

ROBOT_IDS = ("robot_1", "robot_2")
LEVELS = ("easy", "medium", "hard")


class GuidedExpectedSARSA(ExpectedSARSA):
    encoder_version = ge.GUIDED_ENCODER_VERSION

    def encoder_signature(self):
        return {"encoder": self.encoder_version, "state_radices": list(ge.GUIDED_RADICES),
                "state_feature_order": list(ge.GUIDED_FEATURE_ORDER),
                "theoretical_state_space": ge.GUIDED_STATE_SPACE}


class UnguidedExpectedSARSA(GuidedExpectedSARSA):
    encoder_version = ge.UNGUIDED_ENCODER_VERSION


def make_policies(seed, guided=True, alpha=0.1, gamma=0.99):
    cls = GuidedExpectedSARSA if guided else UnguidedExpectedSARSA
    return RobotPolicySet({rid: cls(alpha=alpha, gamma=gamma, epsilon=1.0,
                                    seed=seed + (1009 if rid == "robot_2" else 0))
                           for rid in ROBOT_IDS})


def run_episode(policies, env, advisor, seed, difficulty, learn, eps=0.0, guided=True):
    advisor.reset()
    env.reset(seed=seed, difficulty=difficulty)
    agree = total = 0
    m = Counter()          # quality metrics (see evaluate())
    max_stall = {rid: 0 for rid in env.robot_ids}
    was_at_charger = {rid: False for rid in env.robot_ids}
    obs = {}
    for rid in env.active_ids():
        obs[rid] = ge.observe(env, rid, advisor, guided)
    while not env.done():
        actions, masks = {}, {}
        for rid in env.active_ids():
            s, advice = obs[rid]
            mask = env.valid_actions(rid)
            masks[rid] = mask
            a = policies.act_for(rid, s, mask, eps)
            actions[rid] = a
            total += 1
            agree += int(a == advice)
        result = env.step(actions)
        for ev in env.tick_events:
            t, msg = ev.get("type"), ev.get("message", "")
            if t == "collision":
                m["collision_robot_forklift" if "forklift" in msg else "collision_robot_robot"] += 1
            elif t == "robot_yield":
                m["prevented_robot_conflicts"] += 1
        for rid in actions:
            m["charge_ticks"] += int(actions[rid] == 5)
            rob = env.robots[rid]
            at = rob.pos in CHARGERS and actions[rid] == 5
            if at and not was_at_charger[rid]:
                m["charging_sessions"] += 1
            was_at_charger[rid] = at
            max_stall[rid] = max(max_stall[rid], rob.no_progress_steps)
        new_obs = {}
        for rid, row in result.items():
            done = task_terminal(row["terminated"], row["truncated"])
            if not done and env.robots[rid].status == "active":
                new_obs[rid] = ge.observe(env, rid, advisor, guided)
            if learn:
                s, _ = obs[rid]
                r = row["reward"] + row["shaping"]
                if done:
                    policies.update_for(rid, s, actions[rid], r, None, True)
                else:
                    s2 = new_obs[rid][0]
                    policies.update_for(rid, s, actions[rid], r, s2, False,
                                        mask2=env.valid_actions(rid))
        obs = new_obs
    finished = {rid: env.robots[rid].status == "finished" for rid in env.robot_ids}
    outcomes = {rid: ("success" if env.robots[rid].status == "finished"
                      else env.robots[rid].failure_reason or env.robots[rid].status) for rid in env.robot_ids}
    m["deliveries"] = sum(r.deliveries for r in env.robots.values())
    m["packages"] = env.cfg["num_packages_per_robot"] * len(env.robot_ids)
    m["deadlock_episode"] = int(any(v >= 25 for v in max_stall.values())
                                or any(o == "episode_step_limit_reached" for o in outcomes.values()))
    return {"seed": seed, "difficulty": difficulty, "success": all(finished.values()), "metrics": dict(m),
            "deliveries_by_robot": {rid: env.robots[rid].deliveries for rid in env.robot_ids},
            "robot_success_by_id": finished, "outcomes": outcomes,
            "agreement": agree / max(1, total), "steps": env.step_count}


def train(episodes, seed, out, guided=True, eps_end=0.02, log_every=100, eps_start=1.0, alpha=0.1,
          init=None, schedule="easy,medium,hard", gamma=0.99):
    if init:
        policies, guided = load_policies(init)
        for p in policies.policies.values():
            p.rng = np.random.default_rng(seed + (1009 if p is policies.policies['robot_2'] else 0))
    else:
        policies = make_policies(seed, guided)
    for p in policies.policies.values():
        p.alpha = alpha
        p.gamma = gamma   # must equal REWARD['shaping_gamma'] for policy-invariant shaping (Ng et al. 1999)
    levels = schedule.split(",")
    advisor = ge.RouteAdvisor()
    envs = {d: WarehouseEnv(2, d, shaping=True, task_allocation="cost_balanced") for d in LEVELS}
    history, recent = [], defaultdict(list)
    t0 = time.time()
    for ep in range(episodes):
        frac = ep / max(1, episodes - 1)
        eps = max(eps_end, eps_start * (1 - frac / 0.6)) if frac < 0.6 else eps_end
        for p in policies.policies.values():
            p.epsilon = eps
        diff = levels[ep % len(levels)]
        ep_seed = int(seed * 1_000_000 + 100_000 + ep)          # training seeds never overlap eval seeds
        row = run_episode(policies, envs[diff], advisor, ep_seed, diff, learn=True, eps=eps, guided=guided)
        recent[diff].append(row["success"])
        history.append({"episode": ep, "difficulty": diff, "epsilon": round(eps, 4),
                        "success": row["success"], "agreement": round(row["agreement"], 4)})
        if (ep + 1) % log_every == 0:
            rates = {d: round(float(np.mean(v[-30:])), 3) for d, v in recent.items()}
            print(f"ep {ep+1} eps={eps:.3f} recent={rates} agree={row['agreement']:.2f} "
                  f"rows={policies.q_table_size if not callable(policies.q_table_size) else policies.q_table_size()} "
                  f"{time.time()-t0:.0f}s", flush=True)
    os.makedirs(out, exist_ok=True)
    meta = {"training_episodes": episodes, "training_seed": seed, "guided": guided,
            "training_seed_formula": "seed*1e6+100000+episode", "difficulty_schedule": f"round-robin {schedule}",
            "epsilon_schedule": f"linear {eps_start} -> {eps_end} over first 60%, then constant",
            "parent_checkpoint": init, "alpha": alpha, "gamma": gamma, "reward": "environment reward + potential shaping (env.shaping=True)",
            "task_allocation_mode": "cost_balanced"}
    # One pair id shared by both robot tables; the live registry requires it.
    pair_id = uuid.uuid4().hex
    for rid, policy in policies.policies.items():
        policy.epsilon = 0.0
        policy.save(os.path.join(out, f"expected_sarsa_{rid}.npz"),
                    meta=dict(meta, robot_id=rid, policy_pair_id=pair_id, independent_policy=True))
    with open(os.path.join(out, "training_history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f)
    return policies


def load_policies(ckpt):
    with open(os.path.join(ckpt, "expected_sarsa_robot_1.json"), encoding="utf-8") as f:
        guided = json.load(f).get("encoder") == ge.GUIDED_ENCODER_VERSION
    policies = make_policies(0, guided)
    for rid, p in policies.policies.items():
        p.load(os.path.join(ckpt, f"expected_sarsa_{rid}.npz"))
        p.epsilon = 0.0
    return policies, guided


def _eval_chunk(args):
    ckpt, difficulty, seeds = args
    policies, guided = load_policies(ckpt)
    env = WarehouseEnv(2, difficulty, shaping=False, task_allocation="cost_balanced")
    advisor = ge.RouteAdvisor()
    return [run_episode(policies, env, advisor, s, difficulty, learn=False, eps=0.0, guided=guided) for s in seeds]


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 4), round(c + h, 4))


def evaluate(ckpt, start, n, levels=LEVELS, workers=8):
    from multiprocessing import Pool
    from app.services.guided_registry import checkpoint_identity
    identity = checkpoint_identity(ckpt)          # binds the report to these exact two files
    jobs = [(ckpt, d, list(range(start + i, start + n, workers))) for d in levels for i in range(workers)]
    with Pool(workers) as pool:
        chunks = pool.map(_eval_chunk, jobs)
    if checkpoint_identity(ckpt) != identity:
        raise RuntimeError("Checkpoint files changed during evaluation; report discarded")
    rows = defaultdict(list)
    for (_, d, _), chunk in zip(jobs, chunks):
        rows[d] += chunk
    report = {"checkpoint": ckpt, "seed_start": start, "seed_end": start + n - 1, "episodes_per_level": n,
              "seed_split": "final_holdout" if start >= 990000 else "development",
              "evaluation_mode": "greedy epsilon=0, learn=False",
              "checkpoint_identity": identity, "levels": {}}
    for d in levels:
        r = rows[d]
        team = sum(x["success"] for x in r)
        r1 = sum(x["robot_success_by_id"]["robot_1"] for x in r)
        r2 = sum(x["robot_success_by_id"]["robot_2"] for x in r)
        fails = Counter((rid, o) for x in r for rid, o in x["outcomes"].items() if o != "success")
        report["levels"][d] = {
            "team": team / len(r), "team_ci95": wilson(team, len(r)),
            "robot_1": r1 / len(r), "robot_1_ci95": wilson(r1, len(r)),
            "robot_2": r2 / len(r), "robot_2_ci95": wilson(r2, len(r)),
            "team_count": team, "robot_1_count": r1, "robot_2_count": r2, "n": len(r),
            "fairness_gap_pp": round(abs(r1 - r2) / len(r) * 100, 2),
            "advice_agreement": float(np.mean([x["agreement"] for x in r])),
            "quality_totals": dict(sum((Counter(x["metrics"]) for x in r), Counter())),
            "deliveries_per_episode": float(np.mean([x["metrics"]["deliveries"] for x in r])),
            "delivery_completion": float(sum(x["metrics"]["deliveries"] for x in r) / max(1, sum(x["metrics"]["packages"] for x in r))),
            "deliveries_by_robot": {rid: int(sum(x["deliveries_by_robot"][rid] for x in r)) for rid in ROBOT_IDS},
            "mean_steps": float(np.mean([x["steps"] for x in r])),
            "failures": {f"{k[0]}:{k[1]}": v for k, v in fails.items()},
            "failing_seeds": sorted(x["seed"] for x in r if not x["success"]),
        }
    return report


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "eval"])
    ap.add_argument("--episodes", type=int, default=600)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out")
    ap.add_argument("--unguided", action="store_true")
    ap.add_argument("--ckpt")
    ap.add_argument("--start", type=int, default=990000)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--report")
    ap.add_argument("--init")
    ap.add_argument("--eps-start", type=float, default=1.0)
    ap.add_argument("--eps-end", type=float, default=0.02)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--schedule", default="easy,medium,hard")
    a = ap.parse_args(argv)
    if a.mode == "train":
        train(a.episodes, a.seed, a.out, guided=not a.unguided, eps_start=a.eps_start, eps_end=a.eps_end,
              alpha=a.alpha, init=a.init, schedule=a.schedule, gamma=a.gamma)
    else:
        rep = evaluate(a.ckpt, a.start, a.n)
        text = json.dumps(rep, indent=2)
        print(text)
        if a.report:
            with open(a.report, "w", encoding="utf-8") as f:
                f.write(text)


if __name__ == "__main__":
    main()
