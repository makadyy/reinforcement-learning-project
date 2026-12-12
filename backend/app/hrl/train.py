"""Trainer / evaluator for the hierarchical SMDP policy.

  python -m app.hrl.train train --robots 1|2 --episodes N --seed S --out DIR
  python -m app.hrl.train eval  --ckpt DIR --start S --n N --report FILE [--workers K]

Training seeds: seed*1_000_000 + 100_000 + episode (never overlap evaluation ranges).
Seed protocol: development 960000-960199; HRL final holdout 991000-991499;
990000-990499 is reserved for the flat-policy holdout and refused here.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import uuid
from collections import Counter, defaultdict

import numpy as np

from app.environment.env import WarehouseEnv
from app.environment.layout import CHARGERS
from app.training.guided_rl import wilson
from .options import OPTION_NAMES
from .policy import HierarchicalPolicySet, checkpoint_identity

LEVELS = ("easy", "medium", "hard")
ROBOT_IDS = ("robot_1", "robot_2")
RESERVED_FLAT_HOLDOUT = (990000, 990499)


def seed_split(start, n):
    end = start + n - 1
    if not (end < RESERVED_FLAT_HOLDOUT[0] or start > RESERVED_FLAT_HOLDOUT[1]):
        raise ValueError("seeds 990000-990499 are reserved and must not be used by HRL")
    if 960000 <= start and end <= 960199:
        return "development"
    if 991000 <= start and end <= 991499:
        return "final_holdout"
    return "other"


def run_episode(policy, env, seed, difficulty, learn, eps=0.0, worker_eps=None):
    env.reset(seed=seed, difficulty=difficulty)
    policy.reset_episode(env)
    m = Counter()
    max_stall = {rid: 0 for rid in env.robot_ids}
    min_team_dist = None
    while not env.done():
        actions = policy.act_all(env, eps=eps, worker_eps=worker_eps)
        result = env.step(actions)
        policy.observe_transition(env, actions, result, learn=learn)
        for ev in env.tick_events:
            t, msg = ev.get("type"), ev.get("message", "")
            if t == "collision":
                m["collision_robot_forklift" if "forklift" in msg else "collision_robot_robot"] += 1
            elif t == "robot_yield":
                m["robot_yield_events"] += 1
            elif t == "deadline_missed":
                m["deadline_missed"] += 1
        for rid, a in actions.items():
            m["charge_ticks"] += int(a == 5)
            max_stall[rid] = max(max_stall[rid], env.robots[rid].no_progress_steps)
        if len(env.robot_ids) == 2:
            a, b = (env.robots[r] for r in env.robot_ids)
            if a.status == "active" and b.status == "active":
                d = abs(a.pos[0] - b.pos[0]) + abs(a.pos[1] - b.pos[1])
                min_team_dist = d if min_team_dist is None else min(min_team_dist, d)
                m["ticks_adjacent"] += int(d <= 1)
    outcomes = {rid: ("success" if env.robots[rid].status == "finished"
                      else env.robots[rid].failure_reason or env.robots[rid].status) for rid in env.robot_ids}
    finished = {rid: o == "success" for rid, o in outcomes.items()}
    m["deliveries"] = sum(r.deliveries for r in env.robots.values())
    m["packages"] = env.cfg["num_packages_per_robot"] * len(env.robot_ids)
    m["invalid_actions"] = sum(r.invalid_actions for r in env.robots.values())
    m["energy_failures"] = sum(1 for r in env.robots.values() if r.status == "depleted")
    m["deadlock_episode"] = int(any(v >= 25 for v in max_stall.values())
                                or any(o == "episode_step_limit_reached" for o in outcomes.values()))
    opt_counts, durations, terms = Counter(), defaultdict(list), Counter()
    for rid in env.robot_ids:
        st = policy.episode_stats[rid]
        opt_counts.update(st["option_counts"])
        for k, v in st["durations"].items():
            durations[k] += v
        terms.update(st["terminations"])
    return {"seed": seed, "difficulty": difficulty, "success": all(finished.values()), "metrics": dict(m),
            "robot_success_by_id": finished, "outcomes": outcomes, "steps": env.step_count,
            "deliveries_by_robot": {rid: env.robots[rid].deliveries for rid in env.robot_ids},
            "option_counts": dict(opt_counts), "option_durations": dict(durations),
            "terminations": dict(terms), "min_team_distance": min_team_dist}


def train(robots, episodes, seed, out, eps_start=0.5, eps_end=0.02, decay_frac=0.6, schedule="easy,medium,hard",
          log_every=50, hyper=None, init=None, log_file=None):
    robot_ids = list(ROBOT_IDS[:robots])
    policy = HierarchicalPolicySet.load(init) if init else HierarchicalPolicySet(robot_ids, seed, hyper)
    if init:
        policy.seed = seed
        policy.hyper.update(hyper or {})
    levels = schedule.split(",")
    envs = {d: WarehouseEnv(robots, d, shaping=True, task_allocation="cost_balanced") for d in LEVELS}
    history, recent = [], defaultdict(list)
    t0 = time.time()
    log = open(log_file, "a", encoding="utf-8") if log_file else None
    for ep in range(episodes):
        frac = ep / max(1, episodes - 1)
        eps = eps_end + (eps_start - eps_end) * max(0.0, 1 - frac / decay_frac)
        diff = levels[ep % len(levels)]
        ep_seed = int(seed * 1_000_000 + 100_000 + ep)
        row = run_episode(policy, envs[diff], ep_seed, diff, learn=True, eps=eps)
        recent[diff].append(row["success"])
        history.append({"episode": ep, "seed": ep_seed, "difficulty": diff, "epsilon": round(eps, 4),
                        "success": row["success"], "steps": row["steps"],
                        "deliveries": row["metrics"]["deliveries"], "option_counts": row["option_counts"],
                        "mean_option_duration": {k: round(float(np.mean(v)), 2)
                                                 for k, v in row["option_durations"].items() if v}})
        if (ep + 1) % log_every == 0:
            rates = {d: round(float(np.mean(v[-50:])), 3) for d, v in recent.items()}
            msg = (f"ep {ep+1} eps={eps:.3f} recent50={rates} opts={row['option_counts']} "
                   f"mgr_upd={sum(policy.manager_updates.values())} wkr_upd={sum(policy.worker_updates.values())} "
                   f"{time.time()-t0:.0f}s")
            print(msg, flush=True)
            if log:
                log.write(msg + "\n")
                log.flush()
    os.makedirs(out, exist_ok=True)
    meta = {"training_episodes": episodes, "training_seed": seed,
            "training_seed_formula": "seed*1_000_000+100_000+episode",
            "difficulty_schedule": f"round-robin {schedule}",
            "epsilon_schedule": f"linear {eps_start} -> {eps_end} over first {decay_frac:.0%}, then constant "
                                f"(manager and worker)",
            "parent_checkpoint": init, "task_allocation_mode": "cost_balanced",
            "manager_reward": "r_env(own) + potential shaping(own) + team_share * r_env(teammates)",
            "training_wall_seconds": round(time.time() - t0, 1),
            "policy_pair_id": uuid.uuid4().hex}
    policy.save(out, meta)
    with open(os.path.join(out, "training_history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f)
    if log:
        log.close()
    return policy


def _eval_chunk(args):
    ckpt, difficulty, seeds = args
    policy = HierarchicalPolicySet.load(ckpt)
    env = WarehouseEnv(len(policy.robot_ids), difficulty, shaping=False, task_allocation="cost_balanced")
    return [run_episode(policy, env, s, difficulty, learn=False, eps=0.0) for s in seeds]


def evaluate(ckpt, start, n, levels=LEVELS, workers=3):
    split = seed_split(start, n)
    identity = checkpoint_identity(ckpt)
    policy = HierarchicalPolicySet.load(ckpt)     # verifies every SHA before spending compute
    robot_ids = policy.robot_ids
    jobs = [(ckpt, d, list(range(start + i, start + n, workers))) for d in levels for i in range(workers)]
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers) as pool:
            chunks = pool.map(_eval_chunk, jobs)
    else:
        chunks = [_eval_chunk(j) for j in jobs]
    if checkpoint_identity(ckpt) != identity:
        raise RuntimeError("Checkpoint files changed during evaluation; report discarded")
    rows = defaultdict(list)
    for (_, d, _), chunk in zip(jobs, chunks):
        rows[d] += chunk
    report = {"checkpoint": ckpt, "algorithm": policy.algorithm, "encoder": policy.encoder,
              "options_version": policy.options_version, "robot_ids": robot_ids,
              "seed_start": start, "seed_end": start + n - 1, "episodes_per_level": n, "seed_split": split,
              "evaluation_mode": "greedy eps=0 (manager and worker), learn=False",
              "checkpoint_identity": identity,
              "training_update_counts": {"manager_updates": policy.meta.get("manager_updates"),
                                         "worker_updates": policy.meta.get("worker_updates")},
              "levels": {}}
    for d in levels:
        r = sorted(rows[d], key=lambda x: x["seed"])
        k = len(r)
        team = sum(x["success"] for x in r)
        lvl = {"n": k, "team_count": team, "team": team / k, "team_ci95": wilson(team, k)}
        for rid in robot_ids:
            c = sum(x["robot_success_by_id"][rid] for x in r)
            lvl[f"{rid}_count"], lvl[rid], lvl[f"{rid}_ci95"] = c, c / k, wilson(c, k)
        totals = sum((Counter(x["metrics"]) for x in r), Counter())
        counts = sum((Counter(x["option_counts"]) for x in r), Counter())
        durs = defaultdict(list)
        for x in r:
            for name, v in x["option_durations"].items():
                durs[name] += v
        terms = sum((Counter(x["terminations"]) for x in r), Counter())
        fails = Counter(f"{rid}:{o}" for x in r for rid, o in x["outcomes"].items() if o != "success")
        lvl.update({
            "deliveries_per_episode": float(np.mean([x["metrics"]["deliveries"] for x in r])),
            "delivery_completion": float(totals["deliveries"] / max(1, totals["packages"])),
            "deliveries_by_robot": {rid: int(sum(x["deliveries_by_robot"][rid] for x in r)) for rid in robot_ids},
            "collisions": int(totals["collision_robot_forklift"] + totals["collision_robot_robot"]),
            "collision_robot_forklift": int(totals["collision_robot_forklift"]),
            "collision_robot_robot": int(totals["collision_robot_robot"]),
            "deadlock_episodes": int(totals["deadlock_episode"]),
            "energy_failures": int(totals["energy_failures"]),
            "invalid_actions": int(totals["invalid_actions"]),
            "deadline_missed": int(totals["deadline_missed"]),
            "mean_steps": float(np.mean([x["steps"] for x in r])),
            "option_usage_counts": {name: int(counts.get(name, 0)) for name in OPTION_NAMES},
            "mean_option_duration": {name: (round(float(np.mean(durs[name])), 3) if durs[name] else None)
                                     for name in OPTION_NAMES},
            "option_terminations": dict(sorted(terms.items())),
            "manager_updates": 0, "worker_updates": 0,          # greedy evaluation never learns
            "failures": dict(fails),
            "failing_seeds": [x["seed"] for x in r if not x["success"]],
        })
        if len(robot_ids) == 2:
            md = [x["min_team_distance"] for x in r if x["min_team_distance"] is not None]
            lvl["coordination"] = {
                "robot_yield_events": int(totals["robot_yield_events"]),
                "yield_option_uses": int(counts.get("YIELD", 0)),
                "ticks_adjacent": int(totals["ticks_adjacent"]),
                "mean_min_team_distance": float(np.mean(md)) if md else None,
                "fairness_gap_pp": round(abs(lvl["robot_1_count"] - lvl["robot_2_count"]) / k * 100, 2),
            }
        report["levels"][d] = lvl
    return report


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "eval"])
    ap.add_argument("--robots", type=int, choices=[1, 2], default=1)
    ap.add_argument("--episodes", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out")
    ap.add_argument("--init")
    ap.add_argument("--eps-start", type=float, default=0.5)
    ap.add_argument("--eps-end", type=float, default=0.02)
    ap.add_argument("--decay-frac", type=float, default=0.6)
    ap.add_argument("--schedule", default="easy,medium,hard")
    ap.add_argument("--alpha-manager", type=float)
    ap.add_argument("--alpha-worker", type=float)
    ap.add_argument("--team-share", type=float)
    ap.add_argument("--log-file")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--ckpt")
    ap.add_argument("--start", type=int, default=960000)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--report")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args(argv)
    if a.mode == "train":
        if not a.out:
            ap.error("--out is required for train")
        hyper = {k: v for k, v in (("alpha_manager", a.alpha_manager), ("alpha_worker", a.alpha_worker),
                                   ("team_share", a.team_share)) if v is not None}
        train(a.robots, a.episodes, a.seed, a.out, eps_start=a.eps_start, eps_end=a.eps_end,
              decay_frac=a.decay_frac, schedule=a.schedule, hyper=hyper, init=a.init, log_file=a.log_file, log_every=a.log_every)
    else:
        if not a.ckpt:
            ap.error("--ckpt is required for eval")
        rep = evaluate(a.ckpt, a.start, a.n, workers=a.workers)
        text = json.dumps(rep, indent=2)
        summary = {d: (v["team_count"], v["n"], v["team_ci95"]) for d, v in rep["levels"].items()}
        print(json.dumps(summary), flush=True)
        if a.report:
            with open(a.report, "w", encoding="utf-8") as f:
                f.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
