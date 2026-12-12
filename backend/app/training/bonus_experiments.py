"""Controlled bonus experiments on DEVELOPMENT seeds only (never the final holdouts).

  online   -- frozen policy vs an isolated online-learning child on the identical seed sequence.
  adaptive -- fixed difficulty vs AdaptiveDifficultyController on the identical seed sequence.

Both run sequential episodes (online learning and adaptation depend on order), write a
JSON report with Wilson 95% CIs and verify that the parent checkpoint files are unchanged.

  cd backend
  python -m app.training.bonus_experiments online   --ckpt ../experiments/omnistock_rl/checkpoints/X --episodes 150
  python -m app.training.bonus_experiments adaptive --ckpt ../experiments/omnistock_rl/checkpoints/X --episodes 150
  (--ensemble majority_vote --members a,b,c instead of --ckpt for ensembles)
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import time
from datetime import datetime, timezone

import numpy as np

from app.environment import guided_encoder as ge
from app.environment.env import WarehouseEnv
from app.services.adaptive import AdaptiveDifficultyController
from app.services.model_registry import runtime_fingerprint
from app.training import compact_rl

OUT_DIR = os.path.join(compact_rl.EXPERIMENTS, "bonus")


def _sha_files(spec):
    paths = []
    for ck in ([spec["ckpt"]] if spec["kind"] == "checkpoint" else spec["members"]):
        paths += [os.path.join(ck, f) for f in sorted(os.listdir(ck)) if f.endswith((".npz", ".json"))]
    out = {}
    for p in paths:
        with open(p, "rb") as f:
            out[os.path.relpath(p, compact_rl.EXPERIMENTS).replace(os.sep, "/")] = hashlib.sha256(f.read()).hexdigest()
    return out


def _block(rows):
    k, n = sum(r["success"] for r in rows), len(rows)
    comp = [r["metrics"]["deliveries"] / max(1, r["metrics"]["packages"]) for r in rows]
    return {"episodes": n, "team_success": k, "team_success_rate": k / max(1, n),
            "team_ci95": compact_rl.wilson(k, n), "avg_return": float(np.mean([sum(r["returns"].values()) for r in rows])),
            "avg_completion": float(np.mean(comp)), "avg_steps": float(np.mean([r["steps"] for r in rows])),
            "collisions": int(sum(r["metrics"].get("collision_robot_robot", 0) + r["metrics"].get("collision_robot_forklift", 0)
                                  for r in rows))}


def _seeds(n):
    start, per_level = compact_rl.split_range("development")
    if n > per_level:
        raise ValueError(f"development split has {per_level} seeds per level")
    return [start + i for i in range(n)]


def online_vs_fixed(spec, episodes, difficulty="medium", eps=0.02, blocks=3):
    policies, encoder, n_robots = compact_rl._build(spec)
    before = _sha_files(spec)
    parent_fp = runtime_fingerprint(policies)
    seeds = _seeds(episodes)
    env = WarehouseEnv(n_robots, difficulty, shaping=True, task_allocation="cost_balanced")
    adv = ge.RouteAdvisor()
    t0 = time.time()
    fixed = [compact_rl.run_episode(policies, env, adv, encoder, s, difficulty, learn=False) for s in seeds]
    child = copy.deepcopy(policies)
    online = [compact_rl.run_episode(child, env, adv, encoder, s, difficulty, learn=True, eps=eps) for s in seeds]
    # Re-evaluate the learned child greedily on the SAME seeds (after learning).
    after_learning = [compact_rl.run_episode(child, env, adv, encoder, s, difficulty, learn=False) for s in seeds]
    child_fp = runtime_fingerprint(child)
    after = _sha_files(spec)
    size = max(1, episodes // blocks)
    return {"experiment": "online_vs_fixed", "seed_split": "development", "seeds": [seeds[0], seeds[-1]],
            "difficulty": difficulty, "online_epsilon": eps, "policy_spec": compact_rl.spec_identity(spec),
            "num_robots": n_robots, "encoder": encoder,
            "fixed": _block(fixed), "online_during_learning": _block(online),
            "online_child_greedy_after_learning": _block(after_learning),
            "online_blocks": [_block(online[i:i + size]) for i in range(0, episodes, size)],
            "parent_fingerprint": parent_fp, "child_fingerprint": child_fp,
            "child_weights_differ_from_parent": child_fp != parent_fp,
            "parent_files_unchanged": before == after, "parent_file_sha256": before,
            "elapsed_s": round(time.time() - t0, 1), "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "note": "Sequential, order-dependent run on development seeds. The child is in memory only; parent files are hashed before and after."}


def fixed_vs_adaptive(spec, episodes, fixed_level="medium", start_level="easy"):
    policies, encoder, n_robots = compact_rl._build(spec)
    before = _sha_files(spec)
    seeds = _seeds(episodes)
    adv = ge.RouteAdvisor()
    env = WarehouseEnv(n_robots, fixed_level, shaping=True, task_allocation="cost_balanced")
    t0 = time.time()
    fixed = [compact_rl.run_episode(policies, env, adv, encoder, s, fixed_level, learn=False) for s in seeds]
    ctl = AdaptiveDifficultyController()
    level, adaptive, levels = start_level, [], []
    for s in seeds:
        row = compact_rl.run_episode(policies, env, adv, encoder, s, level, learn=False)
        adaptive.append(row)
        levels.append(level)
        comp = row["metrics"]["deliveries"] / max(1, row["metrics"]["packages"])
        nxt = ctl.record(level, row["success"], sum(row["returns"].values()), comp)
        if nxt is not None:
            level = nxt                      # applies to the NEXT episode only
    after = _sha_files(spec)
    return {"experiment": "fixed_vs_adaptive", "seed_split": "development", "seeds": [seeds[0], seeds[-1]],
            "policy_spec": compact_rl.spec_identity(spec), "num_robots": n_robots, "encoder": encoder,
            "fixed_level": fixed_level, "adaptive_start_level": start_level,
            "controller": {k: getattr(ctl, k) for k in ("window", "min_observations", "cooldown", "up_success",
                                                         "up_completion", "down_success", "down_completion")},
            "fixed": _block(fixed), "adaptive": _block(adaptive),
            "adaptive_by_level": {lv: _block([r for r, l in zip(adaptive, levels) if l == lv])
                                  for lv in ("easy", "medium", "hard") if lv in levels},
            "adaptive_level_counts": {lv: levels.count(lv) for lv in ("easy", "medium", "hard")},
            "adaptive_transitions": ctl.transitions, "adaptive_level_sequence": levels,
            "parent_files_unchanged": before == after,
            "elapsed_s": round(time.time() - t0, 1), "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "note": "Same policy, same seed sequence; adaptive changes apply only between episodes."}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment", choices=["online", "adaptive"])
    ap.add_argument("--ckpt")
    ap.add_argument("--ensemble", choices=["q_average", "majority_vote"])
    ap.add_argument("--members")
    ap.add_argument("--episodes", type=int, default=150)
    ap.add_argument("--difficulty", default="medium")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    spec = ({"kind": "ensemble", "strategy": a.ensemble, "members": a.members.split(",")} if a.ensemble
            else {"kind": "checkpoint", "ckpt": a.ckpt})
    rep = (online_vs_fixed(spec, a.episodes, a.difficulty) if a.experiment == "online"
           else fixed_vs_adaptive(spec, a.episodes, a.difficulty))
    os.makedirs(OUT_DIR, exist_ok=True)
    tag = os.path.basename((a.ckpt or a.ensemble).rstrip("/\\"))
    out = a.out or os.path.join(OUT_DIR, f"{a.experiment}__{tag}__n{rep['num_robots']}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
    keys = ("fixed", "online_during_learning", "online_child_greedy_after_learning", "adaptive")
    print(json.dumps({k: rep[k] for k in keys if k in rep} | {"parent_files_unchanged": rep["parent_files_unchanged"]},
                     indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
