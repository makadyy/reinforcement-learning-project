"""Reproducible 16x16 OMNISTOCK experiment runner.

All experiments use explicit, disjoint training/evaluation seed ranges, save raw episode
rows as CSV, and emit JSON summaries with means, standard deviations and 95% confidence
intervals. Run from backend/: python -m app.training.experiments --help
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import os
import time
import uuid
from collections import Counter, deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from app.algorithms.agents import ALGORITHMS, RobotPolicySet
from app.environment.env import (BATTERY, BASE_DEADLINE_SLACK, DIFFICULTY, ENCODER_VERSION,
                                 REWARD, THEORETICAL_STATE_SPACE, WarehouseEnv)
from app.environment.layout import LAYOUT_ID
from app.services.simulation import LEVELS, adaptive_difficulty_transition
from app.training.train import (CKPT, RESULTS, run_episode, make_policy_set, ROBOT_IDS,
                                MIXED_DIFFICULTY_PATTERN, mixed_difficulty_for_episode)

EXPERIMENT_ROOT = Path(RESULTS) / "experiments"
EXPERIMENT_CHECKPOINTS = Path(CKPT).parent / "experiments"


def derive_seed(base: int, index: int) -> int:
    return int(np.random.SeedSequence([base, index]).generate_state(1, np.uint32)[0] & 0x7FFFFFFF)


def wilson_interval(successes: int, trials: int, z: float = 1.959963984540054):
    if trials <= 0:
        return [None, None]
    p = successes / trials
    denominator = 1.0 + z * z / trials
    center = (p + z * z / (2.0 * trials)) / denominator
    radius = z * math.sqrt(p * (1.0 - p) / trials + z * z / (4.0 * trials * trials)) / denominator
    return [max(0.0, center - radius), min(1.0, center + radius)]


def summarize(rows: list[dict]) -> dict:
    fields = ("success", "robot_success", "reward", "deliveries", "steps")
    result = {"episodes": len(rows)}
    for field in fields:
        values = np.asarray([float(r[field]) for r in rows], dtype=np.float64)
        mean = float(values.mean()) if len(values) else None
        std = float(values.std(ddof=1)) if len(values) > 1 else (0.0 if len(values) == 1 else None)
        half = 1.96 * std / math.sqrt(len(values)) if len(values) > 1 and std is not None else 0.0 if len(values) == 1 else None
        result[field] = {"mean": mean, "std": std,
                         "ci95": [mean - half, mean + half] if mean is not None else None}
    result["per_robot_success"] = {
        rid: (float(np.mean([row.get("robot_success_by_id", {}).get(rid, False) for row in rows]))
              if rows else None)
        for rid in ROBOT_IDS
    }
    team_successes = sum(bool(row.get("success")) for row in rows)
    result["team_success_count"] = team_successes
    result["team_wilson_95"] = wilson_interval(team_successes, len(rows))
    result["per_robot_wilson_95"] = {
        rid: wilson_interval(sum(bool(row.get("robot_success_by_id", {}).get(rid, False))
                                 for row in rows), len(rows))
        for rid in ROBOT_IDS
    }
    result["outcomes_by_robot"] = {
        rid: dict(Counter(row.get("outcomes", {}).get(rid, "missing") for row in rows))
        for rid in ROBOT_IDS
    }
    outcomes: dict[str, int] = {}
    for row in rows:
        for outcome in row.get("outcomes", {}).values():
            outcomes[outcome] = outcomes.get(outcome, 0) + 1
    result["outcomes"] = outcomes
    return result


def write_artifacts(name: str, payload: dict, rows: list[dict]) -> tuple[Path, Path]:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    out_dir = EXPERIMENT_ROOT / name
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{stamp}_{name}.json"
    csv_path = out_dir / f"{stamp}_{name}.csv"
    payload = {**payload, "created_at_utc": datetime.now(timezone.utc).isoformat(),
               "encoder": ENCODER_VERSION, "layout_id": LAYOUT_ID,
               "theoretical_state_space": THEORETICAL_STATE_SPACE,
               "task_allocation": "cost_balanced_v1",
               "environment_configuration": {
                   "difficulty": DIFFICULTY, "battery": BATTERY, "reward": REWARD,
                   "base_deadline_slack": BASE_DEADLINE_SLACK,
               },
               "raw_csv": str(csv_path.relative_to(Path(RESULTS)))}
    tmp_json = json_path.with_suffix(".json.tmp")
    tmp_json.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp_json, json_path)
    flat_rows = []
    for row in rows:
        item = {}
        for key, value in row.items():
            if isinstance(value, (dict, list, tuple)):
                item[f"{key}_json"] = json.dumps(value, sort_keys=True)
            else:
                item[key] = value
        flat_rows.append(item)
    if flat_rows:
        with csv_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(flat_rows[0]))
            writer.writeheader()
            writer.writerows(flat_rows)
    else:
        csv_path.write_text("", encoding="utf-8")
    return json_path, csv_path


def load_policy(name: str) -> RobotPolicySet:
    """Load the paired se-1.3 policies; never fall back to a shared legacy table."""
    if name not in ALGORITHMS:
        raise ValueError(f"Unknown policy {name!r}; choose one of {', '.join(ALGORITHMS)}")
    base = Path(CKPT) / f"{name}.npz"
    policies = {}
    pair_ids = set()
    pair_seeds = set()
    pair_episodes = set()
    for rid in ROBOT_IDS:
        path = base.with_name(f"{base.stem}_{rid}.npz")
        meta_path = path.with_suffix(".json")
        if not path.is_file() or not meta_path.is_file():
            raise FileNotFoundError(
                f"Missing paired checkpoint for {rid}: {path}. "
                "Train and validate the independent two-robot policy first."
            )
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("robot_id") != rid or meta.get("independent_policy") is not True:
            raise ValueError(f"Checkpoint identity mismatch for {rid}: {meta_path}")
        if meta.get("task_allocation") != "cost_balanced_v1":
            raise ValueError(f"Checkpoint task-allocation mismatch for {rid}: {meta_path}")
        if not meta.get("policy_pair_id"):
            raise ValueError(f"Checkpoint pair identifier is missing for {rid}: {meta_path}")
        pair_ids.add(meta["policy_pair_id"])
        pair_seeds.add(meta.get("seed"))
        pair_episodes.add(meta.get("episodes"))
        policy = ALGORITHMS[name]().load(str(path))
        policies[rid] = policy
    if len(pair_ids) != 1 or None in pair_ids:
        raise ValueError("Checkpoint members do not belong to the same training pair.")
    if len(pair_seeds) != 1 or len(pair_episodes) != 1:
        raise ValueError("Checkpoint members have inconsistent seed/episode training metadata.")
    return RobotPolicySet(policies)


def evaluate_rows(agent, difficulty: str, seeds: list[int]) -> list[dict]:
    env = WarehouseEnv(num_robots=2, difficulty=difficulty, shaping=False,
                       task_allocation="cost_balanced")
    rows = []
    for i, seed in enumerate(seeds):
        metrics = run_episode(agent, env, learn=False, seed=seed, difficulty=difficulty)
        rows.append({"episode": i + 1, "seed": seed, "difficulty": difficulty, **metrics})
    return rows


def train_agent(name: str, episodes: int, seed: int, curriculum: bool = False):
    """Train one independent Q-table per robot using the production episode loop."""
    if name not in ALGORITHMS:
        raise ValueError(f"Unknown policy {name!r}")
    agent = make_policy_set(name, seed, epsilon=1.0)
    env = WarehouseEnv(num_robots=2, difficulty="easy", shaping=True,
                       task_allocation="cost_balanced")
    epsilon_end = 0.08
    decay = math.exp(math.log(epsilon_end) / max(1.0, 0.80 * episodes))
    rows, curve = [], []
    for episode in range(episodes):
        difficulty = mixed_difficulty_for_episode(episode) if curriculum else "easy"
        episode_seed = derive_seed(seed, episode)
        metrics = run_episode(agent, env, learn=True, seed=episode_seed, difficulty=difficulty)
        agent.epsilon = max(epsilon_end, agent.epsilon * decay)
        row = {"episode": episode + 1, "seed": episode_seed, "difficulty": difficulty, **metrics}
        rows.append(row)

        if (episode + 1) % 250 == 0 or episode + 1 == episodes:
            recent = rows[-min(250, len(rows)):]
            curve.append({
                "episode": episode + 1,
                "difficulty_counts": {level: sum(row["difficulty"] == level for row in rows)
                                      for level in ("easy", "medium", "hard")},
                "success_rate": float(np.mean([r["success"] for r in recent])),
                "robot_1_success_rate": float(np.mean([r["robot_success_by_id"].get("robot_1", False) for r in recent])),
                "robot_2_success_rate": float(np.mean([r["robot_success_by_id"].get("robot_2", False) for r in recent])),
                "avg_reward": float(np.mean([r["reward"] for r in recent])),
                "avg_deliveries": float(np.mean([r["deliveries"] for r in recent])),
                "epsilon": agent.epsilon, "q_table_size": agent.q_table_size,
                "q_table_size_by_robot": {rid: len(agent.policy_for(rid).Q) for rid in ROBOT_IDS},
            })
    return agent, rows, curve


def cmd_multi_seed(args):
    policy = args.policy
    eval_seeds = [derive_seed(args.eval_seed, i) for i in range(args.eval_episodes)]
    train_seeds = [derive_seed(args.train_seed, i) for i in range(args.runs)]
    train_episode_seeds = {derive_seed(seed, episode) for seed in train_seeds for episode in range(args.train_episodes)}
    if set(eval_seeds) & train_episode_seeds:
        raise RuntimeError("Training and evaluation seed collision detected; choose different seed bases.")
    all_rows, per_run = [], []
    for run_index, train_seed in enumerate(train_seeds, start=1):
        print(f"[{run_index}/{args.runs}] Training {policy} with seed={train_seed}")
        agent, train_rows, curve = train_agent(policy, args.train_episodes, train_seed, args.curriculum)
        ckpt_dir = EXPERIMENT_CHECKPOINTS / "multi_seed"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = ckpt_dir / f"{policy}_seed_{train_seed}.npz"
        agent.save(str(ckpt_path), {"episodes": args.train_episodes, "seed": train_seed,
                    "curriculum": bool(args.curriculum), "paired_policy_set": True,
                    "training_difficulties": list(MIXED_DIFFICULTY_PATTERN) if args.curriculum else ["easy"],
                    "task_allocation": "cost_balanced_v1"})
        for difficulty in ("easy", "medium", "hard"):
            eval_rows = evaluate_rows(agent, difficulty, eval_seeds)
            for row in eval_rows:
                row.update({"run": run_index, "train_seed": train_seed, "policy": policy})
            all_rows.extend(eval_rows)
            per_run.append({"run": run_index, "train_seed": train_seed, "difficulty": difficulty,
                            "checkpoint_pair": {rid: str(ckpt_path.with_name(f"{ckpt_path.stem}_{rid}.npz")) for rid in ROBOT_IDS},
                            "summary": summarize(eval_rows),
                            "final_training_curve": curve[-1] if curve else None})
    summaries = {}
    for difficulty in ("easy", "medium", "hard"):
        by_difficulty = [r for r in all_rows if r["difficulty"] == difficulty]
        summaries[difficulty] = summarize(by_difficulty)
    payload = {"experiment": "multi_seed_train_and_evaluate", "policy": policy,
               "train_runs": args.runs, "train_episodes_per_run": args.train_episodes,
               "curriculum": bool(args.curriculum), "train_seeds": train_seeds,
               "evaluation_seed_base": args.eval_seed, "evaluation_episodes_per_difficulty_per_run": len(eval_seeds),
               "per_run": per_run, "aggregate_across_runs_and_eval_seeds": summaries}
    paths = write_artifacts("multi_seed", payload, all_rows)
    print(f"Saved: {paths[0]} and {paths[1]}")


def cmd_online_vs_fixed(args):
    parent = load_policy(args.policy)
    parent_meta = {}
    for rid in ROBOT_IDS:
        meta_path = Path(CKPT) / f"{args.policy}_{rid}.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not meta.get("sha256"):
            raise ValueError(f"Parent checkpoint for {rid} is missing its integrity digest.")
        parent_meta[rid] = meta
    parent_sha = {rid: meta["sha256"] for rid, meta in parent_meta.items()}

    child = copy.deepcopy(parent)
    child.epsilon = args.epsilon
    train_seeds = [derive_seed(args.train_seed, i) for i in range(args.adapt_episodes)]
    eval_seeds = [derive_seed(args.eval_seed, i) for i in range(args.eval_episodes)]
    if set(train_seeds) & set(eval_seeds):
        raise RuntimeError("Adaptation and evaluation seed collision detected; choose different seed bases.")
    env = WarehouseEnv(num_robots=2, difficulty=args.difficulty, shaping=True,
                       task_allocation="cost_balanced")
    adaptation_rows = []
    for i, seed in enumerate(train_seeds):
        metrics = run_episode(child, env, learn=True, seed=seed, difficulty=args.difficulty)
        adaptation_rows.append({"episode": i + 1, "seed": seed, "difficulty": args.difficulty, **metrics})
    eval_fixed = evaluate_rows(parent, args.difficulty, eval_seeds)
    eval_online = evaluate_rows(child, args.difficulty, eval_seeds)

    child_id = uuid.uuid4().hex[:16]
    child_dir = EXPERIMENT_CHECKPOINTS / "online_vs_fixed"
    child_dir.mkdir(parents=True, exist_ok=True)
    child_path = child_dir / f"{child_id}.npz"
    child.save(str(child_path), {"lineage_type": "online_experiment_child", "child_id": child_id,
                 "parent_checkpoint": args.policy, "parent_sha256_by_robot": parent_sha,
                 "adaptation_episodes": args.adapt_episodes, "adaptation_seed_base": args.train_seed,
                 "difficulty": args.difficulty, "paired_policy_set": True})

    rows = []
    for fixed, online in zip(eval_fixed, eval_online):
        rows.append({"seed": fixed["seed"], "difficulty": args.difficulty,
                     "fixed_success": fixed["success"], "online_success": online["success"],
                     "fixed_robot_success_by_id": fixed["robot_success_by_id"],
                     "online_robot_success_by_id": online["robot_success_by_id"],
                     "fixed_outcomes": fixed["outcomes"], "online_outcomes": online["outcomes"],
                     "fixed_reward": fixed["reward"], "online_reward": online["reward"],
                     "reward_delta_online_minus_fixed": online["reward"] - fixed["reward"],
                     "fixed_deliveries": fixed["deliveries"], "online_deliveries": online["deliveries"],
                     "fixed_steps": fixed["steps"], "online_steps": online["steps"]})
    payload = {"experiment": "paired_online_vs_fixed", "policy": args.policy,
               "parent_checkpoint_pair": {rid: str(Path(CKPT) / f"{args.policy}_{rid}.npz") for rid in ROBOT_IDS},
               "parent_sha256_by_robot": parent_sha, "online_child_checkpoint_base": str(child_path),
               "adaptation_episodes": args.adapt_episodes, "adaptation_seed_base": args.train_seed,
               "evaluation_seed_base": args.eval_seed, "evaluation_episodes": len(eval_seeds),
               "difficulty": args.difficulty, "adaptation_summary": summarize(adaptation_rows),
               "fixed_summary": summarize(eval_fixed), "online_summary": summarize(eval_online),
               "paired_reward_delta_mean": float(np.mean([r["reward_delta_online_minus_fixed"] for r in rows])) if rows else None}
    paths = write_artifacts("online_vs_fixed", payload, rows)
    print(f"Saved: {paths[0]} and {paths[1]}")


def cmd_adaptive_vs_fixed(args):
    policy = load_policy(args.policy)
    seeds = [derive_seed(args.eval_seed, i) for i in range(args.episodes)]
    fixed_rows = evaluate_rows(policy, args.fixed_difficulty, seeds)
    adaptive_env = WarehouseEnv(num_robots=2, difficulty=args.start_difficulty, shaping=False,
                                task_allocation="cost_balanced")
    recent = deque(maxlen=5)
    difficulty = args.start_difficulty
    adaptive_rows = []
    transitions = []
    for index, seed in enumerate(seeds, start=1):
        metrics = run_episode(policy, adaptive_env, learn=False, seed=seed, difficulty=difficulty)
        row = {"episode": index, "seed": seed, "difficulty": difficulty, **metrics}
        adaptive_rows.append(row)
        recent.append(bool(metrics["success"]))
        next_level = adaptive_difficulty_transition(difficulty, recent, window=5)
        if next_level is not None:
            transitions.append({"after_episode": index, "from": difficulty, "to": next_level,
                                "window_success_rate": float(np.mean(recent))})
            difficulty = next_level
            recent.clear()
    rows = []
    for fixed, adaptive in zip(fixed_rows, adaptive_rows):
        rows.append({"episode": fixed["episode"], "seed": fixed["seed"],
                     "fixed_difficulty": fixed["difficulty"], "adaptive_difficulty": adaptive["difficulty"],
                     "fixed_success": fixed["success"], "adaptive_success": adaptive["success"],
                     "fixed_robot_success_by_id": fixed["robot_success_by_id"],
                     "adaptive_robot_success_by_id": adaptive["robot_success_by_id"],
                     "fixed_outcomes": fixed["outcomes"], "adaptive_outcomes": adaptive["outcomes"],
                     "fixed_reward": fixed["reward"], "adaptive_reward": adaptive["reward"],
                     "reward_delta_adaptive_minus_fixed": adaptive["reward"] - fixed["reward"],
                     "fixed_deliveries": fixed["deliveries"], "adaptive_deliveries": adaptive["deliveries"],
                     "fixed_steps": fixed["steps"], "adaptive_steps": adaptive["steps"]})
    payload = {"experiment": "paired_adaptive_vs_fixed", "policy": args.policy,
               "evaluation_seed_base": args.eval_seed, "episodes": len(seeds),
               "fixed_difficulty": args.fixed_difficulty, "adaptive_start_difficulty": args.start_difficulty,
               "window": 5, "increase_threshold": 0.8, "decrease_threshold": 0.3,
               "fixed_summary": summarize(fixed_rows), "adaptive_summary": summarize(adaptive_rows),
               "difficulty_transitions": transitions,
               "paired_reward_delta_mean": float(np.mean([r["reward_delta_adaptive_minus_fixed"] for r in rows])) if rows else None}
    paths = write_artifacts("adaptive_vs_fixed", payload, rows)
    print(f"Saved: {paths[0]} and {paths[1]}")


def cmd_curriculum_train(args):
    seed = args.seed
    eval_seeds = list(range(args.eval_seed, args.eval_seed + args.eval_episodes))
    training_seeds = [derive_seed(seed, episode) for episode in range(args.episodes)]
    train_episode_seeds = set(training_seeds)
    if set(eval_seeds) & train_episode_seeds:
        raise RuntimeError("Training and evaluation seed collision detected; choose different seed bases.")
    agent, train_rows, curve = train_agent(args.policy, args.episodes, seed, curriculum=True)
    rows = []
    summaries = {}
    for difficulty in ("easy", "medium", "hard"):
        evaluated = evaluate_rows(agent, difficulty, eval_seeds)
        for row in evaluated:
            row["policy"] = args.policy
        rows.extend(evaluated)
        summaries[difficulty] = summarize(evaluated)
    run_id = "curriculum_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    ckpt_dir = EXPERIMENT_CHECKPOINTS / "curriculum" / run_id
    ckpt_dir.mkdir(parents=True, exist_ok=False)
    ckpt_path = ckpt_dir / f"{args.policy}.npz"
    policy_pair_id = uuid.uuid4().hex
    agent.save(str(ckpt_path), {
        "episodes": args.episodes,
        "seed": seed,
        "run_id": run_id,
        "curriculum": "fixed_mixed_cycle_40_30_30",
        "difficulty_training_schedule": {
            "type": "fixed_mixed_cycle_40_30_30",
            "pattern": list(MIXED_DIFFICULTY_PATTERN),
            "counts": {level: sum(row["difficulty"] == level for row in train_rows)
                       for level in ("easy", "medium", "hard")},
        },
        "task_allocation": "cost_balanced_v1",
        "policy_pair_id": policy_pair_id,
        "evaluation_summary": summaries,
        "paired_policy_set": True,
    })
    checkpoint_validation = {}
    for rid in ROBOT_IDS:
        model_path = ckpt_path.with_name(f"{ckpt_path.stem}_{rid}.npz")
        loaded = ALGORITHMS[args.policy]().load(str(model_path))
        meta_path = model_path.with_suffix(".json")
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
        checkpoint_validation[rid] = {
            "loaded": True,
            "policy_pair_id": metadata["policy_pair_id"],
            "robot_id": metadata["robot_id"],
            "encoder_version": metadata["encoder_version"],
            "layout_id": metadata["layout_id"],
            "task_allocation": metadata["task_allocation"],
            "q_table_size": len(loaded.Q),
            "checkpoint_filename": model_path.name,
            "sha256": digest,
        }
    if {record["policy_pair_id"] for record in checkpoint_validation.values()} != {policy_pair_id}:
        raise RuntimeError("Saved Expected SARSA checkpoint pair failed policy-pair validation")

    raw_prefix = "_".join((run_id, "curriculum"))
    payload = {"experiment": "curriculum_training", "policy": args.policy,
               "run_id": run_id, "training_seed": seed, "training_episode_seeds": training_seeds,
               "training_episodes": args.episodes,
               "curriculum_schedule": {"type": "fixed_mixed_cycle_40_30_30",
                                       "pattern": list(MIXED_DIFFICULTY_PATTERN),
                                       "counts": {level: sum(row["difficulty"] == level for row in train_rows)
                                                  for level in ("easy", "medium", "hard")}},
               "task_allocation": "cost_balanced_v1",
               "checkpoint": str(ckpt_path), "training_curve": curve,
               "evaluation_seeds": eval_seeds, "training_evaluation_overlap": 0,
               "evaluation_episodes_per_difficulty": args.eval_episodes,
               "evaluation": summaries, "checkpoint_validation": checkpoint_validation,
               "raw_training_records": f"{raw_prefix}_training_episode_records.jsonl",
               "raw_evaluation_records": f"{raw_prefix}_evaluation_episode_records.jsonl",
               "training_configuration": {
                   "algorithm": args.policy, "alpha": 0.10, "gamma": 0.99,
                   "epsilon_start": 1.0, "epsilon_floor": 0.08,
                   "epsilon_decay_to_floor_by_fraction": 0.80,
                   "team_reward_weight": 0.20,
                   "seed_derivation": "SeedSequence([training_seed, episode_index])",
                   "shaping_during_training": True,
                   "shaping_during_evaluation": False,
                   "online_learning_during_evaluation": False,
               }}
    paths = write_artifacts("curriculum", payload, rows)
    with (paths[0].parent / f"{raw_prefix}_training_episode_records.jsonl").open(
            "w", encoding="utf-8") as stream:
        for row in train_rows:
            stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
    with (paths[0].parent / f"{raw_prefix}_evaluation_episode_records.jsonl").open(
            "w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
    seed_manifest = {
        "run_id": run_id,
        "training_seeds": training_seeds,
        "evaluation_seeds": eval_seeds,
        "overlap_count": len(train_episode_seeds & set(eval_seeds)),
        "final_holdout_used": False,
    }
    (paths[0].parent / f"{raw_prefix}_seed_manifest.json").write_text(
        json.dumps(seed_manifest, indent=2), encoding="utf-8")
    (paths[0].parent / f"{raw_prefix}_training_curve.json").write_text(
        json.dumps({"curve": curve, "difficulty_schedule": payload["curriculum_schedule"]}, indent=2),
        encoding="utf-8")
    (paths[0].parent / f"{raw_prefix}_training_config.json").write_text(
        json.dumps(payload["training_configuration"], indent=2), encoding="utf-8")
    (paths[0].parent / f"{raw_prefix}_checkpoint_validation.json").write_text(
        json.dumps(checkpoint_validation, indent=2), encoding="utf-8")
    print(f"Saved: {paths[0]} and {paths[1]}")


def build_parser():
    parser = argparse.ArgumentParser(description="OMNISTOCK reproducible RL experiment suite")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("multi-seed", help="train independent model seeds and evaluate all three difficulties")
    p.add_argument("--policy", choices=ALGORITHMS, default="q_learning")
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--train-episodes", type=int, default=5000)
    p.add_argument("--eval-episodes", type=int, default=100)
    p.add_argument("--train-seed", type=int, default=170000)
    p.add_argument("--eval-seed", type=int, default=470000)
    p.add_argument("--curriculum", action="store_true")
    p.set_defaults(func=cmd_multi_seed)

    p = sub.add_parser("online-vs-fixed", help="paired fixed checkpoint vs online child policy experiment")
    p.add_argument("--policy", choices=ALGORITHMS, default="q_learning")
    p.add_argument("--difficulty", choices=LEVELS, default="medium")
    p.add_argument("--adapt-episodes", type=int, default=500)
    p.add_argument("--eval-episodes", type=int, default=200)
    p.add_argument("--epsilon", type=float, default=0.02)
    p.add_argument("--train-seed", type=int, default=570000)
    p.add_argument("--eval-seed", type=int, default=670000)
    p.set_defaults(func=cmd_online_vs_fixed)

    p = sub.add_parser("adaptive-vs-fixed", help="paired fixed difficulty vs adaptive difficulty experiment")
    p.add_argument("--policy", choices=ALGORITHMS, default="q_learning")
    p.add_argument("--episodes", type=int, default=300)
    p.add_argument("--fixed-difficulty", choices=LEVELS, default="hard")
    p.add_argument("--start-difficulty", choices=LEVELS, default="easy")
    p.add_argument("--eval-seed", type=int, default=770000)
    p.set_defaults(func=cmd_adaptive_vs_fixed)

    p = sub.add_parser("curriculum-train", help="train one policy on easy/medium/hard curriculum and evaluate it")
    p.add_argument("--policy", choices=ALGORITHMS, default="q_learning")
    p.add_argument("--episodes", type=int, default=10000)
    p.add_argument("--eval-episodes", type=int, default=200)
    p.add_argument("--seed", type=int, default=870000)
    p.add_argument("--eval-seed", type=int, default=970000)
    p.set_defaults(func=cmd_curriculum_train)
    return parser


def main():
    args = build_parser().parse_args()
    for attr in ("runs", "train_episodes", "eval_episodes", "adapt_episodes", "episodes"):
        if hasattr(args, attr) and getattr(args, attr) < 1:
            raise SystemExit(f"--{attr.replace('_', '-')} must be >= 1")
    args.func(args)


if __name__ == "__main__":
    main()
