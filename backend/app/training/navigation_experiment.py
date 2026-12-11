"""Run a reproducible reference-controller comparison on fixed seed suites."""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import statistics
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from app.environment.env import BATTERY, BASE_DEADLINE_SLACK, DIFFICULTY, ENCODER_VERSION, REWARD
from app.environment.layout import LAYOUT_ID, layout_view
from app.training.navigation_reference import ReferenceController, run_reference_episode


RESULT_ROOT = Path(__file__).resolve().parents[2] / "results" / "experiments" / "navigation_reference"


def wilson(successes: int, trials: int, z: float = 1.959963984540054):
    if trials == 0:
        return [None, None]
    p = successes / trials
    denom = 1.0 + z * z / trials
    center = (p + z * z / (2.0 * trials)) / denom
    radius = z * math.sqrt(p * (1.0 - p) / trials + z * z / (4.0 * trials * trials)) / denom
    return [max(0.0, center - radius), min(1.0, center + radius)]


def _mean_std(values):
    if not values:
        return {"mean": None, "std": None}
    return {"mean": float(statistics.fmean(values)),
            "std": float(statistics.stdev(values)) if len(values) > 1 else 0.0}


def summarize(rows):
    result = {"episodes": len(rows)}
    team_successes = sum(bool(row["success"]) for row in rows)
    result["team_success"] = {"successes": team_successes,
                              "rate": team_successes / len(rows) if rows else None,
                              "wilson_95": wilson(team_successes, len(rows))}
    result["per_robot"] = {}
    for rid in ("robot_1", "robot_2"):
        successes = sum(bool(row["robot_success_by_id"][rid]) for row in rows)
        metrics = [row["robot_metrics"][rid] for row in rows]
        result["per_robot"][rid] = {
            "successes": successes,
            "rate": successes / len(rows) if rows else None,
            "wilson_95": wilson(successes, len(rows)),
            "outcomes": _count(row["outcomes"][rid] for row in rows),
            "deliveries": _mean_std([float(row["robot_metrics"][rid]["deliveries"]) for row in rows]),
            "collisions": _mean_std([float(item["collisions"]) for item in metrics]),
            "energy_consumed": _mean_std([float(item["energy_consumed"]) for item in metrics]),
            "energy_charged": _mean_std([float(item["energy_charged"]) for item in metrics]),
            "charging_actions": _mean_std([float(item["charging_actions"]) for item in metrics]),
            "waiting_actions": _mean_std([float(item["waiting_actions"]) for item in metrics]),
            "yielded_moves": _mean_std([float(item["yielded_moves"]) for item in metrics]),
            "invalid_actions": _mean_std([float(item["invalid_actions"]) for item in metrics]),
            "deadline_violations": _mean_std([float(item["deadline_violations"]) for item in metrics]),
            "deadlock_ticks": _mean_std([float(item["deadlock_ticks"]) for item in metrics]),
        }
    result["outcomes_by_robot"] = {
        rid: _count(row["outcomes"][rid] for row in rows)
        for rid in ("robot_1", "robot_2")
    }
    for field in ("deliveries", "steps"):
        result[field] = _mean_std([float(row[field]) for row in rows])
    return result


def _count(values):
    counts = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return counts


def run(mode: str, allocation: str, episodes: int, seed_base: int, output_root: Path = RESULT_ROOT):
    if episodes < 1:
        raise ValueError("episodes must be at least 1")
    if allocation not in {"random", "cost_balanced"}:
        raise ValueError("allocation must be random or cost_balanced")
    run_id = f"{mode}_{allocation}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
    out_dir = output_root / run_id
    out_dir.mkdir(parents=True, exist_ok=False)
    seeds = list(range(seed_base, seed_base + episodes))
    raw_rows = []
    started = time.perf_counter()
    for difficulty in ("easy", "medium", "hard"):
        env = __import__("app.environment.env", fromlist=["WarehouseEnv"]).WarehouseEnv(
            2, difficulty, shaping=False, task_allocation=allocation)
        controller = ReferenceController(mode)
        for index, seed in enumerate(seeds, start=1):
            row = run_reference_episode(env, controller, seed, difficulty)
            row["episode"] = index
            raw_rows.append(row)
    runtime = time.perf_counter() - started

    summaries = {
        difficulty: summarize([row for row in raw_rows if row["difficulty"] == difficulty])
        for difficulty in ("easy", "medium", "hard")
    }
    config = {
        "run_id": run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "controller_type": "reference_navigation_not_RL",
        "controller_mode": mode,
        "task_allocation": allocation,
        "episodes_per_difficulty": episodes,
        "seed_base": seed_base,
        "evaluation_seeds": seeds,
        "layout_id": LAYOUT_ID,
        "layout": layout_view(),
        "encoder_version": ENCODER_VERSION,
        "difficulty_config": DIFFICULTY,
        "battery_config": BATTERY,
        "reward_config": REWARD,
        "base_deadline_slack": BASE_DEADLINE_SLACK,
        "controller_parameters": {
            "time_aware_prediction_horizon": 12,
            "path_search_horizon_max": 48,
            "forklift_block_probability_threshold": 0.30,
            "robot_reservation": "priority-ordered time-indexed paths",
            "edge_swap_protection": True,
            "energy_policy": "WarehouseEnv navigation_target_cell and required_energy",
            "deadline_priority": "least remaining slack first",
            "deadlock_observation": "consecutive WAIT or yielded movement ticks",
        },
        "python_version": sys.version,
        "platform": platform.platform(),
        "runtime_seconds": round(runtime, 3),
        "exact_command_template": "python -m app.training.navigation_experiment --mode MODE --allocation ALLOCATION --episodes N --seed-base BASE",
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2, allow_nan=False), encoding="utf-8")
    (out_dir / "seed_manifest.json").write_text(json.dumps({"run_id": run_id, "seeds": seeds}, indent=2), encoding="utf-8")
    with (out_dir / "episode_records.jsonl").open("w", encoding="utf-8") as stream:
        for row in raw_rows:
            stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
    summary = {"run_id": run_id, "controller_type": "reference_navigation_not_RL",
               "controller_mode": mode, "task_allocation": allocation,
               "episodes_per_difficulty": episodes, "seed_base": seed_base,
               "wilson_method": "two-sided 95% Wilson score interval over episode-level Bernoulli outcomes",
               "difficulty": summaries}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    (out_dir / "failure_classifications.json").write_text(json.dumps({
        difficulty: {"team": _count("success" if row["success"] else "failure" for row in raw_rows
                             if row["difficulty"] == difficulty),
                     "per_robot": {rid: _count(row["outcomes"][rid] for row in raw_rows
                                               if row["difficulty"] == difficulty)
                                   for rid in ("robot_1", "robot_2")}}
        for difficulty in ("easy", "medium", "hard")
    }, indent=2), encoding="utf-8")
    (out_dir / "commands.txt").write_text(
        f"python -m app.training.navigation_experiment --mode {mode} --allocation {allocation} "
        f"--episodes {episodes} --seed-base {seed_base}\n", encoding="utf-8")
    print(json.dumps({"run_id": run_id, "output": str(out_dir), "summary": summaries}, indent=2))
    return out_dir, summary


def main():
    parser = argparse.ArgumentParser(description="Evaluate a non-RL reference navigation controller")
    parser.add_argument("--mode", choices=("static", "time_aware"), default="time_aware")
    parser.add_argument("--allocation", choices=("random", "cost_balanced"), default="cost_balanced")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed-base", type=int, default=930000)
    args = parser.parse_args()
    run(args.mode, args.allocation, args.episodes, args.seed_base)


if __name__ == "__main__":
    main()
