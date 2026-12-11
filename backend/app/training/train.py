"""Train independently parameterized Q-Learning/SARSA/Expected-SARSA robot policies.

Usage (from backend/):
    python -m app.training.train --episodes 30000 --seed 7 --eval-seeds 200

Each robot owns an independent sparse Q-table. Both receive their local reward plus
an explicitly weighted shared team signal. Candidate checkpoints are not promoted
until the team reaches the promotion floor and each robot independently clears its minimum success floor on held-out seeds.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import tempfile
import time
import uuid
from collections import Counter, deque
from multiprocessing import Pool

import numpy as np

from app.algorithms.agents import ALGORITHMS, EnsembleAgent, RobotPolicySet, task_terminal
from app.environment.env import (BATTERY, DIFFICULTY, REWARD, WarehouseEnv,
                                THEORETICAL_STATE_SPACE, STATE_RADICES, ENCODER_VERSION)
from app.environment.layout import FREE, LAYOUT_ID

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CKPT = os.path.join(ROOT, "data", "checkpoints")
CANDIDATES = os.path.join(CKPT, "candidates")
RESULTS = os.path.join(ROOT, "results")
EVAL_SEEDS = list(range(900_000, 900_200))
TRAIN_DIFFICULTY = "mixed_easy_medium_hard_40_30_30"
MIXED_DIFFICULTY_PATTERN = (
    "easy", "easy", "medium", "hard", "easy",
    "medium", "hard", "easy", "medium", "hard",
)
TEAM_REWARD_WEIGHT = 0.20
FREE_CELL_ENCODER_BOUND = len(FREE) * math.prod(STATE_RADICES[2:])
ROBOT_IDS = ("robot_1", "robot_2")


def policy_for(agent, robot_id):
    return agent.policy_for(robot_id) if hasattr(agent, "policy_for") else agent


def run_episode(agent, env, learn, seed=None, difficulty=None, observers=()):
    """Run one cooperative episode; independent agents still see the same world state."""
    obs = env.reset(seed=seed, difficulty=difficulty)
    acts = {
        rid: policy_for(agent, rid).act(obs[rid], env.valid_actions(rid), None if learn else 0.0)
        for rid in obs
    }
    outcomes = {}
    while not env.done():
        res = env.step(acts)
        nxt, transitions = {}, {}
        live_results = list(res.values())
        shared_team_signal = (sum(float(r["reward"]) for r in live_results) / max(1, len(live_results)))

        # Calculate every on-policy action and bootstrap before changing any Q table.
        for rid, result in res.items():
            policy = policy_for(agent, rid)
            if result["outcome"]:
                outcomes[rid] = result["outcome"]
            terminal = task_terminal(result["terminated"], result["truncated"])
            mask2 = env.valid_actions(rid) if not terminal else None
            a2 = policy.act(result["obs"], mask2, None if learn else 0.0) \
                if policy.algorithm == "sarsa" and mask2 is not None else None
            boot = policy.bootstrap(result["obs"], mask2, a2) \
                if learn and not terminal else 0.0
            transitions[rid] = (terminal, mask2, a2, boot)

        for rid, result in res.items():
            policy = policy_for(agent, rid)
            terminal, mask2, a2, boot = transitions[rid]
            if learn:
                total_reward = float(result["reward"]) + float(result["shaping"]) \
                    + TEAM_REWARD_WEIGHT * shared_team_signal
                if hasattr(agent, "update_for"):
                    agent.update_for(rid, obs[rid], acts[rid], total_reward, result["obs"],
                                     terminal, mask2, a2, boot)
                else:
                    policy.update(obs[rid], acts[rid], total_reward, result["obs"],
                                  terminal, mask2, a2, boot)
            for observer in observers:
                observer(rid, obs[rid], acts[rid], result, mask2)
            if not terminal and policy.algorithm == "sarsa":
                nxt[rid] = a2
            obs[rid] = result["obs"]

        if getattr(agent, "algorithm", None) != "sarsa":
            nxt = {
                rid: policy_for(agent, rid).act(obs[rid], env.valid_actions(rid), None if learn else 0.0)
                for rid in env.active_ids()
            }
        acts = nxt

    robots = env.robots
    for rid, robot in robots.items():
        if rid not in outcomes:
            status = getattr(robot, "status", None)
            failure_reason = getattr(robot, "failure_reason", None)
            if status == "finished":
                outcomes[rid] = "success"
            elif failure_reason:
                outcomes[rid] = failure_reason
            else:
                outcomes[rid] = status or "unknown"
    successes = {rid: value == "success" for rid, value in outcomes.items()}
    values = list(successes.values())
    return {
        "success": bool(values) and all(values),
        "robot_success": float(np.mean(values)) if values else 0.0,
        "robot_success_by_id": {rid: bool(value) for rid, value in successes.items()},
        "reward": float(sum(r.total_reward for r in robots.values())),
        "deliveries": int(sum(r.deliveries for r in robots.values())),
        "steps": env.step_count,
        "outcomes": outcomes,
    }


def evaluate(agent, difficulty, seeds=EVAL_SEEDS, num_robots=2):
    env = WarehouseEnv(num_robots, difficulty, shaping=False)
    rows = [run_episode(agent, env, learn=False, seed=s) for s in seeds]
    outcome_by_robot = {}
    for rid in env.robot_ids:
        counts = Counter(row["outcomes"].get(rid, "missing") for row in rows)
        outcome_by_robot[rid] = dict(counts)
    by_robot = {
        rid: float(np.mean([row["robot_success_by_id"].get(rid, False) for row in rows]))
        for rid in env.robot_ids
    }
    return {
        "episodes": len(rows),
        "seed_min": int(min(seeds)) if seeds else None,
        "seed_max": int(max(seeds)) if seeds else None,
        "success_rate": float(np.mean([row["success"] for row in rows])) if rows else 0.0,
        "robot_success_rate": float(np.mean([row["robot_success"] for row in rows])) if rows else 0.0,
        "robot_success_by_id": by_robot,
        "outcomes_by_robot": outcome_by_robot,
        "avg_reward": float(np.mean([row["reward"] for row in rows])) if rows else 0.0,
        "avg_deliveries": float(np.mean([row["deliveries"] for row in rows])) if rows else 0.0,
        "avg_steps": float(np.mean([row["steps"] for row in rows])) if rows else 0.0,
    }


def make_policy_set(name, seed, epsilon=1.0):
    policies = {
        rid: ALGORITHMS[name](alpha=0.10, gamma=0.99, epsilon=epsilon,
                              seed=seed + (1009 if rid == "robot_2" else 0))
        for rid in ROBOT_IDS
    }
    return RobotPolicySet(policies)


def _curriculum_transition(current, recent_successes):
    """Hysteretic curriculum with recovery to an easier difficulty."""
    if len(recent_successes) < 100:
        return None
    rate = float(np.mean(recent_successes))
    idx = ("easy", "medium", "hard").index(current)
    if rate >= 0.75 and idx < 2:
        return ("easy", "medium", "hard")[idx + 1]
    if rate <= 0.35 and idx > 0:
        return ("easy", "medium", "hard")[idx - 1]
    return None


def mixed_difficulty_for_episode(episode_index):
    """Deterministic 40/30/30 cycle; every ten episodes visits all levels."""
    return MIXED_DIFFICULTY_PATTERN[int(episode_index) % len(MIXED_DIFFICULTY_PATTERN)]


def derive_training_episode_seed(seed, episode, reserved_seeds=()):
    """Derive a deterministic episode seed outside the fixed evaluation suite."""
    reserved = reserved_seeds if isinstance(reserved_seeds, set) else set(reserved_seeds)
    attempt = 0
    while True:
        value = int(np.random.SeedSequence([int(seed), int(episode), attempt])
                    .generate_state(1, np.uint32)[0] & 0x7FFFFFFF)
        if value not in reserved:
            return value
        attempt += 1


def train_one(args):
    name, episodes, seed, evaluation_seeds, run_id = args
    agent = make_policy_set(name, seed)
    env = WarehouseEnv(2, "easy", shaping=True, task_allocation="cost_balanced")
    epsilon_floor = 0.08
    decay = math.exp(math.log(epsilon_floor) / max(1.0, 0.80 * episodes))
    curve, t0 = [], time.time()
    win = deque(maxlen=250)
    difficulty_counts = Counter()
    training_records = []
    training_seeds = []

    for ep in range(episodes):
        episode_seed = derive_training_episode_seed(seed, ep, evaluation_seeds)
        training_seeds.append(episode_seed)
        current_difficulty = mixed_difficulty_for_episode(ep)
        metrics = run_episode(agent, env, learn=True, seed=episode_seed, difficulty=current_difficulty)
        win.append(metrics)
        training_records.append({"episode": ep + 1, "seed": episode_seed,
                                 "difficulty": current_difficulty, **metrics})
        difficulty_counts[current_difficulty] += 1
        agent.epsilon = max(epsilon_floor, agent.epsilon * decay)

        if (ep + 1) % 250 == 0 or ep + 1 == episodes:
            recent = list(win)
            curve.append({
                "episode": ep + 1,
                "success_rate": float(np.mean([m["success"] for m in recent])),
                "robot_1_success_rate": float(np.mean([m["robot_success_by_id"].get("robot_1", False) for m in recent])),
                "robot_2_success_rate": float(np.mean([m["robot_success_by_id"].get("robot_2", False) for m in recent])),
                "avg_reward": float(np.mean([m["reward"] for m in recent])),
                "avg_deliveries": float(np.mean([m["deliveries"] for m in recent])),
                "epsilon": agent.epsilon,
                "q_table_size": agent.q_table_size,
                "q_table_size_by_robot": {rid: len(agent.policy_for(rid).Q) for rid in ROBOT_IDS},
                "difficulty_counts": dict(difficulty_counts),
            })

    candidate_dir = os.path.join(CANDIDATES, run_id, name)
    os.makedirs(candidate_dir, exist_ok=False)
    with open(os.path.join(candidate_dir, "training_episode_records.jsonl"), "w", encoding="utf-8") as stream:
        for row in training_records:
            stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
    with open(os.path.join(candidate_dir, "seed_manifest.json"), "w", encoding="utf-8") as stream:
        json.dump({"run_id": run_id, "training_seed": seed,
                   "training_episode_seeds": training_seeds,
                   "evaluation_seeds": sorted(int(value) for value in evaluation_seeds),
                   "overlap_count": len(set(training_seeds) & set(evaluation_seeds))},
                  stream, indent=2)
    base_path = os.path.join(candidate_dir, f"{name}.npz")
    agent.save(base_path, {
        "episodes": episodes, "train_difficulty": TRAIN_DIFFICULTY, "num_robots": 2,
        "seed": seed, "run_id": uuid.uuid4().hex,
        "train_time_s": round(time.time() - t0, 1),
        "difficulty_training_schedule": {
            "type": "fixed_mixed_cycle_40_30_30",
            "pattern": list(MIXED_DIFFICULTY_PATTERN),
            "counts": dict(difficulty_counts),
        },
        "task_allocation": "cost_balanced_v1",
        "coverage": {
            "visited_states_total": agent.q_table_size,
            "coverage_of_theoretical_total": agent.q_table_size / THEORETICAL_STATE_SPACE,
            "per_robot_rows": {rid: len(agent.policy_for(rid).Q) for rid in ROBOT_IDS},
        },
    })
    return name, curve, round(time.time() - t0, 1), dict(difficulty_counts), candidate_dir


def load_candidate(name, candidate_dir=None):
    base = os.path.join(candidate_dir or CANDIDATES, f"{name}.npz")
    policies = {}
    for rid in ROBOT_IDS:
        path = os.path.splitext(base)[0] + f"_{rid}.npz"
        policies[rid] = ALGORITHMS[name]().load(path)
    return RobotPolicySet(policies)


def promote_candidate(name, evaluation_summary=None, candidate_dir=None):
    """Promote all four policy-pair artifacts with rollback on any replacement error."""
    os.makedirs(CKPT, exist_ok=True)
    src_base = os.path.join(candidate_dir or CANDIDATES, f"{name}.npz")
    pairs = []
    pair_ids = set()
    for rid in ROBOT_IDS:
        suffix = f"_{rid}"
        for ext in (".npz", ".json"):
            src = os.path.splitext(src_base)[0] + suffix + ext
            dst = os.path.join(CKPT, f"{name}{suffix}{ext}")
            if not os.path.isfile(src):
                raise FileNotFoundError(f"Candidate pair artifact is missing: {src}")
            if ext == ".json":
                with open(src, encoding="utf-8") as stream:
                    meta = json.load(stream)
                if (meta.get("robot_id") != rid or meta.get("independent_policy") is not True
                        or not meta.get("policy_pair_id")):
                    raise ValueError(f"Candidate metadata is incompatible for {rid}: {src}")
                pair_ids.add(meta["policy_pair_id"])
            pairs.append((src, dst))
    if len(pair_ids) != 1:
        raise ValueError("Candidate Robot 1 and Robot 2 checkpoints do not form one policy pair.")

    # Stage new bytes and exact old bytes on the same volume as the destination.
    with tempfile.TemporaryDirectory(prefix=f".promotion_{name}_", dir=CKPT) as staging:
        staged, backups, existed = [], [], []
        for index, (src, dst) in enumerate(pairs):
            new_path = os.path.join(staging, f"new_{index}_{os.path.basename(dst)}")
            backup_path = os.path.join(staging, f"old_{index}_{os.path.basename(dst)}")
            shutil.copy2(src, new_path)
            if src.endswith(".json") and evaluation_summary is not None:
                with open(new_path, encoding="utf-8") as stream:
                    staged_meta = json.load(stream)
                staged_meta["evaluation_summary"] = evaluation_summary
                with open(new_path, "w", encoding="utf-8") as stream:
                    json.dump(staged_meta, stream, indent=2, allow_nan=False)
            old_exists = os.path.isfile(dst)
            if old_exists:
                shutil.copy2(dst, backup_path)
            staged.append(new_path)
            backups.append(backup_path)
            existed.append(old_exists)

        replaced = []
        try:
            for (_, dst), new_path in zip(pairs, staged):
                os.replace(new_path, dst)
                replaced.append(dst)
        except Exception:
            rollback_errors = []
            for index in range(len(replaced) - 1, -1, -1):
                dst = replaced[index]
                try:
                    if existed[index]:
                        restore_path = os.path.join(staging, f"restore_{index}_{os.path.basename(dst)}")
                        shutil.copy2(backups[index], restore_path)
                        os.replace(restore_path, dst)
                    elif os.path.exists(dst):
                        os.remove(dst)
                except Exception as rollback_error:
                    rollback_errors.append(f"{dst}: {rollback_error}")
            if rollback_errors:
                raise RuntimeError("Promotion failed and rollback was incomplete: " + "; ".join(rollback_errors))
            raise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=30000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--eval-seeds", type=int, default=500)
    ap.add_argument("--min-team-success", type=float, default=0.87,
                    help="minimum team success required on every difficulty for promotion")
    ap.add_argument("--min-robot-success", type=float, default=0.87,
                    help="minimum individual robot success on every difficulty for promotion")
    a = ap.parse_args()
    if a.episodes < 1 or a.eval_seeds < 1:
        ap.error("--episodes and --eval-seeds must be positive integers")
    if not 0.0 <= a.min_team_success <= 1.0 or not 0.0 <= a.min_robot_success <= 1.0:
        ap.error("promotion success thresholds must be between 0 and 1")
    seeds = EVAL_SEEDS[:a.eval_seeds]
    if len(seeds) < a.eval_seeds:
        seeds = list(range(900_000, 900_000 + a.eval_seeds))
    os.makedirs(RESULTS, exist_ok=True)
    os.makedirs(CANDIDATES, exist_ok=True)

    run_id = f"run_{int(time.time())}_{uuid.uuid4().hex[:8]}"
    os.makedirs(os.path.join(CANDIDATES, run_id), exist_ok=False)
    with Pool(3) as pool:
        trained = pool.map(train_one, [(name, a.episodes, a.seed, set(seeds), run_id) for name in ALGORITHMS])

    curves = {name: curve for name, curve, _, _, _ in trained}
    candidate_dirs = {name: candidate_dir for name, _, _, _, candidate_dir in trained}
    for name, curve, elapsed, transitions, _candidate_dir in trained:
        last = curve[-1]
        print(f"{name:15s} trained in {elapsed:.1f}s | team={last['success_rate']:.3f} "
              f"R1={last['robot_1_success_rate']:.3f} R2={last['robot_2_success_rate']:.3f} "
              f"Q rows={last['q_table_size']}")

    evaluation, accepted = {}, {}
    candidates = {name: load_candidate(name, candidate_dirs[name]) for name in ALGORITHMS}
    for name, policy_set in candidates.items():
        evaluation[name] = {difficulty: evaluate(policy_set, difficulty, seeds=seeds)
                            for difficulty in ("easy", "medium", "hard")}
        # Promotion requires every team and robot metric to pass on every level.
        suite_is_valid = len(seeds) >= 500
        ok = suite_is_valid and all(
            evaluation[name][difficulty]["success_rate"] > a.min_team_success
            and all(evaluation[name][difficulty]["robot_success_by_id"].get(rid, 0.0) > a.min_robot_success
                    for rid in ROBOT_IDS)
            for difficulty in ("easy", "medium", "hard")
        )
        accepted[name] = bool(ok)
        if ok:
            promote_candidate(name, evaluation_summary=evaluation[name], candidate_dir=candidate_dirs[name])
        print(f"{name:15s} EVAL " + " | ".join(
            f"{difficulty}:team={evaluation[name][difficulty]['success_rate']:.3f},"
            f"R1={evaluation[name][difficulty]['robot_success_by_id'].get('robot_1', 0.0):.3f},"
            f"R2={evaluation[name][difficulty]['robot_success_by_id'].get('robot_2', 0.0):.3f}"
            for difficulty in ("easy", "medium", "hard")) + f" accepted={ok}")

    ensemble = RobotPolicySet({
        rid: EnsembleAgent([candidates[name].policy_for(rid) for name in ALGORITHMS], "q_average")
        for rid in ROBOT_IDS
    })
    ensemble_vote = RobotPolicySet({
        rid: EnsembleAgent([candidates[name].policy_for(rid) for name in ALGORITHMS], "majority_vote")
        for rid in ROBOT_IDS
    })
    for name, policy in (("ensemble", ensemble), ("ensemble_vote", ensemble_vote)):
        evaluation[name] = {difficulty: evaluate(policy, difficulty, seeds=seeds)
                            for difficulty in ("easy", "medium", "hard")}

    run_results = os.path.join(RESULTS, "training_runs", run_id)
    os.makedirs(run_results, exist_ok=False)
    training_seed_manifests = {
        name: json.load(open(os.path.join(candidate_dirs[name], "seed_manifest.json"), encoding="utf-8"))
        for name in ALGORITHMS
    }
    with open(os.path.join(run_results, "training_curves.json"), "w", encoding="utf-8") as stream:
        json.dump({"layout_id": LAYOUT_ID, "encoder": ENCODER_VERSION,
                   "theoretical_state_space": THEORETICAL_STATE_SPACE,
                   "train_difficulty": TRAIN_DIFFICULTY, "episodes": a.episodes,
                   "difficulty_training_schedule": {"type": "fixed_mixed_cycle_40_30_30",
                                                     "pattern": list(MIXED_DIFFICULTY_PATTERN)},
                   "task_allocation": "cost_balanced_v1",
                   "training_seed_manifests": training_seed_manifests,
                   "policy_architecture": "independent_per_robot_with_team_reward",
                   "team_reward_weight": TEAM_REWARD_WEIGHT,
                   "checkpoint_promotion_gate": {"min_team_success": a.min_team_success,
                                                 "min_robot_success": a.min_robot_success,
                                                 "evaluation_seeds": len(seeds),
                                                 "minimum_evaluation_seeds": 500},
                   "curves": curves}, stream, indent=2)
    with open(os.path.join(run_results, "seed_manifest.json"), "w", encoding="utf-8") as stream:
        json.dump({"run_id": run_id, "training_by_algorithm": training_seed_manifests,
                   "evaluation_seeds": seeds, "training_evaluation_overlap_by_algorithm": {
                       name: manifest["overlap_count"] for name, manifest in training_seed_manifests.items()
                   }, "final_holdout_used": False}, stream, indent=2)
    with open(os.path.join(run_results, "evaluation.json"), "w", encoding="utf-8") as stream:
        json.dump({"layout_id": LAYOUT_ID, "encoder": ENCODER_VERSION,
                   "theoretical_state_space": THEORETICAL_STATE_SPACE,
                   "task_allocation": "cost_balanced_v1",
                   "difficulty_configuration": {name: DIFFICULTY[name] for name in ("easy", "medium", "hard")},
                   "battery_configuration": BATTERY,
                   "reward_configuration": REWARD,
                   "suite": f"{len(seeds)} fixed held-out seeds", "seeds": seeds,
                   "num_robots": 2,
                   "checkpoint_promotion_gate": {"min_team_success": a.min_team_success,
                                                 "min_robot_success": a.min_robot_success,
                                                 "evaluation_seeds": len(seeds),
                                                 "minimum_evaluation_seeds": 500},
                   "accepted_checkpoints": accepted,
                   "evaluation": evaluation}, stream, indent=2)
    print(f"Saved run {run_id}: candidates={os.path.join(CANDIDATES, run_id)}; results={run_results}")


if __name__ == "__main__":
    main()
