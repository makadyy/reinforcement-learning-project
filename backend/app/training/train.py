"""
Train Q-Learning, SARSA and Expected SARSA under identical conditions, then evaluate them
and the Ensemble Agent on a fixed seed suite.

    cd backend
    python -m app.training.train --episodes 30000

Both robots act with the same learning policy and both robots' transitions update it
(independent learners with parameter sharing). The fixed evaluation suite uses explicit seeds
that never appear in training, so every agent faces exactly the same warehouse dynamics.
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np

from app.algorithms.agents import ALGORITHMS, EnsembleAgent
from app.environment.env import WarehouseEnv, THEORETICAL_STATE_SPACE

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CKPT = os.path.join(ROOT, "data", "checkpoints")
RESULTS = os.path.join(ROOT, "results")
EVAL_SEEDS = list(range(900_000, 900_200))   # never used for training
TRAIN_DIFFICULTY = "easy"
REACHABLE_BOUND_MULTI = 132_120


def run_episode(agent, env, learn, seed=None, difficulty=None, observers=()):
    """One episode with every active robot driven by `agent`. Returns metrics (real, unshaped rewards)."""
    obs = env.reset(seed=seed, difficulty=difficulty)
    acts = {rid: agent.act(obs[rid], env.valid_actions(rid), None if learn else 0.0) for rid in obs}
    outcomes = {}
    while not env.done():
        res = env.step(acts)
        nxt = {}
        for rid, r in res.items():
            if r["outcome"]:
                outcomes[rid] = r["outcome"]
            alive = not (r["terminated"] or r["truncated"])
            mask2 = env.valid_actions(rid) if not r["terminated"] else None
            a2 = agent.act(r["obs"], mask2, None if learn else 0.0) if alive else None
            if learn:
                agent.update(obs[rid], acts[rid], r["reward"] + r["shaping"], r["obs"], r["terminated"], mask2,
                             a2 if a2 is not None else (agent.greedy(r["obs"], mask2) if mask2 is not None else None))
            for ob in observers:
                ob(rid, obs[rid], acts[rid], r, mask2)
            if alive:
                nxt[rid] = a2
            obs[rid] = r["obs"]
        acts = nxt
    robots = env.robots.values()
    return {"success": all(o == "success" for o in outcomes.values()),
            "robot_success": float(np.mean([o == "success" for o in outcomes.values()])),
            "reward": float(sum(r.total_reward for r in robots)),
            "deliveries": int(sum(r.deliveries for r in robots)),
            "steps": env.step_count, "outcomes": outcomes}


def evaluate(agent, difficulty, seeds=EVAL_SEEDS, num_robots=2):
    env = WarehouseEnv(num_robots, difficulty, shaping=False)
    rows = [run_episode(agent, env, learn=False, seed=s) for s in seeds]
    outc = {}
    for r in rows:
        for o in r["outcomes"].values():
            outc[o] = outc.get(o, 0) + 1
    return {"episodes": len(rows), "success_rate": float(np.mean([r["success"] for r in rows])),
            "robot_success_rate": float(np.mean([r["robot_success"] for r in rows])),
            "avg_reward": float(np.mean([r["reward"] for r in rows])),
            "avg_deliveries": float(np.mean([r["deliveries"] for r in rows])),
            "avg_steps": float(np.mean([r["steps"] for r in rows])), "outcomes": outc}


def train_one(args):
    name, episodes, seed = args
    agent = ALGORITHMS[name](alpha=0.1, gamma=0.99, epsilon=1.0, seed=seed)
    env = WarehouseEnv(2, TRAIN_DIFFICULTY, shaping=True)
    eps_end, decay = 0.05, 0.05 ** (1 / (0.7 * episodes))
    curve, t0 = [], time.time()
    win = []
    for ep in range(episodes):
        ep_seed = int(np.random.SeedSequence([seed, ep]).generate_state(1, np.uint32)[0] & 0x7FFFFFFF)
        if ep_seed in EVAL_SEEDS:
            ep_seed += 1_000_000
        m = run_episode(agent, env, learn=True, seed=ep_seed)
        win.append(m)
        agent.epsilon = max(eps_end, agent.epsilon * decay)
        if (ep + 1) % 250 == 0:
            curve.append({"episode": ep + 1, "success_rate": float(np.mean([w["success"] for w in win])),
                          "avg_reward": float(np.mean([w["reward"] for w in win])),
                          "avg_deliveries": float(np.mean([w["deliveries"] for w in win])),
                          "epsilon": agent.epsilon, "q_table_size": len(agent.Q)})
            win = []
    os.makedirs(CKPT, exist_ok=True)
    agent.save(os.path.join(CKPT, f"{name}.npz"),
               {"episodes": episodes, "train_difficulty": TRAIN_DIFFICULTY, "num_robots": 2, "seed": seed,
                "train_time_s": round(time.time() - t0, 1),
                "coverage": {"visited_states": len(agent.Q),
                             "coverage_of_theoretical": len(agent.Q) / THEORETICAL_STATE_SPACE,
                             "coverage_of_reachable_bound": len(agent.Q) / REACHABLE_BOUND_MULTI}})
    return name, curve, round(time.time() - t0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=30000)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    os.makedirs(RESULTS, exist_ok=True)
    with Pool(3) as pool:
        out = pool.map(train_one, [(n, a.episodes, a.seed) for n in ALGORITHMS])
    curves = {n: c for n, c, _ in out}
    for n, c, t in out:
        print(f"{n:15s} trained in {t}s, final success {c[-1]['success_rate']:.2f}, Q rows {c[-1]['q_table_size']}")
    with open(os.path.join(RESULTS, "training_curves.json"), "w") as f:
        json.dump({"train_difficulty": TRAIN_DIFFICULTY, "episodes": a.episodes, "curves": curves}, f)

    members = {n: ALGORITHMS[n]().load(os.path.join(CKPT, f"{n}.npz")) for n in ALGORITHMS}
    agents = {**members, "ensemble": EnsembleAgent(list(members.values()), "q_average"),
              "ensemble_vote": EnsembleAgent(list(members.values()), "majority_vote")}
    evaluation = {}
    for name, ag in agents.items():
        evaluation[name] = {d: evaluate(ag, d) for d in ("easy", "medium", "hard")}
        print(f"{name:15s} eval success easy {evaluation[name]['easy']['success_rate']:.2f} | "
              f"robot success {evaluation[name]['easy']['robot_success_rate']:.2f} | reward {evaluation[name]['easy']['avg_reward']:.1f}")
    with open(os.path.join(RESULTS, "evaluation.json"), "w") as f:
        json.dump({"suite": f"{len(EVAL_SEEDS)} fixed seeds", "num_robots": 2, "evaluation": evaluation}, f, indent=2)


if __name__ == "__main__":
    main()
