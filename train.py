"""
Train the 3 RL agents, build the ensembles, run all experiments and save models + plots.

    python train.py              # full run
    python train.py --episodes 5000   # quick run
"""
import argparse
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from agents import QLearning, SARSA, MonteCarlo, EnsembleAgent, OnlineQAgent
from warehouse_env import WarehouseEnv, DIFFICULTY

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS, RESULTS = os.path.join(HERE, "models"), os.path.join(HERE, "results")
TRAIN_LEVEL = 2
CHANGED_LAYOUT = [(3, 2)]   # a pallet dropped in the middle aisle (used for the online-learning test)
COLORS = {"Q-Learning": "#e4572e", "SARSA": "#29335c", "Monte Carlo": "#669bbc",
          "Ensemble (Majority Vote)": "#17a398", "Ensemble (Q-Averaging)": "#f3a712"}


def eps_schedule(ep, n, start=1.0, end=0.05, frac=0.7):
    return max(end, start - (start - end) * ep / (frac * n))


def rolling(x, w=500):
    x = np.asarray(x, float)
    if len(x) < w:
        return x
    c = np.cumsum(np.insert(x, 0, 0))
    return (c[w:] - c[:-w]) / w


def train(agent, n, seed):
    env = WarehouseEnv(TRAIN_LEVEL, seed=seed)
    rewards, success = [], []
    for ep in range(n):
        G, ok = agent.train_episode(env, eps_schedule(ep, n))
        rewards.append(G)
        success.append(ok)
    return rewards, success


def evaluate(agent, level, n=500, extra_blocked=(), seed=123):
    env = WarehouseEnv(level, extra_blocked=extra_blocked, seed=seed)
    R, S, T, reasons = [], [], [], {}
    for _ in range(n):
        s, done = env.reset(), False
        while not done:
            s, r, done, info = env.step(agent.act(s, 0.0))
        R.append(env.total); S.append(info["success"]); T.append(env.t)
        reasons[info["reason"]] = reasons.get(info["reason"], 0) + 1
    return {"avg_reward": float(np.mean(R)), "success_rate": float(np.mean(S)),
            "avg_steps": float(np.mean(T)), "outcomes": reasons}


def adaptive_experiment(n, seed):
    """Bonus 4: the environment raises/lowers its own difficulty based on the agent's recent success rate."""
    env = WarehouseEnv(0, seed=seed)
    agent = QLearning(seed=seed)
    window, levels = [], []
    for ep in range(n):
        _, ok = agent.train_episode(env, eps_schedule(ep, n))
        window.append(ok)
        window = window[-200:]
        if len(window) == 200:
            rate = np.mean(window)
            if rate > 0.80 and env.difficulty < 3:
                env.set_difficulty(env.difficulty + 1); window = []
            elif rate < 0.40 and env.difficulty > 0:
                env.set_difficulty(env.difficulty - 1); window = []
        levels.append(env.difficulty)
    fixed = QLearning(seed=seed)
    env_fixed = WarehouseEnv(3, seed=seed)
    for ep in range(n):
        fixed.train_episode(env_fixed, eps_schedule(ep, n))
    agent.save(os.path.join(MODELS, "adaptive_qlearning.npy"))
    return levels, evaluate(agent, 3), evaluate(fixed, 3)


def online_experiment(base_Q, n=3000, seed=7):
    """Bonus 3: the warehouse layout changes. A fixed policy vs an agent that keeps learning online."""
    fixed = QLearning(); fixed.Q = base_Q.copy()
    online = OnlineQAgent(base_Q)
    out = {}
    for name, agent in [("Fixed policy", fixed), ("Online learning", online)]:
        env = WarehouseEnv(TRAIN_LEVEL, extra_blocked=CHANGED_LAYOUT, seed=seed)
        succ = []
        for _ in range(n):
            s, done = env.reset(), False
            while not done:
                a = agent.act(s) if name == "Online learning" else agent.act(s, 0.0)
                s2, r, done, info = env.step(a)
                if name == "Online learning":
                    agent.learn(s, a, r, s2, done, info)
                s = s2
            succ.append(info["success"])
        out[name] = succ
    online.save(os.path.join(MODELS, "online_qlearning.npy"))
    after = QLearning(); after.Q = online.Q
    out["greedy_success"] = {"Fixed policy": evaluate(fixed, TRAIN_LEVEL, extra_blocked=CHANGED_LAYOUT)["success_rate"],
                             "Online learning (after adapting)": evaluate(after, TRAIN_LEVEL, extra_blocked=CHANGED_LAYOUT)["success_rate"]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=80000)
    args = ap.parse_args()
    n = args.episodes
    os.makedirs(MODELS, exist_ok=True); os.makedirs(RESULTS, exist_ok=True)

    agents = [QLearning(seed=1), SARSA(seed=2), MonteCarlo(seed=3)]
    curves, train_time = {}, {}
    for ag in agents:
        t0 = time.time()
        curves[ag.name] = train(ag, n, seed=42)       # same seed = same orders/battery for a fair comparison
        train_time[ag.name] = round(time.time() - t0, 1)
        ag.save(os.path.join(MODELS, ag.name.lower().replace(" ", "_").replace("-", "") + ".npy"))
        print(f"{ag.name:12s} trained in {train_time[ag.name]}s | last-1000 success "
              f"{np.mean(curves[ag.name][1][-1000:]):.2f}")

    all_agents = agents + [EnsembleAgent(agents, "vote"), EnsembleAgent(agents, "avg")]
    evals = {ag.name: {lvl: evaluate(ag, lvl) for lvl in DIFFICULTY} for ag in all_agents}
    for name, e in evals.items():
        print(f"{name:26s} level 2: success {e[2]['success_rate']:.2f}  reward {e[2]['avg_reward']:.1f}")

    # Learning speed: first episode where the rolling success rate reaches 70% of the final rate.
    convergence = {}
    for name, (_, s) in curves.items():
        rs = rolling(s, 500)
        target = 0.7 * rs[-1]
        hit = np.flatnonzero(rs >= target)
        convergence[name] = int(hit[0] + 500) if len(hit) else None

    print("adaptive environment experiment ...")
    levels, adapt_eval, fixed_eval = adaptive_experiment(min(n, 40000), seed=11)
    print("online learning experiment ...")
    online = online_experiment(agents[0].Q)

    # ---------------- plots ----------------
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for name, (r, s) in curves.items():
        ax[0].plot(rolling(r), label=name, color=COLORS[name])
        ax[1].plot(rolling(s), label=name, color=COLORS[name])
    ax[0].set_title("Learning curve: average reward (rolling 500)"); ax[0].set_xlabel("episode")
    ax[1].set_title("Learning curve: success rate (rolling 500)"); ax[1].set_xlabel("episode")
    for a in ax: a.legend(); a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(RESULTS, "learning_curves.png"), dpi=110); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    names = list(evals)
    for i, metric in enumerate(["success_rate", "avg_reward"]):
        vals = [evals[k][TRAIN_LEVEL][metric] for k in names]
        ax[i].bar(range(len(names)), vals, color=[COLORS[k] for k in names])
        ax[i].set_xticks(range(len(names)), [k.replace("Ensemble ", "Ens.\n") for k in names], fontsize=8)
        ax[i].set_title(f"{metric.replace('_', ' ').title()} (difficulty {TRAIN_LEVEL}, 500 test episodes)")
        for j, v in enumerate(vals): ax[i].text(j, v, f"{v:.2f}" if i == 0 else f"{v:.0f}", ha="center", va="bottom")
    fig.tight_layout(); fig.savefig(os.path.join(RESULTS, "agent_comparison.png"), dpi=110); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for k in names:
        ax.plot(list(DIFFICULTY), [evals[k][l]["success_rate"] for l in DIFFICULTY], "o-", label=k, color=COLORS[k])
    ax.set_xticks(list(DIFFICULTY), [f"L{l}\nslip {DIFFICULTY[l]['slip']}" for l in DIFFICULTY])
    ax.set_title("Success rate under different environment conditions"); ax.set_ylabel("success rate")
    ax.legend(fontsize=8); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(RESULTS, "conditions.png"), dpi=110); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    ax[0].plot(levels, color="#29335c"); ax[0].set_title("Bonus 4 - adaptive environment: difficulty level during training")
    ax[0].set_xlabel("episode"); ax[0].set_yticks(range(4))
    ax[1].bar(["Adaptive curriculum", "Fixed (hardest)"], [adapt_eval["success_rate"], fixed_eval["success_rate"]],
              color=["#17a398", "#e4572e"])
    ax[1].set_title("Success rate on the hardest level (L3)")
    fig.tight_layout(); fig.savefig(os.path.join(RESULTS, "bonus_adaptive.png"), dpi=110); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    for k, c in [("Fixed policy", "#e4572e"), ("Online learning", "#17a398")]:
        ax[0].plot(rolling(online[k], 300), label=k, color=c)
    ax[0].set_title("Bonus 3 - layout changed (aisle blocked): success while working")
    ax[0].set_xlabel("episode after the change"); ax[0].set_ylabel("success rate (rolling 300)"); ax[0].legend(); ax[0].grid(alpha=.3)
    g = online["greedy_success"]
    ax[1].bar(list(g), list(g.values()), color=["#e4572e", "#17a398"])
    for j, v in enumerate(g.values()): ax[1].text(j, v, f"{v:.2f}", ha="center", va="bottom")
    ax[1].set_title("Success on the changed layout (500 test episodes)")
    fig.tight_layout(); fig.savefig(os.path.join(RESULTS, "bonus_online.png"), dpi=110); plt.close(fig)

    summary = {
        "episodes": n, "train_level": TRAIN_LEVEL, "train_time_s": train_time, "convergence_episode": convergence,
        "evaluation": evals,
        "bonus_adaptive": {"adaptive": adapt_eval, "fixed_hardest": fixed_eval},
        "bonus_online": online.pop("greedy_success"),
        "changed_layout": CHANGED_LAYOUT,
    }
    with open(os.path.join(RESULTS, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(summary["bonus_online"])
    print("done -> models/ and results/")


if __name__ == "__main__":
    main()
