"""
Tabular agents (ARCHITECTURE §5.2). One base class; the algorithms differ ONLY in their learning target.

  Q-Learning      target = r + γ · max_{a' ∈ valid(s')} Q(s', a')
  SARSA           target = r + γ · Q(s', a')       a' = the action the behaviour policy will actually take
  Expected SARSA  target = r + γ · Σ_a π(a|s') Q(s', a)   π = ε-greedy over valid(s') at the current ε
  terminated      target = r   (truncated still bootstraps)

Q-tables are sparse: state_id -> float32[8], rows created lazily at q_init.
"""
import json
import os

import numpy as np

N_ACTIONS = 8


class TabularAgent:
    algorithm = "base"

    def __init__(self, alpha=0.1, gamma=0.99, epsilon=1.0, q_init=0.0, seed=0):
        self.Q = {}
        self.alpha, self.gamma, self.epsilon, self.q_init = alpha, gamma, epsilon, q_init
        self.rng = np.random.default_rng(seed)
        self.updates = 0

    def row(self, s):
        r = self.Q.get(s)
        if r is None:
            r = self.Q[s] = np.full(N_ACTIONS, self.q_init, dtype=np.float32)
        return r

    def greedy(self, s, mask):
        valid = np.flatnonzero(mask)
        q = self.Q.get(s)
        if q is None:
            return int(self.rng.choice(valid))
        qv = q[valid]
        best = valid[np.abs(qv - qv.max()) < 1e-9]
        return int(self.rng.choice(best))

    def act(self, s, mask, eps=None):
        eps = self.epsilon if eps is None else eps
        if self.rng.random() < eps:
            return int(self.rng.choice(np.flatnonzero(mask)))
        return self.greedy(s, mask)

    def bootstrap(self, s2, mask2, a2):
        raise NotImplementedError

    def update(self, s, a, r, s2, terminated, mask2=None, a2=None):
        target = r if terminated else r + self.gamma * self.bootstrap(s2, mask2, a2)
        q = self.row(s)
        q[a] += self.alpha * (target - q[a])
        self.updates += 1

    # ---- checkpoints
    def save(self, path, meta=None):
        keys = np.fromiter(self.Q.keys(), dtype=np.int64, count=len(self.Q))
        vals = np.stack(list(self.Q.values())) if self.Q else np.zeros((0, N_ACTIONS), np.float32)
        np.savez_compressed(path, keys=keys, values=vals)
        with open(os.path.splitext(path)[0] + ".json", "w") as f:
            json.dump({"algorithm": self.algorithm, "encoder": "se-1.1", "q_table_size": len(self.Q),
                       "alpha": self.alpha, "gamma": self.gamma, **(meta or {})}, f, indent=2)

    def load(self, path):
        d = np.load(path)
        self.Q = {int(k): v.astype(np.float32) for k, v in zip(d["keys"], d["values"])}
        return self


class QLearning(TabularAgent):
    algorithm = "q_learning"

    def bootstrap(self, s2, mask2, a2):
        q = self.Q.get(s2)
        if q is None:
            return self.q_init
        return float(q[np.flatnonzero(mask2)].max())


class SARSA(TabularAgent):
    algorithm = "sarsa"

    def bootstrap(self, s2, mask2, a2):
        q = self.Q.get(s2)
        return self.q_init if q is None else float(q[a2])


class ExpectedSARSA(TabularAgent):
    algorithm = "expected_sarsa"

    def bootstrap(self, s2, mask2, a2):
        q = self.Q.get(s2)
        if q is None:
            return self.q_init
        valid = np.flatnonzero(mask2)
        qv = q[valid]
        greedy = np.abs(qv - qv.max()) < 1e-9
        pi = np.full(len(valid), self.epsilon / len(valid))
        pi[greedy] += (1 - self.epsilon) / greedy.sum()
        return float(pi @ qv)


ALGORITHMS = {"q_learning": QLearning, "sarsa": SARSA, "expected_sarsa": ExpectedSARSA}


class EnsembleAgent:
    """Not trained. Combines three read-only learned policies at decision time (ARCHITECTURE §5.3)."""
    algorithm = "ensemble"

    def __init__(self, members, strategy="q_average", seed=0):
        self.members, self.strategy = members, strategy
        self.rng = np.random.default_rng(seed)
        self.unseen = 0

    def act(self, s, mask, eps=0.0):
        valid = np.flatnonzero(mask)
        rows = [m.Q[s] for m in self.members if s in m.Q]
        if not rows:
            self.unseen += 1
            return int(self.rng.choice(valid))
        avg = np.mean(rows, axis=0)[valid]
        if self.strategy == "q_average":
            best = valid[np.abs(avg - avg.max()) < 1e-9]
            return int(self.rng.choice(best))
        votes = np.zeros(N_ACTIONS)
        for r in rows:
            qv = r[valid]
            votes[valid[int(np.argmax(qv))]] += 1
        top = np.flatnonzero(votes == votes.max())
        top_avg = np.array([avg[list(valid).index(a)] for a in top])
        best = top[np.abs(top_avg - top_avg.max()) < 1e-9]
        return int(self.rng.choice(best))
