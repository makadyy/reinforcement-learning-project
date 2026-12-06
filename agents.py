"""
Three different tabular RL algorithms + an Ensemble Agent + an Online (never-stops-learning) agent.

  Q-Learning   off-policy TD control: learns from the BEST next action (max Q).
  SARSA        on-policy  TD control: learns from the action it ACTUALLY takes next.
  Monte Carlo  no bootstrapping: waits until the episode ends, then learns from the real return G.
"""
import numpy as np

from warehouse_env import N_STATES, N_ACTIONS, GAMMA


def learn_r(r, info):
    """Reward used for learning = real reward + potential-based shaping (see warehouse_env.step)."""
    return r + info.get("shaping", 0.0)


class TabularAgent:
    name = "base"

    def __init__(self, alpha=0.1, gamma=GAMMA, seed=0):
        self.Q = np.zeros((N_STATES, N_ACTIONS))
        self.alpha, self.gamma = alpha, gamma
        self.rng = np.random.default_rng(seed)

    def greedy(self, s):
        q = self.Q[s]
        best = np.flatnonzero(q == q.max())
        return int(self.rng.choice(best))

    def act(self, s, eps=0.0):
        if self.rng.random() < eps:
            return int(self.rng.integers(N_ACTIONS))
        return self.greedy(s)

    def save(self, path):
        np.save(path, self.Q)

    def load(self, path):
        self.Q = np.load(path)
        return self


class QLearning(TabularAgent):
    name = "Q-Learning"

    def train_episode(self, env, eps):
        s, done, G = env.reset(), False, 0.0
        while not done:
            a = self.act(s, eps)
            s2, r, done, info = env.step(a)
            rl = learn_r(r, info)
            target = rl if done else rl + self.gamma * self.Q[s2].max()
            self.Q[s, a] += self.alpha * (target - self.Q[s, a])
            s, G = s2, G + r
        return G, info["success"]


class SARSA(TabularAgent):
    name = "SARSA"

    def train_episode(self, env, eps):
        s, done, G = env.reset(), False, 0.0
        a = self.act(s, eps)
        while not done:
            s2, r, done, info = env.step(a)
            a2 = self.act(s2, eps)
            rl = learn_r(r, info)
            target = rl if done else rl + self.gamma * self.Q[s2, a2]
            self.Q[s, a] += self.alpha * (target - self.Q[s, a])
            s, a, G = s2, a2, G + r
        return G, info["success"]


class MonteCarlo(TabularAgent):
    """First-visit Monte Carlo control.

    Step size = max(1/N(s,a), alpha): a sample average for the first visits, then constant alpha
    so it can keep up with the improving policy. Actions never tried in a state are not trusted
    by the greedy policy (their Q = 0 would look better than any real, mostly negative, return).
    """
    name = "Monte Carlo"

    def __init__(self, **kw):
        super().__init__(**kw)
        self.N = np.zeros_like(self.Q)

    def greedy(self, s):
        tried = self.N[s] > 0
        if tried.any() and not tried.all():
            q = np.where(tried, self.Q[s], -np.inf)
        else:
            q = self.Q[s]
        best = np.flatnonzero(q == q.max())
        return int(self.rng.choice(best))

    def save(self, path):
        """Store untried actions as (worst tried value - 1) so the loaded Q-table acts the same way."""
        Q = self.Q.copy()
        for s in np.flatnonzero(((self.N > 0).any(1)) & ((self.N == 0).any(1))):
            Q[s, self.N[s] == 0] = self.Q[s, self.N[s] > 0].min() - 1
        np.save(path, Q)

    def load(self, path):
        self.Q = np.load(path)
        self.N = np.ones_like(self.Q)
        return self

    def train_episode(self, env, eps):
        s, done, traj = env.reset(), False, []
        while not done:
            a = self.act(s, eps)
            s2, r, done, info = env.step(a)
            traj.append((s, a, learn_r(r, info), r))
            s = s2
        G, seen = 0.0, {}
        returns = []
        for s, a, r, _ in reversed(traj):           # compute return G_t backwards
            G = r + self.gamma * G
            returns.append((s, a, G))
        for s, a, G in reversed(returns):          # first visit = earliest time step
            if (s, a) not in seen:
                seen[(s, a)] = True
                self.N[s, a] += 1
                self.Q[s, a] += max(1.0 / self.N[s, a], self.alpha) * (G - self.Q[s, a])
        return sum(raw for *_, raw in traj), info["success"]


class EnsembleAgent:
    """Combines the decisions of the trained agents (no training of its own).

    mode="vote": each agent votes for its greedy action; majority wins.
                 Ties are broken by the averaged normalized Q-values.
    mode="avg" : Q-value averaging. Each agent's Q-row is min-max normalized first,
                 because the three algorithms learn values on different scales.
    """

    def __init__(self, agents, mode="vote", seed=0):
        self.agents, self.mode = agents, mode
        self.name = f"Ensemble ({'Majority Vote' if mode == 'vote' else 'Q-Averaging'})"
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def _norm(q):
        span = q.max() - q.min()
        return (q - q.min()) / span if span > 1e-9 else np.zeros_like(q)

    def act(self, s, eps=0.0):
        avg = np.mean([self._norm(a.Q[s]) for a in self.agents], axis=0)
        if self.mode == "avg":
            best = np.flatnonzero(avg == avg.max())
            return int(self.rng.choice(best))
        votes = np.bincount([a.greedy(s) for a in self.agents], minlength=N_ACTIONS)
        tied = np.flatnonzero(votes == votes.max())
        return int(tied[np.argmax(avg[tied])])


class OnlineQAgent(QLearning):
    """Bonus 3: keeps learning while it works (small exploration, Q-learning updates every step)."""
    name = "Online Q-Learning"

    def __init__(self, base_Q, alpha=0.1, eps=0.05, **kw):
        super().__init__(alpha=alpha, **kw)
        self.Q = base_Q.copy()
        self.eps = eps

    def learn(self, s, a, r, s2, done, info=None):
        r = learn_r(r, info or {})
        target = r if done else r + self.gamma * self.Q[s2].max()
        self.Q[s, a] += self.alpha * (target - self.Q[s, a])

    def act(self, s, eps=None):
        return super().act(s, self.eps if eps is None else eps)
