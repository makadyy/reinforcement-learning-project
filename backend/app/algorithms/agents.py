"""
Tabular agents (ARCHITECTURE §5.2). One base class; the algorithms differ ONLY in their learning target.

  Q-Learning      target = r + γ · max_{a' ∈ valid(s')} Q(s', a')
  SARSA           target = r + γ · Q(s', a')       a' = the action the behaviour policy will actually take
  Expected SARSA  target = r + γ · Σ_a π(a|s') Q(s', a)   π = ε-greedy over valid(s') at the current ε
  terminated      target = r   (truncated still bootstraps)

Q-tables are sparse: state_id -> float32[8], rows created lazily at q_init.
"""
import hashlib
import json
import os
import tempfile
import uuid
from datetime import datetime, timezone
from app.environment.env import (ACTIONS, ENCODER_VERSION, STATE_FEATURE_ORDER, STATE_RADICES,
                                 THEORETICAL_STATE_SPACE)
from app.environment.layout import LAYOUT_ID
from app.environment.task_allocation import TASK_ALLOCATION_ID

import numpy as np

N_ACTIONS = 8
ACTION_SPACE_VERSION = "warehouse-actions-v1"


def task_terminal(terminated, truncated=False):
    """Whether an episode transition ends the OMNISTOCK task for learning.

    Deadline/time-limit failure is terminal for this task, even though APIs keep
    Gym-style ``terminated`` and ``truncated`` fields separate.
    """
    return bool(terminated or truncated)


class TabularAgent:
    algorithm = "base"

    def encoder_signature(self):
        """Encoder contract written to and required from checkpoint metadata."""
        return {"encoder": ENCODER_VERSION, "state_radices": list(STATE_RADICES),
                "state_feature_order": list(STATE_FEATURE_ORDER),
                "theoretical_state_space": THEORETICAL_STATE_SPACE}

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

    def update(self, s, a, r, s2, terminated, mask2=None, a2=None, bootstrap_value=None):
        if terminated:
            target = r
        else:
            boot = self.bootstrap(s2, mask2, a2) if bootstrap_value is None else float(bootstrap_value)
            target = r + self.gamma * boot
        q = self.row(s)
        q[a] += self.alpha * (target - q[a])
        self.updates += 1

    # ---- checkpoints
    def save(self, path, meta=None):
        directory = os.path.dirname(os.path.abspath(path))
        os.makedirs(directory, exist_ok=True)
        keys = np.fromiter(self.Q.keys(), dtype=np.int64, count=len(self.Q))
        vals = np.stack(list(self.Q.values())) if self.Q else np.zeros((0, N_ACTIONS), np.float32)
        fd, tmp_npz = tempfile.mkstemp(prefix=".omnistock_checkpoint_", suffix=".npz", dir=directory)
        os.close(fd)
        fd, tmp_json = tempfile.mkstemp(prefix=".omnistock_meta_", suffix=".json", dir=directory)
        os.close(fd)
        meta_path = os.path.splitext(path)[0] + ".json"
        try:
            np.savez_compressed(tmp_npz, keys=keys, values=vals)
            os.replace(tmp_npz, path)
            digest = hashlib.sha256()
            with open(path, "rb") as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    digest.update(chunk)
            payload = {
                **(meta or {}),
                "schema_version": 4,
                "algorithm": self.algorithm,
                "encoder": self.encoder_signature()["encoder"],
                "encoder_version": self.encoder_signature()["encoder"],
                "state_radices": self.encoder_signature()["state_radices"],
                "state_feature_order": self.encoder_signature()["state_feature_order"],
                "action_space_version": ACTION_SPACE_VERSION,
                "actions": list(ACTIONS),
                "layout_id": LAYOUT_ID,
                "task_allocation": (meta or {}).get("task_allocation", TASK_ALLOCATION_ID),
                "theoretical_state_space": self.encoder_signature()["theoretical_state_space"],
                "q_table_size": len(self.Q),
                "alpha": self.alpha,
                "gamma": self.gamma,
                "hyperparameters": {"alpha": self.alpha, "gamma": self.gamma,
                                    "epsilon": self.epsilon, "q_init": self.q_init},
                "difficulty_training_schedule": (meta or {}).get("difficulty_training_schedule",
                    (meta or {}).get("training_difficulties", (meta or {}).get("train_difficulty"))),
                "training_seed": (meta or {}).get("training_seed", (meta or {}).get("seed")),
                "episode_count": (meta or {}).get("episode_count", (meta or {}).get("episodes")),
                "parent_checkpoint_id": (meta or {}).get("parent_checkpoint_id",
                    (meta or {}).get("parent_checkpoint")),
                "evaluation_summary": (meta or {}).get("evaluation_summary"),
                "training_timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "sha256": digest.hexdigest(),
                "checkpoint_sha256": digest.hexdigest(),
            }
            with open(tmp_json, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2, allow_nan=False)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_json, meta_path)
        finally:
            for temp in (tmp_npz, tmp_json):
                try:
                    if os.path.exists(temp):
                        os.remove(temp)
                except OSError:
                    pass

    def load(self, path):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        meta_path = os.path.splitext(path)[0] + ".json"
        if not os.path.isfile(meta_path):
            raise ValueError(f"Checkpoint metadata is missing: {meta_path}")
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
        except (OSError, ValueError) as exc:
            raise ValueError(f"Checkpoint metadata is invalid: {exc}") from exc
        sig = self.encoder_signature()
        if (meta.get("encoder") != sig["encoder"] or meta.get("encoder_version") != sig["encoder"]
                or meta.get("schema_version") != 4
                or meta.get("state_radices") != sig["state_radices"]
                or meta.get("state_feature_order") != sig["state_feature_order"]
                or meta.get("action_space_version") != ACTION_SPACE_VERSION
                or meta.get("actions") != list(ACTIONS)
                or meta.get("layout_id") != LAYOUT_ID
                or meta.get("task_allocation") != TASK_ALLOCATION_ID
                or meta.get("theoretical_state_space") != sig["theoretical_state_space"]):
            raise ValueError(f"Checkpoint schema/layout/encoder mismatch; retrain for {LAYOUT_ID} / {sig['encoder']}.")
        if meta.get("algorithm") != self.algorithm:
            raise ValueError(f"Checkpoint algorithm mismatch: expected {self.algorithm}, got {meta.get('algorithm')!r}.")
        digest = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
        if (not meta.get("sha256") or digest.hexdigest() != meta["sha256"]
                or meta.get("checkpoint_sha256") != digest.hexdigest()):
            raise ValueError("Checkpoint checksum mismatch; the policy file may be partial or corrupted.")
        with np.load(path, allow_pickle=False) as d:
            keys = d["keys"]
            values = d["values"]
            if keys.ndim != 1 or values.ndim != 2 or values.shape != (len(keys), N_ACTIONS):
                raise ValueError("Checkpoint Q-table has an invalid shape.")
            if len(set(int(k) for k in keys)) != len(keys):
                raise ValueError("Checkpoint contains duplicate state IDs.")
            if len(keys) and (int(keys.min()) < 0 or int(keys.max()) >= sig["theoretical_state_space"]):
                raise ValueError(f"Checkpoint contains state IDs outside the {sig['encoder']} state space.")
            if not np.isfinite(values).all():
                raise ValueError("Checkpoint contains NaN or infinite Q-values.")
            if int(meta.get("q_table_size", -1)) != len(keys):
                raise ValueError("Checkpoint metadata row count does not match the Q-table.")
            q_new = {int(k): v.astype(np.float32) for k, v in zip(keys, values)}
        self.Q = q_new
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


class RobotPolicySet:
    """One independent policy/Q-table per robot, trained against a shared team reward."""

    def __init__(self, policies):
        if not policies:
            raise ValueError("RobotPolicySet requires at least one robot policy")
        self.policies = dict(policies)
        algorithms = {getattr(p, "algorithm", None) for p in self.policies.values()}
        if len(algorithms) != 1:
            raise ValueError("All robot policies in a policy set must use the same algorithm")
        self.algorithm = next(iter(algorithms))

    def policy_for(self, robot_id):
        if robot_id in self.policies:
            return self.policies[robot_id]
        # Single-robot runs may reuse the first policy from a two-policy training set.
        if len(self.policies) == 1:
            return next(iter(self.policies.values()))
        raise KeyError(f"No independent policy exists for {robot_id}")

    def act_for(self, robot_id, state, mask, eps=None):
        return self.policy_for(robot_id).act(state, mask, eps)

    def bootstrap_for(self, robot_id, state, mask, action):
        return self.policy_for(robot_id).bootstrap(state, mask, action)

    def update_for(self, robot_id, *args, **kwargs):
        return self.policy_for(robot_id).update(*args, **kwargs)

    @property
    def epsilon(self):
        return float(np.mean([p.epsilon for p in self.policies.values() if hasattr(p, "epsilon")]))

    @epsilon.setter
    def epsilon(self, value):
        for policy in self.policies.values():
            if hasattr(policy, "epsilon"):
                policy.epsilon = float(value)

    @property
    def updates(self):
        return sum(int(getattr(p, "updates", 0)) for p in self.policies.values())

    @property
    def q_table_size(self):
        return sum(len(getattr(p, "Q", {})) for p in self.policies.values())

    def save(self, path, meta=None):
        """Save paired policies beside a base path, with explicit robot identity."""
        base, ext = os.path.splitext(path)
        saved = {}
        shared_meta = dict(meta or {})
        shared_meta.setdefault("policy_pair_id", uuid.uuid4().hex)
        for robot_id, policy in self.policies.items():
            robot_path = f"{base}_{robot_id}{ext or '.npz'}"
            saved[robot_id] = policy.save(robot_path, {**shared_meta, "robot_id": robot_id,
                                                       "independent_policy": True})
        return saved


class RobotEnsemblePolicySet(RobotPolicySet):
    """Read-only ensemble per robot; each robot votes only across its own checkpoints."""

    def __init__(self, policies):
        super().__init__(policies)
        self.algorithm = "ensemble"



class EnsembleAgent:
    """Decision-time ensemble over compatible tabular members (same encoder + action semantics).

    q_average     : argmax of the mean Q over members that have seen the state.
    majority_vote : each member votes its own greedy action; ties between vote counts
                    are broken by the mean Q, then by the lowest action index.
    Every tie-break is deterministic (no RNG), so a fixed state always yields the
    same action. ``last_decision`` keeps member actions for debugging telemetry.

    Online learning updates every member with its own rule on the executed
    transition (callers pass deep-copied children so frozen parents never change).
    """
    algorithm = "ensemble"

    def __init__(self, members, strategy="q_average", seed=0):
        if strategy not in ("q_average", "majority_vote"):
            raise ValueError(f"Unknown ensemble strategy {strategy!r}")
        self.members, self.strategy = members, strategy
        self.unseen = 0
        self.updates = 0
        self.epsilon = 0.0
        self.last_decision = None

    @staticmethod
    def _argmax(values, actions):
        best = values.max()
        return int(actions[np.flatnonzero(np.abs(values - best) < 1e-9)[0]])

    def act(self, s, mask, eps=0.0):
        valid = np.flatnonzero(mask)
        rows = [m.Q[s] for m in self.members if s in m.Q]
        if not rows:
            self.unseen += 1
            action = 4 if mask[4] else int(valid[0])          # deterministic fallback: WAIT
            self.last_decision = {"member_actions": [None] * len(self.members), "action": action, "unseen": True}
            return action
        avg = np.mean(rows, axis=0)[valid]
        member_actions = [self._argmax(m.Q[s][valid], valid) if s in m.Q else None for m in self.members]
        if self.strategy == "q_average":
            action = self._argmax(avg, valid)
        else:
            votes = np.zeros(N_ACTIONS)
            for a in member_actions:
                if a is not None:
                    votes[a] += 1
            top = np.flatnonzero(votes == votes[valid].max())
            top = np.array([a for a in top if mask[a]])
            top_avg = np.array([avg[list(valid).index(a)] for a in top])
            action = self._argmax(top_avg, top)
        self.last_decision = {"member_actions": member_actions, "action": action, "unseen": False}
        return action

    def _next_action(self, s2, mask2, a2):
        """On-policy next action for SARSA members: the ensemble's own greedy choice at s2."""
        if a2 is not None or s2 is None or mask2 is None:
            return a2
        saved = self.last_decision
        a2 = self.act(s2, mask2, 0.0)
        self.last_decision = saved
        return a2

    def bootstrap(self, s2, mask2, a2):
        a2 = self._next_action(s2, mask2, a2)
        return float(np.mean([m.bootstrap(s2, mask2, a2) for m in self.members]))

    def update(self, s, a, r, s2, terminated, mask2=None, a2=None, bootstrap_value=None):
        # Each member learns with its own target (bootstrap_value is the ensemble mean and is not reused).
        a2 = None if terminated else self._next_action(s2, mask2, a2)
        for m in self.members:
            m.update(s, a, r, s2, terminated, mask2=mask2, a2=a2)
        self.updates += 1
