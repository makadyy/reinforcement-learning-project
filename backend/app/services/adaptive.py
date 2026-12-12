"""Adaptive environment controller (Bonus 4): performance-driven difficulty for the NEXT episode.

Inputs per finished episode: team success, average reward (team return) and
delivery completion. Decision rules (all must hold):

  * at least ``min_observations`` episodes since the last change (evidence window);
  * no change during ``cooldown`` episodes after a transition;
  * promote when rolling success >= ``up_success`` AND completion >= ``up_completion``;
  * demote when rolling success <= ``down_success`` OR completion <= ``down_completion``;
  * the band between the thresholds is a hysteresis zone: no change;
  * bounded to easy <-> medium <-> hard, one level per transition.

The controller never touches a running episode: ``record`` returns a *proposal*
that the simulation applies when it builds the next episode. Every decision is
logged with its reason so the UI can show why.
"""
from __future__ import annotations

from collections import deque

LEVELS = ("easy", "medium", "hard")


class AdaptiveDifficultyController:
    def __init__(self, window=5, min_observations=5, cooldown=2, up_success=0.80, up_completion=0.90,
                 down_success=0.30, down_completion=0.50):
        if not (0 <= down_success < up_success <= 1 and 0 <= down_completion < up_completion <= 1):
            raise ValueError("Thresholds must leave a hysteresis band (down < up)")
        self.window, self.min_observations, self.cooldown = int(window), int(min_observations), int(cooldown)
        self.up_success, self.up_completion = up_success, up_completion
        self.down_success, self.down_completion = down_success, down_completion
        self.reset()

    def reset(self):
        self.history = deque(maxlen=self.window)
        self.cooldown_remaining = 0
        self.pending = None            # difficulty proposed for the next episode
        self.last_decision = None
        self.transitions = []

    def rolling(self):
        n = len(self.history)
        if not n:
            return {"episodes": 0, "success_rate": None, "avg_reward": None, "completion": None}
        return {"episodes": n,
                "success_rate": sum(h["success"] for h in self.history) / n,
                "avg_reward": sum(h["reward"] for h in self.history) / n,
                "completion": sum(h["completion"] for h in self.history) / n}

    def decide(self, current):
        """Pure decision from the current evidence (does not mutate)."""
        if current not in LEVELS:
            return None, f"unknown difficulty {current!r}"
        r = self.rolling()
        if self.cooldown_remaining > 0:
            return None, f"cooldown: {self.cooldown_remaining} more episode(s) before another change"
        if r["episodes"] < self.min_observations:
            return None, f"collecting evidence: {r['episodes']}/{self.min_observations} episodes"
        idx = LEVELS.index(current)
        if r["success_rate"] >= self.up_success and r["completion"] >= self.up_completion:
            if idx < len(LEVELS) - 1:
                return LEVELS[idx + 1], (f"success {r['success_rate']:.0%} >= {self.up_success:.0%} and completion "
                                         f"{r['completion']:.0%} >= {self.up_completion:.0%}: harder next episode")
            return None, "already at the hardest level"
        if r["success_rate"] <= self.down_success or r["completion"] <= self.down_completion:
            if idx > 0:
                return LEVELS[idx - 1], (f"success {r['success_rate']:.0%} <= {self.down_success:.0%} or completion "
                                         f"{r['completion']:.0%} <= {self.down_completion:.0%}: easier next episode")
            return None, "already at the easiest level"
        return None, (f"hysteresis band: success {r['success_rate']:.0%}, completion {r['completion']:.0%} "
                      f"between thresholds, keep {current}")

    def record(self, current, success, reward, completion):
        """Add one finished episode; return the difficulty for the next episode (or None)."""
        if self.cooldown_remaining > 0:
            self.cooldown_remaining -= 1
        self.history.append({"success": bool(success), "reward": float(reward), "completion": float(completion)})
        nxt, reason = self.decide(current)
        self.last_decision = {"current": current, "next": nxt, "reason": reason, "rolling": self.rolling()}
        if nxt is not None:
            self.transitions.append({"from": current, "to": nxt, "reason": reason, "rolling": self.rolling()})
            self.history.clear()                   # new level needs fresh evidence
            self.cooldown_remaining = self.cooldown
        self.pending = nxt
        return nxt

    def state(self, current):
        return {"current": current, "pending_next": self.pending, "rolling": self.rolling(),
                "cooldown_remaining": self.cooldown_remaining, "min_observations": self.min_observations,
                "window": self.window, "last_decision": self.last_decision, "transitions": self.transitions[-10:],
                "thresholds": {"up_success": self.up_success, "up_completion": self.up_completion,
                               "down_success": self.down_success, "down_completion": self.down_completion},
                "applies": "next episode only"}
