"""
Amazon-style warehouse robot environment (tabular RL).

The robot (like an Amazon/Kiva drive unit) must:
  1. drive to the pod that holds the ordered item (pick-up point),
  2. carry it to the packing station,
  3. without running out of battery, hitting the walking worker,
     or missing the delivery deadline.

Grid legend (x = column, y = row, y grows downward):
  #  storage shelves (blocked)
  P  packing station (deliver here)
  C  charging pad   (WAIT here to recharge)
  1-4 possible pick-up points (one is ordered per episode)
  .  free floor

Challenging features (requirement: at least 3):
  1. Limited battery     - every move costs energy; battery 0 = failure; must detour to the charger.
  2. Moving obstacle     - a human worker patrols the middle aisle; touching them = failure.
  3. Random events       - slippery floor: the robot may slide sideways instead of moving as asked.
  4. Deadline + random orders - the ordered pod changes every episode and must be delivered within a step limit.
"""
import numpy as np

LAYOUT = [
    "...2.....",
    ".##.##.#.",
    "1##.##.#.",
    ".........",
    ".##.##.#4",
    ".##.##3#.",
    "P.......C",
]
W, H = len(LAYOUT[0]), len(LAYOUT)

ACTIONS = ["Up", "Down", "Left", "Right", "Wait"]
MOVES = [(0, -1), (0, 1), (-1, 0), (1, 0), (0, 0)]
N_ACTIONS = len(ACTIONS)

# Worker walks back and forth along the middle aisle (row 3, x = 1..6).
WORKER_PATH = [(x, 3) for x in range(1, 7)] + [(x, 3) for x in range(5, 1, -1)]
N_PHASES = len(WORKER_PATH)  # 10

BATTERY_MAX = 30
BATTERY_BUCKET = 5
N_BAT_LEVELS = BATTERY_MAX // BATTERY_BUCKET  # 6 levels: 0-4, 5-9, ..., 25-30
CHARGE_RATE = 6

# Difficulty levels (used for testing different conditions and for the adaptive-environment bonus).
DIFFICULTY = {
    0: dict(slip=0.00, battery=(24, 30), max_steps=100),
    1: dict(slip=0.05, battery=(18, 30), max_steps=90),
    2: dict(slip=0.10, battery=(12, 30), max_steps=80),
    3: dict(slip=0.15, battery=(10, 24), max_steps=70),
}

GAMMA = 0.97

REWARD = dict(step=-1, bump=-3, pick=10, deliver=50, collision=-40, dead_battery=-40, timeout=-10)


def _find(ch):
    return [(x, y) for y, row in enumerate(LAYOUT) for x, c in enumerate(row) if c == ch]


PACK = _find("P")[0]
CHARGER = _find("C")[0]
PICKUPS = [_find(str(i))[0] for i in range(1, 5)]
SHELVES = set(_find("#"))
N_TARGETS = len(PICKUPS)

N_STATES = W * H * 2 * N_BAT_LEVELS * N_TARGETS * N_PHASES


class WarehouseEnv:
    """Gym-like API: reset() -> state, step(action) -> (state, reward, done, info)."""

    def __init__(self, difficulty=2, extra_blocked=(), seed=None):
        self.rng = np.random.default_rng(seed)
        self.extra_blocked = set(map(tuple, extra_blocked))  # used for the "layout changed" test
        self.set_difficulty(difficulty)
        # Shortest-path distance maps (BFS) to every goal, used for reward shaping.
        self.dist = {g: self._bfs(g) for g in PICKUPS + [PACK, CHARGER]}

    def _bfs(self, goal):
        d = {goal: 0}
        frontier = [goal]
        while frontier:
            nxt = []
            for x, y in frontier:
                for dx, dy in MOVES[:4]:
                    c = (x + dx, y + dy)
                    if c not in d and not self.blocked(*c):
                        d[c] = d[(x, y)] + 1
                        nxt.append(c)
            frontier = nxt
        return d

    def potential(self):
        """Phi(s) = -(moves still needed to finish the order).

        If the battery is enough: shortest route to the pod (if not carrying yet) and then to packing.
        If not: route through the charger, minus a penalty for the missing energy,
        so charging (waiting on the pad) raises Phi.
        """
        pod = PICKUPS[self.target]
        D = lambda goal, c: self.dist[goal].get(c, 30)
        rest_from = lambda c: D(PACK, c) if self.carry else D(pod, c) + D(PACK, pod)
        remaining = rest_from(self.pos)
        deficit = max(0, remaining + 2 - self.battery)
        if deficit == 0:
            return -float(remaining)
        return -float(D(CHARGER, self.pos) + rest_from(CHARGER) + deficit)

    def set_difficulty(self, level):
        self.difficulty = int(level)
        cfg = DIFFICULTY[self.difficulty]
        self.slip, self.battery_range, self.max_steps = cfg["slip"], cfg["battery"], cfg["max_steps"]

    # ---------- state ----------
    def blocked(self, x, y):
        return not (0 <= x < W and 0 <= y < H) or (x, y) in SHELVES or (x, y) in self.extra_blocked

    @property
    def worker(self):
        return WORKER_PATH[self.phase]

    def encode(self):
        x, y = self.pos
        bat = min(self.battery // BATTERY_BUCKET, N_BAT_LEVELS - 1)
        return ((((x * H + y) * 2 + self.carry) * N_BAT_LEVELS + bat) * N_TARGETS + self.target) * N_PHASES + self.phase

    def reset(self, target=None, battery=None):
        self.pos = PACK                    # robots start at the packing station
        self.carry = 0
        self.target = int(self.rng.integers(N_TARGETS)) if target is None else target
        lo, hi = self.battery_range
        self.battery = int(self.rng.integers(lo, hi + 1)) if battery is None else battery
        self.phase = int(self.rng.integers(N_PHASES))
        self.t = 0
        self.total = 0
        return self.encode()

    # ---------- dynamics ----------
    def step(self, action):
        self.t += 1
        reward = REWARD["step"]
        phi_before = self.potential()
        event = ""

        # Random event: slippery floor makes the robot slide sideways.
        if action < 4 and self.rng.random() < self.slip:
            action = int(self.rng.choice([2, 3] if action < 2 else [0, 1]))
            event = "slipped"

        dx, dy = MOVES[action]
        x, y = self.pos
        nx, ny = x + dx, y + dy
        old_worker = self.worker

        if action == 4:  # Wait
            if self.pos == CHARGER:
                self.battery = min(BATTERY_MAX, self.battery + CHARGE_RATE)
                event = "charging"
        else:
            self.battery -= 1
            if self.blocked(nx, ny):
                reward += REWARD["bump"]
                event = "bumped"
            else:
                self.pos = (nx, ny)

        # Worker moves one step along their patrol.
        self.phase = (self.phase + 1) % N_PHASES

        done, reason = False, ""
        hit = self.pos == self.worker or (self.pos == old_worker and (x, y) == self.worker)
        if hit:
            reward += REWARD["collision"]
            done, reason = True, "collision"
        else:
            if not self.carry and self.pos == PICKUPS[self.target]:
                self.carry = 1
                reward += REWARD["pick"]
                event = "picked pod"
            elif self.carry and self.pos == PACK:
                reward += REWARD["deliver"]
                done, reason = True, "delivered"
            if not done and self.battery <= 0:
                reward += REWARD["dead_battery"]
                done, reason = True, "battery dead"
            if not done and self.t >= self.max_steps:
                reward += REWARD["timeout"]
                done, reason = True, "deadline missed"

        self.total += reward
        # Potential-based reward shaping F = gamma*Phi(s') - Phi(s), with Phi(terminal) = 0.
        # Used ONLY during learning (Ng et al., 1999: it does not change the optimal policy);
        # the reward reported everywhere (total, plots, GUI) is the real environment reward.
        shaping = (0.0 if done else GAMMA * self.potential()) - phi_before
        return self.encode(), reward, done, {"event": event, "reason": reason,
                                             "success": reason == "delivered", "shaping": shaping}

    def snapshot(self):
        return {
            "robot": list(self.pos), "carry": self.carry, "battery": self.battery,
            "worker": list(self.worker), "target": list(PICKUPS[self.target]),
            "t": self.t, "total": self.total,
        }


def layout_info(extra_blocked=()):
    return {
        "width": W, "height": H, "shelves": sorted(SHELVES), "pack": PACK, "charger": CHARGER,
        "pickups": PICKUPS, "worker_path": WORKER_PATH, "extra_blocked": [list(c) for c in extra_blocked],
        "battery_max": BATTERY_MAX, "difficulty": DIFFICULTY, "actions": ACTIONS,
    }
