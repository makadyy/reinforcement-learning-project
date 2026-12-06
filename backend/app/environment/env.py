"""
OMNISTOCK WarehouseEnv: the single source of truth for transitions (ARCHITECTURE §4).

Implements the reference 12x12 layout with 1..2 robots, 8 actions, moving forklifts on patrol
routes (planned one tick ahead), random aisle blockages / charger outages, battery, package
queues with deadlines, simultaneous collision resolution and the se-1.1 state encoder.
"""
import math
from dataclasses import dataclass, field

import numpy as np

from .layout import (W, H, FREE, SHELVES, PICKUPS, DELIVERIES, CHARGERS, PATROLS, ROBOT_STARTS,
                     BLOCKABLE, MOVES, STATION_NAMES, TARGET_ID, STATIC_DIST, bfs_dist, bfs_path, connected)

ACTIONS = ["UP", "DOWN", "LEFT", "RIGHT", "WAIT", "CHARGE", "PICKUP", "DELIVER"]
N_ACTIONS = 8
WAIT, CHARGE, PICKUP, DELIVER = 4, 5, 6, 7

STATE_FEATURE_ORDER = ["x", "y", "task_stage", "target_id", "battery_bucket", "deadline_bucket",
                       "nbr_up", "nbr_right", "nbr_down", "nbr_left", "charger_state"]
STATE_RADICES = [12, 12, 2, 9, 4, 3, 3, 3, 3, 3, 3]
THEORETICAL_STATE_SPACE = math.prod(STATE_RADICES)  # 7,558,272
ENCODER_VERSION = "se-1.1"

DIFFICULTY = {
    "easy":   dict(num_packages_per_robot=2, moving_obstacles=1, obstacle_move_period=2, obstacle_pause_prob=0.30,
                   event_rate_per_step=0.005, deadline_tightness=2.5, max_steps=220),
    "medium": dict(num_packages_per_robot=3, moving_obstacles=2, obstacle_move_period=1, obstacle_pause_prob=0.15,
                   event_rate_per_step=0.015, deadline_tightness=1.8, max_steps=320),
    "hard":   dict(num_packages_per_robot=4, moving_obstacles=3, obstacle_move_period=1, obstacle_pause_prob=0.05,
                   event_rate_per_step=0.030, deadline_tightness=1.4, max_steps=420),
}
BATTERY = dict(capacity=100, move_cost=2, idle_cost=1, charge_rate=10, warning_percent=20)
REWARD = dict(delivery_reward=100.0, pickup_reward=15.0, collision_penalty=-30.0, battery_depletion_penalty=-50.0,
              deadline_violation_penalty=-20.0, step_penalty=-0.1, invalid_action_penalty=-2.0, shaping_gamma=0.99)
BASE_DEADLINE_SLACK = 10
MAX_CONCURRENT_EVENTS = 2
STREAMS = ("scenario", "dynamics", "obstacles", "events", "exploration")


def make_streams(seed):
    return {n: np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy=seed, spawn_key=(i,))))
            for i, n in enumerate(STREAMS)}


@dataclass
class Package:
    id: str
    pickup: int
    delivery: int
    deadline: int
    state: str = "waiting"          # waiting | carried | delivered
    overdue: bool = False
    delivered_late: bool = False


@dataclass
class Robot:
    id: str
    pos: tuple
    battery: float
    queue: list
    status: str = "active"          # active | finished | crashed | depleted | timeout
    current: int = 0
    heading: int = 1
    last_action: str = "WAIT"
    anim: str = "idle"              # idle | moving | waiting | charging | picking_up | delivering | ...
    total_reward: float = 0.0
    deliveries: int = 0
    collisions: int = 0
    invalid_actions: int = 0
    warned: bool = False

    @property
    def package(self):
        return self.queue[self.current] if self.current < len(self.queue) else None

    @property
    def carrying(self):
        p = self.package
        return p is not None and p.state == "carried"


@dataclass
class Obstacle:
    id: str
    route: list
    idx: int
    direction: int
    pos: tuple = None
    next: tuple = None


@dataclass
class Event:
    kind: str           # blockage | charger_outage
    cell: tuple
    until: int
    id: int = 0


class WarehouseEnv:
    def __init__(self, num_robots=2, difficulty="easy", shaping=True):
        assert num_robots in (1, 2)
        self.robot_ids = list(ROBOT_STARTS)[:num_robots]
        self.shaping = shaping
        self.difficulty = difficulty
        self.cfg = dict(DIFFICULTY[difficulty])
        self.episode_seed = None

    # ------------------------------------------------------------------ reset
    def reset(self, seed=None, difficulty=None):
        if difficulty:
            self.difficulty, self.cfg = difficulty, dict(DIFFICULTY[difficulty])
        self.episode_seed = int(np.random.SeedSequence().generate_state(1)[0] & 0x7FFFFFFF) if seed is None else int(seed)
        self.rng = make_streams(self.episode_seed)
        sc = self.rng["scenario"]
        self.step_count = 0
        self.events, self._event_counter = [], 0
        self.robots = {}
        for rid in self.robot_ids:
            start = ROBOT_STARTS[rid]
            queue, t, pos = [], 0, start
            for k in range(self.cfg["num_packages_per_robot"]):
                p, d = int(sc.integers(3)), int(sc.integers(3))
                t += STATIC_DIST[PICKUPS[p]][pos] + STATIC_DIST[DELIVERIES[d]][PICKUPS[p]] + 2
                pos = DELIVERIES[d]
                queue.append(Package(f"{rid[-1]}-{k+1}", p, d,
                                     math.ceil(self.cfg["deadline_tightness"] * t) + BASE_DEADLINE_SLACK))
            self.robots[rid] = Robot(rid, start, float(BATTERY["capacity"]), queue)
        self.obstacles = []
        for name in list(PATROLS)[: self.cfg["moving_obstacles"]]:
            route = PATROLS[name]
            idx = int(sc.integers(len(route)))
            ob = Obstacle(name, route, idx, 1 if sc.random() < 0.5 else -1, route[idx])
            self.obstacles.append(ob)
        self._plan_obstacles()
        self.tick_events = [{"type": "episode_start", "message": f"Episode started ({self.difficulty}, seed {self.episode_seed})"}]
        return {rid: self.observe(rid) for rid in self.active_ids()}

    # ------------------------------------------------------------- helpers
    def active_ids(self):
        return [r for r in self.robot_ids if self.robots[r].status == "active"]

    def blocked_cells(self):
        return frozenset(e.cell for e in self.events if e.kind == "blockage")

    def charger_online(self, cell):
        return cell in CHARGERS and not any(e.kind == "charger_outage" and e.cell == cell for e in self.events)

    def target_cell(self, r):
        p = r.package
        if p is None:
            return None
        return DELIVERIES[p.delivery] if p.state == "carried" else PICKUPS[p.pickup]

    def valid_actions(self, rid):
        r = self.robots[rid]
        blocked = self.blocked_cells()
        mask = [False] * N_ACTIONS
        x, y = r.pos
        for a, (dx, dy) in MOVES.items():
            n = (x + dx, y + dy)
            mask[a] = n in FREE and n not in blocked
        mask[WAIT] = True
        mask[CHARGE] = self.charger_online(r.pos) and r.battery < BATTERY["capacity"]
        p = r.package
        mask[PICKUP] = p is not None and p.state == "waiting" and r.pos == PICKUPS[p.pickup] and not r.carrying
        mask[DELIVER] = r.carrying and r.pos == DELIVERIES[p.delivery]
        return mask

    # ------------------------------------------------------------- encoding
    def features(self, rid):
        r = self.robots[rid]
        p = r.package
        stage = 1 if r.carrying else 0
        tgt = self.target_cell(r)
        target_id = TARGET_ID[STATION_NAMES[tgt]] if tgt else TARGET_ID["NONE"]
        pct = 100 * r.battery / BATTERY["capacity"]
        bat = 0 if pct < 15 else 1 if pct < 35 else 2 if pct < 70 else 3
        if p is None:
            dl = 0
        else:
            rem = (STATIC_DIST[DELIVERIES[p.delivery]][r.pos] + 1) if stage else \
                  (STATIC_DIST[PICKUPS[p.pickup]][r.pos] + STATIC_DIST[DELIVERIES[p.delivery]][PICKUPS[p.pickup]] + 2)
            slack = (p.deadline - self.step_count) - rem
            dl = 0 if slack >= 10 else 1 if slack >= 0 else 2
        blocked = self.blocked_cells()
        hazards = {o.pos for o in self.obstacles} | {o.next for o in self.obstacles} | \
                  {o.pos for k, o in self.robots.items() if k != rid and o.status == "active"}
        nb = []
        x, y = r.pos
        for dx, dy in [(0, -1), (1, 0), (0, 1), (-1, 0)]:      # up, right, down, left
            c = (x + dx, y + dy)
            nb.append(1 if (c not in FREE or c in blocked) else 2 if c in hazards else 0)
        ch = 0 if r.pos not in CHARGERS else (1 if self.charger_online(r.pos) else 2)
        return [x, y, stage, target_id, bat, dl, *nb, ch]

    def observe(self, rid):
        sid = 0
        for v, radix in zip(self.features(rid), STATE_RADICES):
            sid = sid * radix + v
        return sid

    # ------------------------------------------------------------- shaping
    def potential(self, r):
        """Potential-based shaping (PROJECT_SPEC §6.3): Phi = -(moves still needed), routed through the
        nearest online charger when the battery cannot cover them. Used only for learning."""
        tgt = self.target_cell(r)
        if tgt is None or r.status != "active":
            return 0.0
        p = r.package
        rest = 0 if r.carrying else STATIC_DIST[DELIVERIES[p.delivery]][PICKUPS[p.pickup]]
        remaining = STATIC_DIST[tgt][r.pos] + rest
        need = (remaining + 2) * BATTERY["move_cost"]
        if r.battery >= need:
            return -float(remaining)
        online = [c for c in CHARGERS if self.charger_online(c)] or CHARGERS
        via = min(STATIC_DIST[c][r.pos] + STATIC_DIST[tgt][c] for c in online)
        return -float(via + rest + (need - r.battery) / BATTERY["charge_rate"] * 2)

    # ------------------------------------------------------------- obstacles / events
    def _plan_obstacles(self):
        dyn = self.rng["obstacles"]
        for o in self.obstacles:
            pause = dyn.random() < self.cfg["obstacle_pause_prob"]
            moves_now = (self.step_count % self.cfg["obstacle_move_period"]) == 0
            if pause or not moves_now:
                o.next = o.pos
                continue
            i = o.idx + o.direction
            if not 0 <= i < len(o.route):
                o.direction *= -1
                i = o.idx + o.direction
            o.next = o.route[i]
            o._next_idx = i

    def _advance_obstacles(self):
        old = {}
        for o in self.obstacles:
            old[o.id] = o.pos
            if o.next != o.pos:
                o.idx = o._next_idx
            o.pos = o.next
        return old

    def _events_tick(self):
        ev = self.rng["events"]
        spawn, kind_r, cell_i, ch_i, dur_r = ev.random(), ev.random(), int(ev.integers(len(BLOCKABLE))), int(ev.integers(2)), ev.random()
        s = self.step_count
        for e in [e for e in self.events if e.until <= s]:
            self.events.remove(e)
            self.tick_events.append({"type": "event_cleared", "message": f"{'Aisle' if e.kind == 'blockage' else 'Charger'} at {e.cell} back online"})
        if spawn < self.cfg["event_rate_per_step"] and len(self.events) < MAX_CONCURRENT_EVENTS:
            if kind_r < 0.7:
                cell = BLOCKABLE[cell_i]
                blocked = set(self.blocked_cells()) | {cell}
                if cell not in self.blocked_cells() and connected(blocked):
                    self._event_counter += 1
                    self.events.append(Event("blockage", cell, s + 8 + int(dur_r * 12), self._event_counter))
                    self.tick_events.append({"type": "aisle_blocked", "message": f"Aisle blocked at {cell}"})
            else:
                cell = CHARGERS[ch_i]
                online = [c for c in CHARGERS if self.charger_online(c)]
                if self.charger_online(cell) and len(online) > 1:
                    self._event_counter += 1
                    self.events.append(Event("charger_outage", cell, s + 15 + int(dur_r * 15), self._event_counter))
                    self.tick_events.append({"type": "charger_outage", "message": f"Charger {STATION_NAMES[cell]} offline"})

    # ------------------------------------------------------------- step
    def step(self, actions):
        active = self.active_ids()
        if set(actions) != set(active):
            raise ValueError(f"actions must cover exactly the active robots {active}")
        self.tick_events = []
        phi_before = {rid: self.potential(self.robots[rid]) for rid in active}
        parts = {rid: dict(delivery=0.0, pickup=0.0, collision=0.0, battery_depletion=0.0, deadline_violation=0.0,
                           step_penalty=REWARD["step_penalty"], invalid_action=0.0) for rid in active}

        # 2-3. validate and plan
        dest, valid = {}, {}
        for rid in active:
            r, a = self.robots[rid], int(actions[rid])
            ok = self.valid_actions(rid)[a]
            valid[rid] = ok
            r.last_action = ACTIONS[a]
            if not ok:
                parts[rid]["invalid_action"] = REWARD["invalid_action_penalty"]
                r.invalid_actions += 1
            if ok and a in MOVES:
                dx, dy = MOVES[a]
                dest[rid] = (r.pos[0] + dx, r.pos[1] + dy)
                r.heading = a
            else:
                dest[rid] = r.pos

        # 4. obstacles advance
        old_ob = self._advance_obstacles()

        # 5. collisions
        crashed = set()
        for rid in active:
            p, d = self.robots[rid].pos, dest[rid]
            for o in self.obstacles:
                if d == o.pos or (d == old_ob[o.id] and o.pos == p):
                    crashed.add(rid)
                    self.tick_events.append({"type": "collision", "message": f"{rid} hit forklift {o.id} at {d}"})
        if len(active) == 2:
            a1, a2 = active
            p1, p2 = self.robots[a1].pos, self.robots[a2].pos
            if dest[a1] == dest[a2]:
                for rid, p in ((a1, p1), (a2, p2)):
                    if dest[rid] != p:
                        crashed.add(rid)
            elif dest[a1] == p2 and dest[a2] == p1 and p1 != p2:
                crashed |= {a1, a2}
            for _ in range(2):   # following into a cell whose occupant's move was cancelled
                for x, y in ((a1, a2), (a2, a1)):
                    if dest[x] == self.robots[y].pos and dest[x] != self.robots[x].pos and \
                            (y in crashed or dest[y] == self.robots[y].pos):
                        crashed.add(x)
            if crashed & {a1, a2} and len(crashed & {a1, a2}) and a1 in crashed and a2 in crashed and dest[a1] in (p2, dest[a2]):
                self.tick_events.append({"type": "collision", "message": "Robots collided with each other"})

        # 6-8. commit, effects, battery
        for rid in active:
            r = self.robots[rid]
            a = ACTIONS.index(r.last_action)
            if rid in crashed:
                r.status, r.anim = "crashed", "crashed"
                r.collisions += 1
                parts[rid]["collision"] = REWARD["collision_penalty"]
                continue
            moved = dest[rid] != r.pos
            r.pos = dest[rid]
            r.anim = "moving" if moved else "waiting"
            p = r.package
            if valid[rid] and a == PICKUP:
                p.state = "carried"
                parts[rid]["pickup"] = REWARD["pickup_reward"]
                r.anim = "picking_up"
                self.tick_events.append({"type": "package_picked_up", "robot_id": rid,
                                         "message": f"{self._name(rid)} picked up package {p.id} at {STATION_NAMES[r.pos]}"})
            elif valid[rid] and a == DELIVER:
                p.state = "delivered"
                p.delivered_late = p.overdue
                parts[rid]["delivery"] = REWARD["delivery_reward"]
                r.deliveries += 1
                r.current += 1
                r.anim = "delivering"
                self.tick_events.append({"type": "package_delivered", "robot_id": rid,
                                         "message": f"{self._name(rid)} delivered package {p.id} successfully!"})
                if r.package is None:
                    r.status = "finished"
            if valid[rid] and a == CHARGE:
                r.battery = min(BATTERY["capacity"], r.battery + BATTERY["charge_rate"])
                r.anim = "charging"
            elif moved:
                r.battery -= BATTERY["move_cost"]
            else:
                r.battery -= BATTERY["idle_cost"]
            r.battery = max(0.0, r.battery)
            if r.battery <= BATTERY["warning_percent"] and not r.warned:
                r.warned = True
                self.tick_events.append({"type": "battery_warning", "robot_id": rid, "message": f"{self._name(rid)} battery low ({r.battery:.0f}%)"})
            if r.battery > BATTERY["warning_percent"]:
                r.warned = False

        # 9. step counter and deadlines
        self.step_count += 1
        for rid in active:
            r = self.robots[rid]
            if rid in crashed:
                continue
            for p in r.queue:
                if p.state != "delivered" and not p.overdue and self.step_count > p.deadline:
                    p.overdue = True
                    parts[rid]["deadline_violation"] += REWARD["deadline_violation_penalty"]
                    self.tick_events.append({"type": "deadline_missed", "robot_id": rid, "message": f"Package {p.id} is overdue"})

        # 10-11. events, next obstacle plan
        self._events_tick()
        self._plan_obstacles()

        # 12. outcomes
        outcome = {}
        for rid in active:
            r = self.robots[rid]
            if r.status == "crashed":
                outcome[rid] = "failure_collision"
            elif r.status == "finished":
                outcome[rid] = "success"
            elif r.battery <= 0 and not self.charger_online(r.pos):
                r.status, r.anim = "depleted", "depleted"
                parts[rid]["battery_depletion"] = REWARD["battery_depletion_penalty"]
                outcome[rid] = "failure_battery_depleted"
                self.tick_events.append({"type": "battery_depleted", "robot_id": rid, "message": f"{self._name(rid)} battery depleted"})
            elif self.step_count >= self.cfg["max_steps"]:
                r.status = "timeout"
                outcome[rid] = "failure_timeout"
            else:
                outcome[rid] = None

        # 13. rewards
        results = {}
        for rid in active:
            r = self.robots[rid]
            reward = sum(parts[rid].values())
            r.total_reward += reward
            terminated = outcome[rid] in ("success", "failure_collision", "failure_battery_depleted")
            truncated = outcome[rid] == "failure_timeout"
            g = REWARD["shaping_gamma"]
            shaping = ((0.0 if (terminated or truncated) else g * self.potential(r)) - phi_before[rid]) if self.shaping else 0.0
            results[rid] = dict(obs=self.observe(rid), reward=reward, terminated=terminated, truncated=truncated,
                                outcome=outcome[rid], shaping=shaping, breakdown=parts[rid])
        return results

    def done(self):
        return not self.active_ids()

    def _name(self, rid):
        return f"Robot 0{rid[-1]}"

    # ------------------------------------------------------------- snapshot for the UI
    def snapshot(self):
        blocked = self.blocked_cells()
        robots = []
        for rid in self.robot_ids:
            r = self.robots[rid]
            tgt = self.target_cell(r) if r.status == "active" else None
            path = bfs_path(r.pos, tgt, blocked) if tgt else []
            p = r.package
            robots.append({
                "id": rid, "x": r.pos[0], "y": r.pos[1], "heading": ACTIONS[r.heading], "status": r.status,
                "anim": r.anim, "battery": round(r.battery, 1), "battery_pct": round(100 * r.battery / BATTERY["capacity"]),
                "carrying": r.carrying, "last_action": r.last_action, "total_reward": round(r.total_reward, 2),
                "deliveries": r.deliveries, "target": {"name": STATION_NAMES[tgt], "x": tgt[0], "y": tgt[1]} if tgt else None,
                "task": None if p is None else ("Deliver package " if r.carrying else "Pick up package ") + p.id,
                "path": [list(c) for c in path],
            })
        packages = [{"id": p.id, "robot_id": rid, "pickup": f"P{p.pickup+1}", "delivery": f"D{p.delivery+1}",
                     "state": p.state, "deadline": p.deadline, "overdue": p.overdue}
                    for rid in self.robot_ids for p in self.robots[rid].queue]
        return {
            "step": self.step_count, "max_steps": self.cfg["max_steps"], "difficulty": self.difficulty, "seed": self.episode_seed,
            "robots": robots, "packages": packages,
            "obstacles": [{"id": o.id, "x": o.pos[0], "y": o.pos[1], "next_x": o.next[0], "next_y": o.next[1]} for o in self.obstacles],
            "blocked": [list(c) for c in sorted(blocked)],
            "chargers": [{"id": STATION_NAMES[c], "x": c[0], "y": c[1], "online": self.charger_online(c)} for c in CHARGERS],
            "team_reward": round(sum(self.robots[r].total_reward for r in self.robot_ids), 2),
        }
