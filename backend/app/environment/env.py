"""
OMNISTOCK WarehouseEnv: the single source of truth for transitions (ARCHITECTURE §4).

Implements the canonical 16x16 layout with 1..2 robots, 8 actions, moving forklifts on patrol
routes (planned one tick ahead), random aisle blockages / charger outages, battery, package
queues with deadlines, cooperative collision arbitration and the se-1.3 state encoder.
"""
import math
from dataclasses import dataclass, field
from collections import deque

import numpy as np

from .layout import (W, H, FREE, SHELVES, PICKUPS, DELIVERIES, CHARGERS, PATROLS, ROBOT_STARTS,
                     BLOCKABLE, MOVES, STATION_NAMES, TARGET_ID, STATIC_DIST, connected)
from .task_allocation import balance_package_queues
from . import energy as energy_model

ACTIONS = ["UP", "DOWN", "LEFT", "RIGHT", "WAIT", "CHARGE", "PICKUP", "DELIVER"]
N_ACTIONS = 8
WAIT, CHARGE, PICKUP, DELIVER = 4, 5, 6, 7

# se-1.3 makes the energy route and cooperative context observable.  The
# sparse Q tables only allocate encountered states; this theoretical product is
# a validity bound, not a dense allocation.
STATE_FEATURE_ORDER = [
    "x", "y", "task_stage", "task_target_id", "navigation_target_id",
    "battery_bucket", "deadline_bucket", "nbr_up", "nbr_right", "nbr_down",
    "nbr_left", "charger_state", "last_move", "stagnation_bucket",
    "teammate_sector", "teammate_stage", "teammate_battery_bucket", "teammate_status", "team_target_conflict",
]
STATE_RADICES = [16, 16, 3, 9, 9, 10, 3, 3, 3, 3, 3, 3, 5, 3, 10, 3, 10, 4, 2]
THEORETICAL_STATE_SPACE = math.prod(STATE_RADICES)
ENCODER_VERSION = "se-1.3"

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
              deadline_violation_penalty=-20.0, step_penalty=-0.1, invalid_action_penalty=-2.0,
              coordination_yield_penalty=-0.25, shaping_gamma=0.99)
BASE_DEADLINE_SLACK = 10
MAX_CONCURRENT_EVENTS = 2
STREAMS = ("scenario", "dynamics", "obstacles", "events", "exploration")


def encode_state(features):
    """Encode one valid se-1.3 feature tuple as a collision-free mixed-radix ID."""
    if len(features) != len(STATE_RADICES):
        raise ValueError(f"Expected {len(STATE_RADICES)} state features, got {len(features)}")
    sid = 0
    for value, radix in zip(features, STATE_RADICES):
        value = int(value)
        if not 0 <= value < radix:
            raise ValueError(f"State feature {value} is outside its radix [0,{radix})")
        sid = sid * radix + value
    return sid


def decode_state(state_id):
    """Decode a mixed-radix state ID into its ordered feature tuple."""
    if not isinstance(state_id, (int, np.integer)) or not 0 <= int(state_id) < THEORETICAL_STATE_SPACE:
        raise ValueError(f"State ID must be in [0,{THEORETICAL_STATE_SPACE})")
    value = int(state_id)
    decoded = [0] * len(STATE_RADICES)
    for index in range(len(STATE_RADICES) - 1, -1, -1):
        value, decoded[index] = divmod(value, STATE_RADICES[index])
    return tuple(decoded)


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
    yielded_moves: int = 0
    invalid_actions: int = 0
    energy_consumed: float = 0.0
    energy_charged: float = 0.0
    warned: bool = False
    failure_reason: str | None = None
    failure_step: int | None = None
    failure_position: tuple | None = None
    no_progress_steps: int = 0
    recent_positions: object = field(default_factory=lambda: deque(maxlen=8))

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
    cargo_state: str = "empty"  # visual only: empty | loading | loaded | unloading

    @property
    def cargo_pickup_idx(self):
        return max(1, len(self.route) // 4)

    @property
    def cargo_drop_idx(self):
        return min(len(self.route) - 2, (3 * len(self.route)) // 4)


@dataclass
class Event:
    kind: str           # blockage | charger_outage
    cell: tuple
    until: int
    id: int = 0


class WarehouseEnv:
    def __init__(self, num_robots=2, difficulty="easy", shaping=True, task_allocation="random"):
        assert num_robots in (1, 2)
        if task_allocation not in ("random", "cost_balanced"):
            raise ValueError("task_allocation must be 'random' or 'cost_balanced'")
        self.robot_ids = list(ROBOT_STARTS)[:num_robots]
        self.shaping = shaping
        self.difficulty = difficulty
        self.task_allocation = task_allocation
        self.cfg = dict(DIFFICULTY[difficulty])
        self.episode_seed = None
        self._required_energy_cache = {}
        self._distance_cache = {}
        self._charge_commit = {}
        self._dispatched = {}

    # ------------------------------------------------------------------ reset
    def reset(self, seed=None, difficulty=None):
        if difficulty:
            self.difficulty, self.cfg = difficulty, dict(DIFFICULTY[difficulty])
        self.episode_seed = int(np.random.SeedSequence().generate_state(1)[0] & 0x7FFFFFFF) if seed is None else int(seed)
        self.rng = make_streams(self.episode_seed)
        self._required_energy_cache.clear()
        self._distance_cache.clear()
        self._charge_commit = {}
        self._dispatched = {}
        sc = self.rng["scenario"]
        self.step_count = 0
        self.events, self._event_counter = [], 0
        self.tick_events = [{"type": "episode_start", "message": f"Episode started ({self.difficulty}, seed {self.episode_seed})"}]
        self.robots = {}
        for rid in self.robot_ids:
            start = ROBOT_STARTS[rid]
            queue, t, pos = [], 0, start
            for k in range(self.cfg["num_packages_per_robot"]):
                p, d = int(sc.integers(3)), int(sc.integers(3))
                # The first active package is allocated jointly below. Remaining
                # queue items keep deterministic random generation and are
                # deconflicted when they become active.
                t += STATIC_DIST[PICKUPS[p]][pos] + STATIC_DIST[DELIVERIES[d]][PICKUPS[p]] + 2
                pos = DELIVERIES[d]
                queue.append(Package(f"{rid[-1]}-{k+1}", p, d,
                                     math.ceil(self.cfg["deadline_tightness"] * t) + BASE_DEADLINE_SLACK))
            robot = Robot(rid, start, float(BATTERY["capacity"]), queue)
            robot.recent_positions.append(start)
            self.robots[rid] = robot
        self.allocation_summary = {}
        if self.task_allocation == "cost_balanced":
            self.allocation_summary = balance_package_queues(self.robots, self.cfg, BASE_DEADLINE_SLACK)
        self._ensure_active_targets_unique()
        self.obstacles = []
        for name in list(PATROLS)[: self.cfg["moving_obstacles"]]:
            route = PATROLS[name]
            idx = int(sc.integers(len(route)))
            ob = Obstacle(name, route, idx, 1 if sc.random() < 0.5 else -1, route[idx])
            self.obstacles.append(ob)
        self._plan_obstacles()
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

    def _remaining_task_moves(self, r):
        """Static-grid move estimate for the current package, including one safety margin."""
        target = self.target_cell(r)
        if target is None:
            return 0
        p = r.package
        moves = STATIC_DIST[target][r.pos]
        if not r.carrying:
            moves += STATIC_DIST[DELIVERIES[p.delivery]][PICKUPS[p.pickup]]
        return int(moves + 2)

    def required_energy(self, r):
        return energy_model.required_energy(self, r)

    def required_energy_legacy_v6(self, r):
        """Estimate next-station energy using a safe dynamic path and reserve.

        The route is recomputed from the current forklift plan and temporary
        aisle events. It budgets movement and forced waiting separately, then
        preserves enough energy for an operational charger after the station.
        A likely charger outage makes the plan reserve for the farther available
        charger. The result is cached only while all route-relevant state stays
        unchanged.
        """
        target = self.target_cell(r)
        if target is None:
            return 0.0
        online_chargers = [charger for charger in CHARGERS if self.charger_online(charger)]
        package = r.package
        signature = (
            r.id, r.pos, target, package.id if package else None, package.state if package else None,
            self.step_count, tuple(sorted(self.blocked_cells())),
            tuple((event.kind, event.cell, event.until) for event in self.events),
            tuple((obstacle.id, obstacle.pos, obstacle.next, obstacle.idx, obstacle.direction)
                  for obstacle in self.obstacles),
            tuple((charger, self.charger_online(charger)) for charger in CHARGERS),
            tuple((other_id, other.pos, other.status) for other_id, other in self.robots.items()
                  if other_id != r.id),
        )
        cached = self._required_energy_cache.get(signature)
        if cached is not None:
            return cached

        from .routing import time_aware_path
        horizon = min(12, max(1, self.cfg["max_steps"] - self.step_count))
        path = time_aware_path(self, r.id, target, horizon=horizon, check_mask=False)
        if path:
            route_moves = sum(first != second for first, second in zip(path, path[1:]))
            route_waits = sum(first == second for first, second in zip(path, path[1:]))
            remaining = int(STATIC_DIST[target].get(path[-1], 0))
            route_moves += remaining
            expected_future_wait = remaining * (
                float(self.cfg["event_rate_per_step"]) * 0.20
                + len(self.obstacles) * float(self.cfg["obstacle_pause_prob"]) * 0.04
            )
            route_waits += expected_future_wait
        else:
            route_moves = int(STATIC_DIST[target].get(r.pos, 10**6))
            route_waits = 0

        charger_distances = sorted(int(STATIC_DIST[charger][target]) for charger in online_chargers)
        post_target_charger_moves = charger_distances[0] if charger_distances else 0
        route_horizon = route_moves + route_waits + post_target_charger_moves
        outage_reserve = 0.0
        if len(charger_distances) > 1:
            outage_per_step = float(self.cfg["event_rate_per_step"]) * 0.30
            outage_probability = 1.0 - (1.0 - outage_per_step) ** route_horizon
            outage_reserve = min(
                8.0,
                outage_probability * (charger_distances[-1] - charger_distances[0])
                * BATTERY["move_cost"] * 0.5,
            )

        service_energy = BATTERY["idle_cost"]
        reserve = 14.0
        required = (route_moves * BATTERY["move_cost"] + route_waits * BATTERY["idle_cost"]
                    + post_target_charger_moves * BATTERY["move_cost"] + service_energy
                    + reserve + outage_reserve)
        value = float(required)
        self._required_energy_cache[signature] = value
        return value

    def navigation_target_cell(self, r):
        return energy_model.navigation_target(self, r)

    def navigation_target_cell_legacy_v6(self, r):
        """Return the actual navigation objective: task station or a reachable charger."""
        task_target = self.target_cell(r)
        if task_target is None or r.status != "active":
            return None
        threshold = min(float(BATTERY["capacity"]), self.required_energy(r))
        at_online_charger = r.pos in CHARGERS and self.charger_online(r.pos)
        if at_online_charger:
            # Leave once the battery is full (even when a complete task requires
            # multiple charging legs) or the remaining task fits with reserve.
            if r.battery + 1e-9 >= threshold:
                return task_target
            return r.pos
        required = min(float(BATTERY["capacity"]), self.required_energy(r))
        # A short hysteresis band prevents a robot that has just left a charger
        # from bouncing back because the dynamic route estimate changed by one
        # or two energy units on the next tick.
        if r.battery + 2 * BATTERY["move_cost"] + 1e-9 >= required:
            return task_target
        online = [c for c in CHARGERS if self.charger_online(c)]
        if not online:
            return task_target
        teammate_positions = {other.pos for other_id, other in self.robots.items()
                              if other_id != r.id and other.status == "active"}
        return min(online, key=lambda c: (
            STATIC_DIST[c].get(r.pos, 10**6)
            + 0.65 * STATIC_DIST[task_target].get(c, 10**6)
            + (20 if c in teammate_positions else 0),
            STATION_NAMES[c],
        ))

    def should_charge_here(self, r):
        return energy_model.should_charge_here(self, r)

    def should_charge_here_legacy_v6(self, r):
        return (r.pos in CHARGERS and self.charger_online(r.pos)
                and r.battery + 1e-9 < min(float(BATTERY["capacity"]), self.required_energy(r)))

    def _ensure_active_targets_unique(self):
        """Reserve distinct active pickup/delivery targets for the two robots.

        If a robot's next queued package conflicts with its teammate's current
        target, reassign only the active station index and extend the deadline
        conservatively. Package ownership and delivery state are never shared.
        """
        active = [self.robots[rid] for rid in self.robot_ids if self.robots[rid].status == "active"]
        self._avoid_stations_held_by_inactive_robots(active)
        if len(active) < 2:
            return
        for index, robot in enumerate(active):
            package = robot.package
            if package is None:
                continue
            for teammate in active[:index]:
                other_package = teammate.package
                if other_package is None:
                    continue
                if robot.carrying != teammate.carrying:
                    continue
                field_name = "delivery" if robot.carrying else "pickup"
                own_value = getattr(package, field_name)
                other_value = getattr(other_package, field_name)
                if own_value != other_value:
                    continue
                alternatives = [v for v in range(3) if v != other_value]
                if alternatives:
                    # Choose the alternative minimizing travel from this robot.
                    if field_name == "pickup":
                        chosen = min(alternatives, key=lambda v: STATIC_DIST[PICKUPS[v]][robot.pos])
                        package.pickup = chosen
                    else:
                        chosen = min(alternatives, key=lambda v: STATIC_DIST[DELIVERIES[v]][robot.pos])
                        package.delivery = chosen
                    required_moves = self._remaining_task_moves(robot)
                    safe_deadline = self.step_count + math.ceil(self.cfg["deadline_tightness"] * required_moves) + BASE_DEADLINE_SLACK
                    package.deadline = max(package.deadline, safe_deadline)
                    self.tick_events.append({
                        "type": "task_reassigned", "robot_id": robot.id,
                        "message": f"{robot.id} task target reassigned to avoid conflict with {teammate.id}",
                    })

    def _avoid_stations_held_by_inactive_robots(self, active):
        """Reassign a station that a finished/crashed/depleted robot occupies forever.

        Inactive robots stay physically present. A robot that finished on D2
        would otherwise make every later D2 delivery impossible for its
        teammate (guaranteed timeout). Only the active station index changes;
        the layout, package count and ownership are unchanged.
        """
        dead = {r.pos for r in self.robots.values() if r.status != "active"}
        if not dead:
            return
        for robot in active:
            package = robot.package
            if package is None:
                continue
            stations, field_name = (DELIVERIES, "delivery") if robot.carrying else (PICKUPS, "pickup")
            current = getattr(package, field_name)
            if stations[current] not in dead:
                continue
            options = [i for i in range(3) if stations[i] not in dead]
            if not options:
                continue
            chosen = min(options, key=lambda i: STATIC_DIST[stations[i]][robot.pos])
            setattr(package, field_name, chosen)
            required_moves = self._remaining_task_moves(robot)
            package.deadline = max(package.deadline, self.step_count + math.ceil(
                self.cfg["deadline_tightness"] * required_moves) + BASE_DEADLINE_SLACK)
            self.tick_events.append({"type": "task_reassigned", "robot_id": robot.id,
                                     "message": f"{robot.id} station reassigned: target held by a stopped robot"})

    def valid_actions(self, rid):
        r = self.robots[rid]
        blocked = self.blocked_cells()
        mask = [False] * N_ACTIONS
        x, y = r.pos
        # Every robot occupies a real cell, including an active teammate. A
        # policy must not be offered a move directly into that occupied cell;
        # same-tick following is intentionally serialized by one safe wait tick.
        occupied_positions = {other.pos for other_id, other in self.robots.items()
                              if other_id != rid}
        robot_positions = {other.pos for other in self.robots.values()}
        # Match _advance_obstacles: a forklift whose next cell is occupied by
        # either an active or inactive robot yields and remains at its current
        # cell. Masks must reason about that resolved position, not its raw plan.
        predicted_forklift_positions = {
            o.pos if o.next is None or o.next in robot_positions else o.next
            for o in self.obstacles
        }
        forklift_next = predicted_forklift_positions
        forklift_swaps = {
            (o.pos, o.pos if o.next is None or o.next in robot_positions else o.next)
            for o in self.obstacles
        }
        for a, (dx, dy) in MOVES.items():
            n = (x + dx, y + dy)
            # Do not let an agent plan a move into an occupied teammate cell.
            # This prevents swaps/head-on deadlocks at the policy-mask boundary.
            edge_swap = any(n == old and r.pos == nxt for old, nxt in forklift_swaps)
            mask[a] = (n in FREE and n not in blocked and n not in occupied_positions
                       and n not in forklift_next and not edge_swap)
        mask[WAIT] = True
        mask[CHARGE] = (self.charger_online(r.pos)
                        and (self.should_charge_here(r)
                             or r.battery + 1e-9 < min(float(BATTERY["capacity"]), self.required_energy(r))))
        p = r.package
        mask[PICKUP] = (p is not None and p.state == "waiting" and r.pos == PICKUPS[p.pickup]
                        and not r.carrying)
        mask[DELIVER] = r.carrying and r.pos == DELIVERIES[p.delivery]

        # Charging is a constrained service operation: while a robot is on its
        # assigned online charger and still below the safe energy threshold, it
        # cannot leave into the same low-battery oscillation that blocked Robot 2.
        if self.should_charge_here(r):
            return [False, False, False, False, False, True, False, False]
        task_target = self.target_cell(r)
        nav_target = self.navigation_target_cell(r)
        if (task_target is not None and nav_target is not None and nav_target != task_target
                and r.pos not in CHARGERS):
            # Energy feasibility is a safety constraint, not a preference for a
            # tabular policy to rediscover. When a charger is the active
            # navigation target, only permit moves that shorten the static route.
            # Dynamic distance: temporary blockages and stationary inactive
            # robots are walls, so a dead robot in a 1-wide aisle cannot trap
            # the teammate behind a static-distance-only mask.
            dmap = energy_model.distance_map(self, nav_target, energy_model.route_blocked(self, rid))
            distance = dmap.get(r.pos, 10**6)
            # Feasibility invariant instead of strict monotone progress: any
            # safe move is allowed while the charger stays reachable on the
            # remaining battery. Strict progress forced robots head-on into a
            # 1-wide forklift aisle (x=9 / M3) and froze them there until
            # depletion (seed 930006 / hard), because a forklift yields forever
            # to a robot standing in its next cell.
            for action, (dx, dy) in MOVES.items():
                next_cell = (x + dx, y + dy)
                after = dmap.get(next_cell, 10**6)
                if after < distance:
                    continue
                feasible = after * BATTERY["move_cost"] <= r.battery - BATTERY["move_cost"] - 2
                mask[action] = mask[action] and feasible
        return mask

    @staticmethod
    def _teammate_sector(pos, teammate_pos):
        if teammate_pos is None:
            return 0
        dx = int(np.sign(teammate_pos[0] - pos[0]))
        dy = int(np.sign(teammate_pos[1] - pos[1]))
        sectors = {
            (0, 0): 1, (0, -1): 2, (1, -1): 3, (1, 0): 4,
            (1, 1): 5, (0, 1): 6, (-1, 1): 7, (-1, 0): 8, (-1, -1): 9,
        }
        return sectors[(dx, dy)]

    def features(self, rid):
        r = self.robots[rid]
        p = r.package
        stage = 2 if p is None else (1 if r.carrying else 0)
        task_tgt = self.target_cell(r)
        nav_tgt = self.navigation_target_cell(r)
        task_id = TARGET_ID[STATION_NAMES[task_tgt]] if task_tgt else TARGET_ID["NONE"]
        nav_id = TARGET_ID[STATION_NAMES[nav_tgt]] if nav_tgt else TARGET_ID["NONE"]
        pct = 100 * r.battery / BATTERY["capacity"]
        bat = min(9, max(0, int(pct // 10)))
        if p is None:
            dl = 0
        else:
            rem = (STATIC_DIST[DELIVERIES[p.delivery]][r.pos] + 1) if r.carrying else \
                  (STATIC_DIST[PICKUPS[p.pickup]][r.pos] + STATIC_DIST[DELIVERIES[p.delivery]][PICKUPS[p.pickup]] + 2)
            slack = (p.deadline - self.step_count) - rem
            dl = 0 if slack >= 10 else 1 if slack >= 0 else 2
        blocked = self.blocked_cells()
        hazards = {o.pos for o in self.obstacles} | {o.next for o in self.obstacles} | \
                  {o.pos for k, o in self.robots.items() if k != rid}
        nb = []
        x, y = r.pos
        for dx, dy in [(0, -1), (1, 0), (0, 1), (-1, 0)]:
            c = (x + dx, y + dy)
            nb.append(1 if (c not in FREE or c in blocked) else 2 if c in hazards else 0)
        ch = 0 if r.pos not in CHARGERS else (1 if self.charger_online(r.pos) else 2)
        last_move = {"UP": 0, "DOWN": 1, "LEFT": 2, "RIGHT": 3}.get(r.last_action, 4)
        stagnation = 0 if r.no_progress_steps < 3 else 1 if r.no_progress_steps < 7 else 2
        teammate = next((other for other_id, other in self.robots.items() if other_id != rid), None)
        if teammate is None:
            teammate_sector, teammate_stage, teammate_battery, teammate_status, conflict = 0, 2, 0, 3, 0
        else:
            teammate_sector = self._teammate_sector(r.pos, teammate.pos)
            teammate_stage = 2 if teammate.package is None else (1 if teammate.carrying else 0)
            teammate_battery = min(9, max(0, int((100 * teammate.battery / BATTERY["capacity"]) // 10)))
            teammate_status = {"active": 0, "finished": 1, "crashed": 2, "depleted": 2, "timeout": 2}.get(teammate.status, 3)
            teammate_nav = self.navigation_target_cell(teammate)
            conflict = int(nav_tgt is not None and teammate_nav == nav_tgt)
        return [x, y, stage, task_id, nav_id, bat, dl, *nb, ch, last_move,
                stagnation, teammate_sector, teammate_stage, teammate_battery, teammate_status, conflict]

    def observe(self, rid):
        return encode_state(self.features(rid))

    # ------------------------------------------------------------- shaping
    def potential(self, r):
        """Potential-based shaping (PROJECT_SPEC §6.3): Phi = -(moves still needed), routed through the
        nearest online charger when the battery cannot cover them. Used only for learning."""
        task_target = self.target_cell(r)
        if task_target is None or r.status != "active":
            return 0.0
        nav_target = self.navigation_target_cell(r)
        p = r.package
        d = lambda goal, cell: min(energy_model.dyn_dist(self, r.id, goal, cell), 60)
        rest = 0 if r.carrying else d(DELIVERIES[p.delivery], PICKUPS[p.pickup])
        if nav_target != task_target:
            # Reward progress toward a charger while the battery cannot safely
            # complete the current task; include the remaining post-charge route.
            return -float(d(nav_target, r.pos) + rest + d(task_target, nav_target))
        return -float(d(task_target, r.pos) + rest)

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
        """Advance backend forklifts and update a cosmetic carton load cycle.

        Cargo state is deliberately presentation-only: it is not part of the RL observation,
        does not change obstacle movement, collisions, rewards, packages, or checkpoint schema.
        Each forklift loads on the forward leg and unloads farther along the same patrol.
        """
        old = {}
        occupied_robots = {robot.pos for robot in self.robots.values()}
        for o in self.obstacles:
            old[o.id] = o.pos
            # Forklifts yield for one tick when their planned destination is
            # occupied by any robot. This closes the stationary-robot vertex
            # collision that an action mask alone cannot prevent.
            if o.next in occupied_robots:
                o.next = o.pos
            elif o.next != o.pos:
                o.idx = o._next_idx
            o.pos = o.next

            # Complete the one-tick visual lift/lower transition before detecting a new dock.
            if o.cargo_state == "loading":
                o.cargo_state = "loaded"
            elif o.cargo_state == "unloading":
                o.cargo_state = "empty"

            # The forward leg represents a forklift collecting a loose carton and carrying it
            # to a hand-off point. The reverse leg returns empty. This has no RL task semantics.
            if o.direction > 0 and o.idx == o.cargo_pickup_idx and o.cargo_state == "empty":
                o.cargo_state = "loading"
            elif o.direction > 0 and o.idx == o.cargo_drop_idx and o.cargo_state == "loaded":
                o.cargo_state = "unloading"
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
                occupied = {r.pos for r in self.robots.values()} | {o.pos for o in self.obstacles}
                blocked_now = self.blocked_cells()
                blocked = set(blocked_now) | {cell}
                if cell not in blocked_now and cell not in occupied and connected(blocked):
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
                           loop_penalty=0.0, coordination_yield=0.0,
                           step_penalty=REWARD["step_penalty"], invalid_action=0.0) for rid in active}
        collision_reasons = {}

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
                    collision_reasons[rid] = f"collision_with_forklift:{o.id}"
                    self.tick_events.append({"type": "collision", "robot_id": rid, "message": f"{rid} hit forklift {o.id} at {d}"})
        yielded = set()
        if len(active) == 2:
            a1, a2 = active
            p1, p2 = self.robots[a1].pos, self.robots[a2].pos

            # Head-on swaps are cancelled as a coordinated yield, not terminal
            # crashes. The agents must choose a safe alternative route next tick.
            if dest[a1] == p2 and dest[a2] == p1 and p1 != p2:
                dest[a1], dest[a2] = p1, p2
                yielded.update((a1, a2))
                for rid in (a1, a2):
                    self.tick_events.append({"type": "robot_yield", "robot_id": rid,
                                             "message": f"{rid} yielded to avoid a head-on robot conflict"})

            # Two robots may request the same unoccupied cell. Keep the move
            # with greater immediate route progress; ties alternate by tick so
            # robot_1 is not permanently privileged. The other robot waits.
            if dest[a1] == dest[a2] and dest[a1] not in (p1, p2):
                contenders = [rid for rid in (a1, a2) if rid not in crashed]
                if len(contenders) == 2:
                    def priority(rid):
                        robot = self.robots[rid]
                        nav = self.navigation_target_cell(robot)
                        remaining = STATIC_DIST[nav].get(dest[rid], 10**6) if nav is not None else 10**6
                        tie = (self.step_count + (0 if rid == a1 else 1)) % 2
                        return (remaining, -robot.battery, tie)
                    winner = min(contenders, key=priority)
                    loser = a2 if winner == a1 else a1
                    dest[loser] = self.robots[loser].pos
                    yielded.add(loser)
                    self.tick_events.append({"type": "robot_yield", "robot_id": loser,
                                             "message": f"{loser} yielded the shared destination cell to {winner}"})
                elif len(contenders) == 1:
                    loser = contenders[0]
                    other = a2 if loser == a1 else a1
                    if other in crashed:
                        # Do not let a robot enter the stationary cell of a
                        # teammate that already collided with a forklift.
                        dest[loser] = self.robots[loser].pos
                        yielded.add(loser)
                        self.tick_events.append({"type": "robot_yield", "robot_id": loser,
                                                 "message": f"{loser} yielded beside a stopped teammate"})

            # Following into a cell whose occupant stayed put (or crashed) is
            # blocked safely. It is not a collision because no contact occurs.
            for _ in range(2):
                for x, y in ((a1, a2), (a2, a1)):
                    if dest[x] == self.robots[y].pos and dest[x] != self.robots[x].pos and \
                            (y in crashed or dest[y] == self.robots[y].pos):
                        dest[x] = self.robots[x].pos
                        yielded.add(x)
                        self.tick_events.append({"type": "robot_yield", "robot_id": x,
                                                 "message": f"{x} waited because {y} did not clear the aisle"})

        # A robot that already finished/crashed/depleted remains physically present.
        # Active robots may not move into its occupied cell.
        active_set = set(active)
        for rid in active:
            for other_id in self.robot_ids:
                if other_id in active_set:
                    continue
                occupied = self.robots[other_id].pos
                if dest[rid] == occupied and dest[rid] != self.robots[rid].pos:
                    crashed.add(rid)
                    collision_reasons[rid] = f"occupied_by_inactive_robot:{other_id}"
                    self.tick_events.append({"type": "collision", "robot_id": rid, "message": f"{rid} attempted to enter occupied cell of inactive {other_id}"})

        # 6-8. commit, effects, battery
        for rid in active:
            r = self.robots[rid]
            a = ACTIONS.index(r.last_action)
            if rid in crashed:
                r.status, r.anim = "crashed", "crashed"
                r.collisions += 1
                r.failure_reason = collision_reasons.get(rid, "collision")
                r.failure_step = self.step_count + 1
                r.failure_position = tuple(r.pos)
                parts[rid]["collision"] = REWARD["collision_penalty"]
                continue
            old_pos = r.pos
            old_nav = self.navigation_target_cell(r)
            moved = dest[rid] != r.pos
            if rid in yielded:
                r.yielded_moves += 1
                parts[rid]["coordination_yield"] = REWARD["coordination_yield_penalty"]
            if moved and dest[rid] in r.recent_positions and dest[rid] != old_pos:
                parts[rid]["loop_penalty"] = -0.75
            r.pos = dest[rid]
            if moved:
                r.recent_positions.append(r.pos)
                old_distance = STATIC_DIST[old_nav][old_pos] if old_nav is not None else 0
                new_distance = STATIC_DIST[old_nav][r.pos] if old_nav is not None else 0
                r.no_progress_steps = 0 if new_distance < old_distance else r.no_progress_steps + 1
            elif a == CHARGE or a in (PICKUP, DELIVER):
                r.no_progress_steps = 0
            else:
                r.no_progress_steps += 1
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
                charged = min(BATTERY["charge_rate"], BATTERY["capacity"] - r.battery)
                r.battery += charged
                r.energy_charged += charged
                r.anim = "charging"
            elif moved:
                consumed = min(r.battery, BATTERY["move_cost"])
                r.battery -= BATTERY["move_cost"]
                r.energy_consumed += consumed
            else:
                consumed = min(r.battery, BATTERY["idle_cost"])
                r.battery -= BATTERY["idle_cost"]
                r.energy_consumed += consumed
            r.battery = max(0.0, r.battery)
            if r.battery <= BATTERY["warning_percent"] and not r.warned:
                r.warned = True
                self.tick_events.append({"type": "battery_warning", "robot_id": rid, "message": f"{self._name(rid)} battery low ({r.battery:.0f}%)"})
            if r.battery > BATTERY["warning_percent"]:
                r.warned = False

        # When a robot advances to its next package, reserve a distinct active
        # station so the teammate cannot chase the same pickup/delivery target.
        self._ensure_active_targets_unique()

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
                r.failure_reason = "battery_depleted_away_from_online_charger"
                r.failure_step = self.step_count
                r.failure_position = tuple(r.pos)
                parts[rid]["battery_depletion"] = REWARD["battery_depletion_penalty"]
                outcome[rid] = "failure_battery_depleted"
                self.tick_events.append({"type": "battery_depleted", "robot_id": rid, "message": f"{self._name(rid)} battery depleted"})
            elif self.step_count >= self.cfg["max_steps"]:
                r.status = "timeout"
                r.failure_reason = "episode_step_limit_reached"
                r.failure_step = self.step_count
                r.failure_position = tuple(r.pos)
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
            p = r.package
            robots.append({
                "id": rid, "x": r.pos[0], "y": r.pos[1], "heading": ACTIONS[r.heading], "status": r.status,
                "anim": r.anim, "battery": round(r.battery, 1), "battery_pct": round(100 * r.battery / BATTERY["capacity"]),
                "carrying": r.carrying, "last_action": r.last_action, "total_reward": round(r.total_reward, 2),
                "deliveries": r.deliveries, "target": {"name": STATION_NAMES[tgt], "x": tgt[0], "y": tgt[1]} if tgt else None,
                "navigation_target": (lambda n: {"name": STATION_NAMES[n], "x": n[0], "y": n[1]} if n else None)(self.navigation_target_cell(r)),
                "failure_reason": r.failure_reason, "failure_step": r.failure_step,
                "failure_position": list(r.failure_position) if r.failure_position else None,
                "no_progress_steps": r.no_progress_steps,
                "task": None if p is None else ("Deliver package " if r.carrying else "Pick up package ") + p.id,
            })
        packages = [{"id": p.id, "robot_id": rid, "pickup": f"P{p.pickup+1}", "delivery": f"D{p.delivery+1}",
                     "state": p.state, "deadline": p.deadline, "overdue": p.overdue}
                    for rid in self.robot_ids for p in self.robots[rid].queue]
        return {
            "step": self.step_count, "max_steps": self.cfg["max_steps"], "difficulty": self.difficulty, "seed": self.episode_seed,
            "robots": robots, "packages": packages,
            "obstacles": [{"id": o.id, "x": o.pos[0], "y": o.pos[1], "next_x": o.next[0], "next_y": o.next[1],
                           "cargo_state": o.cargo_state} for o in self.obstacles],
            "blocked": [list(c) for c in sorted(blocked)],
            "chargers": [{"id": STATION_NAMES[c], "x": c[0], "y": c[1], "online": self.charger_online(c)} for c in CHARGERS],
            "team_reward": round(sum(self.robots[r].total_reward for r in self.robot_ids), 2),
        }
