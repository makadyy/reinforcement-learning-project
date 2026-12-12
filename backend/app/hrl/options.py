"""Option definitions (omnistock-options-v1), option route advisor and HRL state encoders.

An option o = (I_o, pi_o, beta_o):
  I_o    initiation set   -- ``initiation(env, rid)``; masks only clearly impossible options
  pi_o   internal policy  -- the *learned* worker Q-table of that option (policy.py)
  beta_o termination      -- ``termination_reason(env, rid, rt, ...)``

GO_TO_TASK_STATION  subgoal = current task station (pickup, or delivery when carrying).
                    I: robot has a package.  beta: valid PICKUP/DELIVER executed
                    (subgoal_reached) | env energy planner newly advises a charger
                    (energy_interrupt) | 8 ticks without subgoal progress (blocked)
                    | 60 ticks (timeout).
GO_CHARGE           subgoal = charger committed by the env energy planner, else its
                    charger navigation target, else the nearest usable charger.
                    I: battery < capacity and a charger is not permanently held.
                    beta: battery full or, standing on the subgoal, CHARGE no longer
                    valid after charging (charged) | CHARGE invalid on arrival
                    (not_needed) | 10 stalled ticks (blocked) | 80 ticks (timeout).
YIELD               subgoal = nearest cell off the teammate's intended route
                    (pull over), else nearest cell off a yielding forklift's patrol
                    (step aside), else hold the current cell.
                    I: active teammate within Manhattan 4, or robot stalled >= 2
                    ticks, or a forklift within Manhattan 2.
                    beta: aside cell reached (subgoal_reached) | 4 ticks (hold_complete).

The route advice given to a worker is computed toward the OPTION's subgoal with the
same cooperative time-aware planner as the flat se-2.1 RouteAdvisor
(``routing.time_aware_path`` with teammate reservations). It is an observation
feature only; the worker picks the action.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from app.environment import energy as energy_model
from app.environment.env import BATTERY, CHARGE, DELIVER, PICKUP, WAIT
from app.environment.layout import CHARGERS, DELIVERIES, MOVES, PICKUPS
from app.environment.routing import time_aware_path
from app.training.navigation_reference import ReferenceController

OPTIONS_VERSION = "omnistock-options-v1"
GO_TO_TASK_STATION, GO_CHARGE, YIELD = 0, 1, 2
OPTION_NAMES = ["GO_TO_TASK_STATION", "GO_CHARGE", "YIELD"]
N_OPTIONS = len(OPTION_NAMES)
MAX_DURATION = {GO_TO_TASK_STATION: 60, GO_CHARGE: 80, YIELD: 4}
BLOCKED_TICKS = {GO_TO_TASK_STATION: 8, GO_CHARGE: 10, YIELD: 10 ** 6}
YIELD_TEAMMATE_RADIUS = 4
YIELD_FORKLIFT_RADIUS = 2
YIELD_STALL_TRIGGER = 2

# Worker intrinsic reward (documented in options_definition()).
PROGRESS_SCALE = 1.0
COMPLETION_BONUS = {GO_TO_TASK_STATION: 10.0, GO_CHARGE: 5.0, YIELD: 2.0}
CHARGE_TICK_BONUS = 1.0
FAILED_TERMINATION_PENALTY = -5.0
COLLISION_PENALTY = -20.0
INVALID_PENALTY = -1.0
EXTRINSIC_SHARE = 0.2
ENERGY_COST = 0.05               # per battery unit consumed (move 2, idle 1)
SUCCESS_TERMINATIONS = {"subgoal_reached", "charged", "hold_complete"}
FAILED_TERMINATIONS = {"blocked", "timeout", "not_needed"}


def options_definition():
    """JSON-serialisable, versioned description written next to every checkpoint."""
    return {
        "options_version": OPTIONS_VERSION,
        "options": [
            {"id": GO_TO_TASK_STATION, "name": "GO_TO_TASK_STATION",
             "subgoal": "current task station (pickup, or delivery when carrying)",
             "initiation": "robot has a current package",
             "termination": ["subgoal_reached: valid PICKUP/DELIVER executed",
                             "energy_interrupt: env energy planner newly advises a charger",
                             f"blocked: {BLOCKED_TICKS[GO_TO_TASK_STATION]} ticks without improving the best subgoal distance",
                             f"timeout: {MAX_DURATION[GO_TO_TASK_STATION]} ticks"],
             "completion_bonus": COMPLETION_BONUS[GO_TO_TASK_STATION]},
            {"id": GO_CHARGE, "name": "GO_CHARGE",
             "subgoal": "env-committed charger, else env charger navigation target, else nearest usable charger",
             "initiation": "battery < capacity and a charger is not permanently held by a stopped robot",
             "termination": ["charged: battery full, or CHARGE invalid at subgoal after charging",
                             "not_needed: CHARGE invalid on arrival at an online subgoal charger",
                             f"blocked: {BLOCKED_TICKS[GO_CHARGE]} ticks without improving the best subgoal distance (waiting on the subgoal charger is not a stall)",
                             f"timeout: {MAX_DURATION[GO_CHARGE]} ticks"],
             "completion_bonus": COMPLETION_BONUS[GO_CHARGE], "charge_tick_bonus": CHARGE_TICK_BONUS},
            {"id": YIELD, "name": "YIELD",
             "subgoal": "cell off the teammate's intended route, else off a yielding forklift patrol, else hold",
             "initiation": (f"active teammate within Manhattan {YIELD_TEAMMATE_RADIUS}, or stalled >= "
                            f"{YIELD_STALL_TRIGGER} ticks, or forklift within Manhattan {YIELD_FORKLIFT_RADIUS}"),
             "termination": ["subgoal_reached: aside cell reached",
                             f"hold_complete: {MAX_DURATION[YIELD]} ticks"],
             "completion_bonus": COMPLETION_BONUS[YIELD]},
        ],
        "common_termination": "episode_end:<outcome> when the robot leaves the active set",
        "worker_reward": {
            "formula": ("r_w = PROGRESS_SCALE*(d_before - d_after) + [CHARGE_TICK_BONUS if valid CHARGE at subgoal] "
                        "+ [COMPLETION_BONUS[o] on success termination] + [FAILED_TERMINATION_PENALTY on "
                        "blocked/timeout/not_needed] + [COLLISION_PENALTY if crashed] + [INVALID_PENALTY if action "
                        "invalid] - ENERGY_COST * battery_consumed + EXTRINSIC_SHARE * r_env"),
            "d": "dynamic BFS distance to the option subgoal (blockages, stopped robots are walls), capped at 60",
            "PROGRESS_SCALE": PROGRESS_SCALE, "CHARGE_TICK_BONUS": CHARGE_TICK_BONUS,
            "FAILED_TERMINATION_PENALTY": FAILED_TERMINATION_PENALTY, "COLLISION_PENALTY": COLLISION_PENALTY,
            "INVALID_PENALTY": INVALID_PENALTY, "EXTRINSIC_SHARE": EXTRINSIC_SHARE,
            "ENERGY_COST": ENERGY_COST,
        },
        "max_duration": {OPTION_NAMES[k]: v for k, v in MAX_DURATION.items()},
    }


# --------------------------------------------------------------------------- encoders
MANAGER_ENCODER_VERSION = "hrl-mgr-v1"
MANAGER_FEATURE_ORDER = ["stage", "energy_margin", "charge_advised", "charger_state",
                         "teammate_near", "stagnation", "deadline_slack"]
MANAGER_RADICES = [2, 4, 2, 3, 3, 3, 3]
WORKER_ENCODER_VERSION = "hrl-wkr-v1"
WORKER_FEATURE_ORDER = ["advice", "advice_valid", "stage", "battery_bucket", "teammate_near",
                        "option_stall", "energy_margin", "at_subgoal"]
WORKER_RADICES = [8, 2, 2, 5, 3, 3, 3, 2]
MANAGER_STATE_SPACE = math.prod(MANAGER_RADICES)
WORKER_STATE_SPACE = math.prod(WORKER_RADICES)
ENCODER_ID = f"{MANAGER_ENCODER_VERSION}+{WORKER_ENCODER_VERSION}"


def mixed_radix(values, radices):
    sid = 0
    for v, r in zip(values, radices):
        v = int(v)
        if not 0 <= v < r:
            raise ValueError(f"feature {v} outside radix {r}")
        sid = sid * r + v
    return sid


def teammate_near(env, rid):
    robot = env.robots[rid]
    near = 2
    for oid, other in env.robots.items():
        if oid != rid and other.status == "active":
            d = abs(other.pos[0] - robot.pos[0]) + abs(other.pos[1] - robot.pos[1])
            near = 0 if d <= 1 else 1 if d <= 3 else 2
    return near


def energy_margin(env, robot):
    return robot.battery - env.required_energy(robot)


def charge_advised(env, robot):
    nav = env.navigation_target_cell(robot)
    return int(nav is not None and nav in CHARGERS and nav != env.target_cell(robot))


def manager_features(env, rid):
    robot = env.robots[rid]
    m = energy_margin(env, robot)
    margin = 0 if m < 0 else 1 if m < 5 else 2 if m < 20 else 3
    if robot.pos in CHARGERS and env.charger_online(robot.pos):
        charger_state = 0
    elif energy_model.usable_chargers(env, rid):
        charger_state = 1
    else:
        charger_state = 2
    stall = robot.no_progress_steps
    stagnation = 0 if stall < 3 else 1 if stall < 7 else 2
    slack = ReferenceController._deadline_slack(env, robot)
    slack_b = 0 if slack < 0 else 1 if slack < 15 else 2
    return [int(robot.carrying), margin, charge_advised(env, robot), charger_state,
            teammate_near(env, rid), stagnation, slack_b]


def manager_state(env, rid):
    return mixed_radix(manager_features(env, rid), MANAGER_RADICES)


def worker_features(env, rid, advice, mask, option_stall, subgoal):
    robot = env.robots[rid]
    m = energy_margin(env, robot)
    stall = 0 if option_stall < 3 else 1 if option_stall < 7 else 2
    return [int(advice), int(bool(mask[int(advice)])), int(robot.carrying),
            min(4, max(0, int(robot.battery // 20))), teammate_near(env, rid), stall,
            0 if m < 5 else 1 if m < 20 else 2, int(subgoal is not None and robot.pos == subgoal)]


def worker_state(env, rid, advice, mask, option_stall, subgoal):
    return mixed_radix(worker_features(env, rid, advice, mask, option_stall, subgoal), WORKER_RADICES)


# --------------------------------------------------------------------------- option logic
@dataclass
class OptionRuntime:
    option: int | None = None
    subgoal: tuple | None = None
    tau: int = 0                     # primitive steps executed in this option
    stall: int = 0                   # option-local ticks without subgoal progress
    start_state: int | None = None   # manager abstract state at initiation
    R: float = 0.0                   # sum_{k<tau} gamma^k r_{t+k}
    discount: float = 1.0            # gamma^tau
    start_charge_advised: int = 0
    charged_once: bool = False
    ended: bool = True
    hold: bool = False
    best_dist: int | None = None     # best subgoal distance reached in this option
    best_goal: tuple | None = None
    pre: dict = field(default_factory=dict)   # pre-step snapshot for the worker update


def initiation(env, rid):
    robot = env.robots[rid]
    go_task = robot.status == "active" and robot.package is not None
    go_charge = (robot.status == "active" and robot.battery + 1e-9 < float(BATTERY["capacity"])
                 and bool(energy_model._charger_options(env, robot)))
    near_teammate = any(oid != rid and o.status == "active"
                        and abs(o.pos[0] - robot.pos[0]) + abs(o.pos[1] - robot.pos[1]) <= YIELD_TEAMMATE_RADIUS
                        for oid, o in env.robots.items())
    near_fork = any(abs(o.pos[0] - robot.pos[0]) + abs(o.pos[1] - robot.pos[1]) <= YIELD_FORKLIFT_RADIUS
                    for o in env.obstacles)
    yld = robot.status == "active" and (near_teammate or near_fork
                                        or robot.no_progress_steps >= YIELD_STALL_TRIGGER)
    mask = [go_task, go_charge, yld]
    if not any(mask):
        mask[GO_TO_TASK_STATION] = True
    return mask


def charge_subgoal(env, rid, current=None):
    robot = env.robots[rid]
    options = energy_model._charger_options(env, robot)
    if not options:
        return None
    commit = env._charge_commit.get(rid)
    if commit in options:
        return commit
    nav = env.navigation_target_cell(robot)
    if nav in options and nav != env.target_cell(robot):
        return nav
    if current in options:
        return current               # sticky: no flip-flop between chargers
    usable = [c for c in options if env.charger_online(c)] or options
    return min(usable, key=lambda c: (energy_model.dyn_dist(env, rid, c, robot.pos), c))


def yield_subgoal(env, rid, advisor):
    for oid, other in env.robots.items():
        if oid != rid and other.status == "active":
            cell = advisor._pull_over_cell(env, rid, oid)
            if cell is not None:
                return cell, False
    cell = advisor._forklift_step_aside_cell(env, rid)
    if cell is not None:
        return cell, False
    return env.robots[rid].pos, True


def current_subgoal(env, rid, rt):
    if rt.option == GO_TO_TASK_STATION:
        return env.target_cell(env.robots[rid])
    if rt.option == GO_CHARGE:
        return charge_subgoal(env, rid, rt.subgoal)
    return rt.subgoal


def subgoal_distance(env, rid, goal):
    if goal is None:
        return 0
    return min(60, energy_model.dyn_dist(env, rid, goal, env.robots[rid].pos))


def service_action(env, rid, rt, mask):
    robot = env.robots[rid]
    if mask[CHARGE] and not any(mask[a] for a in range(8) if a != CHARGE):
        return CHARGE                # env forces charging here
    if rt.option == GO_TO_TASK_STATION:
        p = robot.package
        if p is not None and not robot.carrying and robot.pos == PICKUPS[p.pickup] and mask[PICKUP]:
            return PICKUP
        if robot.carrying and robot.pos == DELIVERIES[p.delivery] and mask[DELIVER]:
            return DELIVER
    elif rt.option == GO_CHARGE:
        if robot.pos == rt.subgoal and mask[CHARGE]:
            return CHARGE
    return None


def termination_reason(env, rid, rt, did_service, mask_after):
    """beta_o evaluated on the post-step state. ``did_service`` = valid PICKUP/DELIVER/CHARGE executed."""
    robot = env.robots[rid]
    o = rt.option
    if o == GO_TO_TASK_STATION:
        if did_service in (PICKUP, DELIVER):
            return "subgoal_reached"
        if not rt.start_charge_advised and charge_advised(env, robot):
            return "energy_interrupt"
    elif o == GO_CHARGE:
        if robot.battery + 1e-9 >= float(BATTERY["capacity"]):
            return "charged"
        if rt.subgoal is not None and robot.pos == rt.subgoal and env.charger_online(robot.pos) \
                and not mask_after[CHARGE]:
            return "charged" if rt.charged_once else "not_needed"
    elif o == YIELD:
        if not rt.hold and robot.pos == rt.subgoal:
            return "subgoal_reached"
        if rt.tau >= MAX_DURATION[YIELD]:
            return "hold_complete"
    if rt.stall >= BLOCKED_TICKS[o]:
        return "blocked"
    if rt.tau >= MAX_DURATION[o]:
        return "timeout"
    return None


# --------------------------------------------------------------------------- advisor
class OptionRouteAdvisor(ReferenceController):
    """Cooperative time-aware route advice toward each robot's OPTION subgoal.

    Mirrors ``ReferenceController.act_all`` (priority order, stable leader while
    interacting, teammate reservations) but plans toward the subgoal chosen by the
    manager instead of the env navigation target. Pull-over / forklift step-aside
    behaviour is *not* built in: it is the YIELD option, selected by the manager.
    """

    def __init__(self):
        super().__init__("time_aware")
        self._key = None
        self._advice = {}
        self._aged_step = None

    def reset(self):
        super().reset()
        self._key = None
        self._advice = {}
        self._aged_step = None

    def _age(self, env, active):
        if self._aged_step == (env.episode_seed, env.step_count):
            return
        self._aged_step = (env.episode_seed, env.step_count)
        for robot_id in active:
            robot = env.robots[robot_id]
            yielded = robot.yielded_moves > self.last_yielded_moves.get(robot_id, robot.yielded_moves)
            if self.last_position.get(robot_id) == robot.pos and (robot.last_action == "WAIT" or yielded):
                self.waiting_age[robot_id] += 1
            else:
                self.waiting_age[robot_id] = 0
            self.last_position[robot_id] = robot.pos
            self.last_yielded_moves[robot_id] = robot.yielded_moves

    def advise(self, env, goals, services):
        active = env.active_ids()
        key = (id(env), env.episode_seed, env.step_count, tuple(active),
               tuple(sorted(goals.items())), tuple(sorted(services.items())))
        if key == self._key:
            return self._advice
        self._age(env, active)
        order = sorted(active, key=lambda rid: self._priority(env, rid))
        if len(order) == 2:
            a, b = (env.robots[rid] for rid in order)
            close = abs(a.pos[0] - b.pos[0]) + abs(a.pos[1] - b.pos[1]) <= 3
            g = [goals.get(rid) for rid in order]
            if close or (g[0] is not None and g[0] == g[1]):
                leader = self.interaction_leader
                if leader not in order:
                    leader = min(order, key=lambda rid: (env.robots[rid].battery, rid))
                    self.interaction_leader = leader
                order = [leader] + [rid for rid in order if rid != leader]
            else:
                self.interaction_leader = None
        advice, reservations = {}, {}
        horizon = min(48, max(1, env.cfg["max_steps"] - env.step_count))
        for rid in order:
            robot = env.robots[rid]
            mask = env.valid_actions(rid)
            service = services.get(rid)
            goal = goals.get(rid)
            if service is not None:
                action, path = service, [robot.pos]
            elif goal is None or goal == robot.pos:
                action, path = WAIT, [robot.pos]
            else:
                path = time_aware_path(env, rid, goal, reservations=reservations, horizon=horizon)
                if len(path) < 2:
                    action = WAIT
                else:
                    delta = (path[1][0] - path[0][0], path[1][1] - path[0][1])
                    action = next((c for c, mv in MOVES.items() if mv == delta), WAIT)
            if not mask[action]:
                action = WAIT if mask[WAIT] else next(i for i, ok in enumerate(mask) if ok)
            advice[rid] = action
            cells = [robot.pos, *path[1:]]
            reservations = {t: cells[min(t, len(cells) - 1)] for t in range(horizon + 1)}
        self._key, self._advice = key, advice
        return advice
