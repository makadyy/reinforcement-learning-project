"""Energy-aware navigation reasoning for WarehouseEnv (behaviour only, no geometry).

This module replaces the previous static-distance / per-tick charger choice with:

* dynamic distance maps that treat temporary aisle blockages *and* stationary
  inactive robots (finished / crashed / depleted) as walls, so a robot never plans
  a charger or task route through a cell it can never enter;
* a sticky charger commitment: once a robot decides it must recharge it keeps the
  same charger until it has charged, unless that charger goes offline or becomes
  physically unusable.  The old rule re-ranked chargers every tick and added a
  teammate penalty, which made robots oscillate between C1 and C2 until depletion
  (reproduced: seed 930011 / easy, see docs/engineering/OMNISTOCK_INITIAL_DIAGNOSIS.md);
* a feasibility estimate based on the dynamic route: next station + the nearest
  usable charger after it + one service tick + a reserve sized for forklift waits;
* full recharge once a robot commits to a charger, which removes repeated
  short charge/task shuttles.

The layout, battery constants, charge rate and consumption rules are imported,
never modified.
"""
from __future__ import annotations

from collections import deque

from .layout import CHARGERS, FREE, MOVES

UNREACHABLE = 10 ** 6


def inactive_robot_cells(env, robot_id=None):
    """Cells permanently occupied by robots that will never move again."""
    return frozenset(r.pos for rid, r in env.robots.items()
                     if rid != robot_id and r.status != "active")


def frozen_forklift_cells(env):
    """Forklifts that yield forever to a stopped robot never move again."""
    dead = inactive_robot_cells(env)
    return frozenset(o.pos for o in env.obstacles if o.next in dead)


def route_blocked(env, robot_id=None):
    return (frozenset(env.blocked_cells()) | inactive_robot_cells(env, robot_id)
            | frozen_forklift_cells(env))


def distance_map(env, goal, blocked):
    """BFS distance-to-goal over FREE cells, excluding ``blocked``.

    The goal itself is always included so that stations can be reached even when
    the caller lists them among blocked cells.  Results are cached per episode.
    """
    cache = env._distance_cache
    key = (goal, blocked)
    found = cache.get(key)
    if found is not None:
        return found
    dist = {goal: 0}
    queue = deque([goal])
    while queue:
        cell = queue.popleft()
        x, y = cell
        for dx, dy in MOVES.values():
            nxt = (x + dx, y + dy)
            if nxt in FREE and nxt not in blocked and nxt not in dist:
                dist[nxt] = dist[cell] + 1
                queue.append(nxt)
    if len(cache) > 4096:
        cache.clear()
    cache[key] = dist
    return dist


def dyn_dist(env, robot_id, goal, cell):
    if goal is None:
        return UNREACHABLE
    return distance_map(env, goal, route_blocked(env, robot_id)).get(cell, UNREACHABLE)


def usable_chargers(env, robot_id):
    """Online chargers that are not permanently occupied by an inactive robot."""
    dead = inactive_robot_cells(env, robot_id)
    return [c for c in CHARGERS if env.charger_online(c) and c not in dead]


def wait_reserve(env, moves):
    """Idle-energy reserve for expected forklift / congestion waits on ``moves``."""
    cfg = env.cfg
    per_move = (cfg["moving_obstacles"] * (1.0 - cfg["obstacle_pause_prob"]) * 0.06
                + cfg["event_rate_per_step"] * 1.5 + 0.04)
    return moves * per_move


def required_energy(env, robot):
    """Energy needed to reach the next station and then a usable charger safely."""
    target = env.target_cell(robot)
    if target is None:
        return 0.0
    from .env import BATTERY
    rid = robot.id
    to_target = dyn_dist(env, rid, target, robot.pos)
    chargers = usable_chargers(env, rid)
    after = min((dyn_dist(env, rid, c, target) for c in chargers), default=0)
    if to_target >= UNREACHABLE:
        to_target = 40
    if after >= UNREACHABLE:
        after = 30
    moves = to_target + after
    reserve = 14.0 + wait_reserve(env, moves)
    # Possible queue behind a teammate occupying the charger.
    if sum(1 for r in env.robots.values() if r.status == "active") > 1:
        reserve += 6.0
    # If only one charger is usable now, the other may return; if one charger may
    # fail while we travel, keep a margin toward the farther one (capped).
    if len(chargers) == 2:
        far = max(dyn_dist(env, rid, c, target) for c in chargers)
        outage_p = min(1.0, env.cfg["event_rate_per_step"] * 0.3 * moves)
        reserve += min(10.0, outage_p * (far - after) * BATTERY["move_cost"])
    return float(moves * BATTERY["move_cost"] + BATTERY["idle_cost"] + reserve)


def full_package_energy(env, robot):
    """Energy to finish the whole current package and still reach a charger."""
    p = robot.package
    if p is None:
        return 0.0
    from .env import BATTERY
    from .layout import PICKUPS, DELIVERIES
    rid = robot.id
    pickup, delivery = PICKUPS[p.pickup], DELIVERIES[p.delivery]
    if robot.carrying:
        moves = dyn_dist(env, rid, delivery, robot.pos)
    else:
        moves = dyn_dist(env, rid, pickup, robot.pos) + dyn_dist(env, rid, delivery, pickup)
    chargers = usable_chargers(env, rid)
    moves += min((dyn_dist(env, rid, c, delivery) for c in chargers), default=0)
    moves = min(moves, 200)
    return float(moves * BATTERY["move_cost"] + 2 * BATTERY["idle_cost"] + 12.0 + wait_reserve(env, moves))


def charge_target_level(env, robot):
    """Charge until full, unless a low-battery teammate is queued for this charger.

    Charger contention was a reproduced depletion cause: the second robot waited
    beside an occupied charger while the first charged to 100%. When a teammate
    is committed to the same charger with a low battery, leave as soon as the
    next leg is safely covered (plus a margin), so the teammate can charge.
    """
    from .env import BATTERY
    full = float(BATTERY["capacity"])
    for other_id, other in env.robots.items():
        if other_id == robot.id or other.status != "active":
            continue
        if env._charge_commit.get(other_id) == robot.pos and other.battery < 40:
            target = min(full, required_energy(env, robot) + 10.0)
            if other.battery < 25:
                # The waiting teammate cannot reach another charger: leave with
                # a working charge; the dispatch rule covers the long leg and an
                # emergency diversion later if needed.
                target = min(target, 60.0)
            return target
    return full


def outage_remaining(env, charger):
    """Ticks until an offline charger returns (0 when online)."""
    ends = [e.until for e in env.events if e.kind == "charger_outage" and e.cell == charger]
    return max(0, max(ends) - env.step_count) if ends else 0


def _charger_options(env, robot):
    """Chargers not permanently held by a stopped robot, online or temporarily offline."""
    dead = inactive_robot_cells(env, robot.id)
    return [c for c in CHARGERS if c not in dead]


def _choose_charger(env, robot, task_target):
    """Pick the charger with the best energy margin, then the shortest detour.

    A temporarily offline charger is a valid choice when waiting next to it for
    the announced outage costs less energy than driving to the other charger.
    """
    options = _charger_options(env, robot)
    if not options:
        return None
    rid = robot.id
    teammate_commit = {c for other, c in env._charge_commit.items() if other != rid}
    teammate_on = {r.pos for k, r in env.robots.items() if k != rid and r.status == "active"}

    def cost(c):
        reach = dyn_dist(env, rid, c, robot.pos)
        onward = dyn_dist(env, rid, task_target, c) if task_target else 0
        wait = outage_remaining(env, c)
        queue = 6 if (c in teammate_commit or c in teammate_on) else 0
        margin = robot.battery - 2 * reach - wait - queue
        feasible = margin >= 10 + 0.3 * reach  # robust: forklift waits on the way
        return (0 if feasible else 1, reach + wait + 0.65 * onward + queue if feasible else -margin, c)

    return min(options, key=cost)


def _much_better_charger(env, robot, commit, task_target):
    """Switch a sticky commitment only for a clearly closer charger (no flip-flop)."""
    current = dyn_dist(env, robot.id, commit, robot.pos)
    best = _choose_charger(env, robot, task_target)
    if best is None or best == commit or not env.charger_online(best):
        return False
    reach = dyn_dist(env, robot.id, best, robot.pos)
    if reach + 4 <= 0.6 * current and 2 * reach <= robot.battery:
        env._charge_commit[robot.id] = best
        return True
    return False


def navigation_target(env, robot):
    """Task station, or the committed charger when the next leg is infeasible."""
    task_target = env.target_cell(robot)
    if task_target is None or robot.status != "active":
        return None
    rid = robot.id
    commit = env._charge_commit.get(rid)
    if commit is not None:
        if commit not in _charger_options(env, robot):
            commit = None  # a stopped robot now holds this charger for good
            env._charge_commit.pop(rid, None)
        elif not env.charger_online(commit):
            # Re-evaluate on an outage: drive to the other charger only if that
            # beats waiting for this one to come back.
            # Decide once per outage (no per-tick flip-flop, reproduced on seed
            # 940008 / hard): keep waiting for this charger while its announced
            # outage fits in the battery; otherwise switch if the other works.
            reach = dyn_dist(env, rid, commit, robot.pos)
            wait_margin = robot.battery - 2 * reach - outage_remaining(env, commit)
            if wait_margin >= 4:
                return commit
            better = _choose_charger(env, robot, task_target)
            if better is not None and better != commit and env.charger_online(better):
                other_reach = dyn_dist(env, rid, better, robot.pos)
                if robot.battery - 2 * other_reach > wait_margin:
                    env._charge_commit[rid] = better
                    return better
            return commit
        elif robot.pos != commit and _much_better_charger(env, robot, commit, task_target):
            commit = env._charge_commit[rid]
            return commit
        elif robot.pos == commit and robot.battery + 1e-9 >= charge_target_level(env, robot):
            env._charge_commit.pop(rid, None)  # charged: release the commitment
            env._dispatched[rid] = (task_target, robot.battery - required_energy(env, robot))
            return task_target
        else:
            return commit
    from .env import BATTERY
    if robot.battery + 1e-9 >= float(BATTERY["capacity"]) and env._dispatched.get(rid, (None,))[0] != task_target:
        # Full robot: always depart. Remember the energy margin at dispatch so a
        # leg longer than one charge does not bounce straight back to a charger.
        env._dispatched[rid] = (task_target, robot.battery - required_energy(env, robot))
    dispatched = env._dispatched.get(rid)
    if dispatched is not None and dispatched[0] != task_target:
        env._dispatched.pop(rid, None)
        dispatched = None
    margin = robot.battery - required_energy(env, robot)
    if dispatched is not None:
        # Continue while the margin has not degraded by more than six units
        # since dispatch (waits/detours) and a charger stays comfortably reachable.
        nearest = min((dyn_dist(env, rid, c, robot.pos) for c in usable_chargers(env, rid)),
                      default=0)
        if margin >= min(0.0, dispatched[1]) - 6 and robot.battery + 1e-9 >= 2 * nearest + 12:
            return task_target
        env._dispatched.pop(rid, None)
    elif margin >= 0:
        return task_target
    # Already standing on a usable charger: charge here.
    if robot.pos in usable_chargers(env, rid):
        env._charge_commit[rid] = robot.pos
        return robot.pos
    chosen = _choose_charger(env, robot, task_target)
    if chosen is None:
        return task_target
    env._charge_commit[rid] = chosen
    return chosen


def should_charge_here(env, robot):
    """Charge exactly when the energy plan says this charger is the current goal."""
    if not (robot.pos in CHARGERS and env.charger_online(robot.pos)):
        return False
    from .env import BATTERY
    return (navigation_target(env, robot) == robot.pos
            and robot.battery + 1e-9 < float(BATTERY["capacity"]))
