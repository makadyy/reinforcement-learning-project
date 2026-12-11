"""Reference navigation policies used for environment and energy diagnostics.

These policies are deliberately separate from the learned RL agents. The
``time_aware`` policy plans against moving forklifts, temporary blockages, team
reservations, and the environment's current charge target; it is never loaded as
an RL checkpoint.
"""
from __future__ import annotations

from collections import Counter

from app.environment.env import ACTIONS, BATTERY, CHARGE, DELIVER, PICKUP, WAIT
from app.environment.layout import CHARGERS, DELIVERIES, MOVES, PICKUPS, STATIC_DIST, STATION_NAMES
from app.environment.routing import time_aware_path


class ReferenceController:
    def __init__(self, mode: str = "time_aware"):
        if mode not in {"static", "time_aware"}:
            raise ValueError("mode must be 'static' or 'time_aware'")
        self.mode = mode
        self.waiting_age = Counter()
        self.last_position = {}
        self.last_yielded_moves = {}
        self.deadlock_ticks = Counter()
        self.interaction_leader = None

    def reset(self):
        self.interaction_leader = None
        self.waiting_age.clear()
        self.last_position.clear()
        self.last_yielded_moves.clear()
        self.deadlock_ticks.clear()

    @staticmethod
    def _service_action(env, robot_id):
        robot = env.robots[robot_id]
        if env.should_charge_here(robot):
            return CHARGE
        package = robot.package
        if package is None:
            return None
        if not robot.carrying and robot.pos == PICKUPS[package.pickup]:
            return PICKUP
        if robot.carrying and robot.pos == DELIVERIES[package.delivery]:
            return DELIVER
        return None

    @staticmethod
    def _deadline_slack(env, robot):
        package = robot.package
        if package is None:
            return 10**6
        target = env.target_cell(robot)
        remaining = STATIC_DIST[target].get(robot.pos, 10**6)
        if not robot.carrying:
            remaining += STATIC_DIST[DELIVERIES[package.delivery]][PICKUPS[package.pickup]] + 2
        return int(package.deadline - env.step_count - remaining)

    def _priority(self, env, robot_id):
        robot = env.robots[robot_id]
        service = self._service_action(env, robot_id) is not None
        target = env.navigation_target_cell(robot)
        if target is None:
            energy_margin = 10**6
        else:
            energy_margin = robot.battery - env.required_energy(robot)
        slack = self._deadline_slack(env, robot)
        # Services, low-battery recovery, tight deadlines and longer waits are
        # resolved first. A rotating final key prevents fixed robot-ID bias.
        return (0 if service else 1, slack, energy_margin,
                -self.waiting_age[robot_id], (env.step_count + int(robot_id[-1])) % 2)

    @staticmethod
    def _static_action(env, robot_id, goal):
        robot = env.robots[robot_id]
        mask = env.valid_actions(robot_id)
        if goal is None or robot.pos == goal:
            return WAIT
        distance = STATIC_DIST[goal].get(robot.pos, 10**6)
        candidates = []
        for action, (dx, dy) in MOVES.items():
            cell = (robot.pos[0] + dx, robot.pos[1] + dy)
            if mask[action] and STATIC_DIST[goal].get(cell, 10**6) < distance:
                candidates.append((STATIC_DIST[goal][cell], action))
        return min(candidates)[1] if candidates else WAIT

    @staticmethod
    def intended_route(env, robot_id, limit=14):
        """Greedy descent of the dynamic distance map (teammate ignored)."""
        from app.environment.energy import distance_map, route_blocked
        robot = env.robots[robot_id]
        goal = env.navigation_target_cell(robot)
        if goal is None:
            return [robot.pos]
        dmap = distance_map(env, goal, route_blocked(env, robot_id))
        route, cell = [robot.pos], robot.pos
        for _ in range(limit):
            if cell == goal or cell not in dmap:
                break
            nxt = min(((cell[0] + dx, cell[1] + dy) for dx, dy in MOVES.values()),
                      key=lambda c: (dmap.get(c, 10**6), c))
            if dmap.get(nxt, 10**6) >= dmap[cell]:
                break
            route.append(nxt)
            cell = nxt
        return route

    def _pull_over_cell(self, env, robot_id, leader_id):
        """Nearest free cell off the leader's intended route, or None if not in the way."""
        from collections import deque
        from app.environment.energy import route_blocked
        from app.environment.layout import FREE
        if leader_id == robot_id or env.robots[leader_id].status != "active":
            return None
        route = self.intended_route(env, leader_id)
        robot = env.robots[robot_id]
        if robot.pos not in route[1:]:
            return None
        avoid = set(route) | {env.robots[leader_id].pos}
        blocked = route_blocked(env, robot_id) | {o.pos for o in env.obstacles}
        seen, queue = {robot.pos}, deque([(robot.pos, 0)])
        while queue:
            cell, depth = queue.popleft()
            if cell not in avoid:
                return cell
            if depth > 12:
                continue
            for dx, dy in MOVES.values():
                nxt = (cell[0] + dx, cell[1] + dy)
                if nxt in FREE and nxt not in blocked and nxt not in seen \
                        and nxt != env.robots[leader_id].pos:
                    seen.add(nxt)
                    queue.append((nxt, depth + 1))
        return None

    @staticmethod
    def _forklift_step_aside_cell(env, robot_id):
        """Nearest cell off the patrol of a forklift that is yielding to this robot."""
        from collections import deque
        from app.environment.energy import route_blocked
        from app.environment.layout import FREE
        robot = env.robots[robot_id]
        x, y = robot.pos
        standoff = [o for o in env.obstacles
                    if (o.next == robot.pos or (o.next == o.pos and robot.pos in o.route))
                    and abs(o.pos[0] - x) + abs(o.pos[1] - y) == 1]
        if not standoff:
            return None
        patrol = set().union(*(set(o.route) for o in standoff))
        occupied = {o.pos for o in env.obstacles} | {
            r.pos for k, r in env.robots.items() if k != robot_id}
        blocked = route_blocked(env, robot_id) | occupied
        seen, queue = {robot.pos}, deque([(robot.pos, 0)])
        while queue:
            cell, depth = queue.popleft()
            if cell not in patrol:
                return cell
            if depth > 10:
                continue
            for dx, dy in MOVES.values():
                nxt = (cell[0] + dx, cell[1] + dy)
                if nxt in FREE and nxt not in blocked and nxt not in seen:
                    seen.add(nxt)
                    queue.append((nxt, depth + 1))
        return None

    def act_all(self, env):
        active = env.active_ids()
        for robot_id in active:
            robot = env.robots[robot_id]
            position = robot.pos
            yielded = robot.yielded_moves > self.last_yielded_moves.get(robot_id, robot.yielded_moves)
            if self.last_position.get(robot_id) == position and (robot.last_action == "WAIT" or yielded):
                self.waiting_age[robot_id] += 1
                if self.waiting_age[robot_id] >= 8:
                    self.deadlock_ticks[robot_id] += 1
            else:
                self.waiting_age[robot_id] = 0
            self.last_position[robot_id] = position
            self.last_yielded_moves[robot_id] = robot.yielded_moves

        order = sorted(active, key=lambda rid: self._priority(env, rid))
        if len(order) == 2:
            a, b = (env.robots[rid] for rid in order)
            close = abs(a.pos[0] - b.pos[0]) + abs(a.pos[1] - b.pos[1]) <= 3
            goals = [env.navigation_target_cell(env.robots[rid]) for rid in order]
            if close or (goals[0] is not None and goals[0] == goals[1]):
                # Interacting robots (close together, or chasing one charger):
                # the rotating/slack key made them back off alternately forever
                # (livelocks, seeds 940009 / hard and 950032 / easy in row y=0).
                # Keep one stable leader -- the lower battery -- while they interact.
                leader = self.interaction_leader
                if leader not in order:
                    leader = min(order, key=lambda rid: (env.robots[rid].battery, rid))
                    self.interaction_leader = leader
                order = [leader] + [rid for rid in order if rid != leader]
            else:
                self.interaction_leader = None
        actions = {}
        reservations = {}
        horizon = min(48, max(1, env.cfg["max_steps"] - env.step_count))
        for robot_id in order:
            service = self._service_action(env, robot_id)
            if service is not None:
                action = service
                path = [env.robots[robot_id].pos]
            else:
                robot = env.robots[robot_id]
                goal = env.navigation_target_cell(robot)
                if self.mode == "static":
                    action = self._static_action(env, robot_id, goal)
                    path = [robot.pos]
                    if action < 4:
                        dx, dy = MOVES[action]
                        path.append((robot.pos[0] + dx, robot.pos[1] + dy))
                else:
                    path = time_aware_path(env, robot_id, goal, reservations=reservations,
                                           horizon=horizon) if goal is not None else [robot.pos]
                    if (reservations and goal is not None
                            and (len(path) < 2 or path[1] == path[0])):
                        # Pull over: a lower-priority robot that cannot advance and
                        # stands on the higher-priority robot's intended route must
                        # clear the corridor instead of waiting (head-on deadlock in
                        # 1-wide aisles, e.g. seed 930008 / medium, row y=0).
                        pull_over = self._pull_over_cell(env, robot_id, order[0])
                        if pull_over is not None:
                            path = time_aware_path(env, robot_id, pull_over,
                                                   reservations=reservations, horizon=horizon)
                    if goal is not None and (len(path) < 2 or path[1] == path[0]):
                        # Forklift standoff: a forklift whose next patrol cell is
                        # this robot's cell yields forever, and the robot cannot
                        # pass through it. Step off that patrol line.
                        aside = self._forklift_step_aside_cell(env, robot_id)
                        if aside is not None:
                            path = time_aware_path(env, robot_id, aside,
                                                   reservations=reservations, horizon=horizon)
                    if len(path) < 2:
                        action = WAIT
                    else:
                        delta = (path[1][0] - path[0][0], path[1][1] - path[0][1])
                        action = next((candidate for candidate, move in MOVES.items()
                                       if move == delta), WAIT)

                # Keep movement safe if a concurrent policy or a changing
                # environment state makes the planned first action invalid.
                mask = env.valid_actions(robot_id)
                if action < 4 and not mask[action]:
                    action = WAIT

            actions[robot_id] = action
            if self.mode == "time_aware":
                cells = [env.robots[robot_id].pos, *path[1:]]
                reservations = {
                    tick: cells[min(tick, len(cells) - 1)]
                    for tick in range(horizon + 1)
                }

        return actions


def energy_route_analysis(env):
    """Capture per-robot task, charger, deadline, and dynamic-route estimates."""
    analysis = {}
    for robot_id, robot in env.robots.items():
        position = robot.pos
        cumulative_route_steps = 0
        queue_move_energy = 0.0
        task_rows = []
        expected_wait_steps = 0.0
        dynamic_detour_moves = 0
        current_dynamic_waits = 0
        for index, package in enumerate(robot.queue):
            pickup = PICKUPS[package.pickup]
            delivery = DELIVERIES[package.delivery]
            pickup_moves = int(STATIC_DIST[pickup][position])
            delivery_moves = int(STATIC_DIST[delivery][pickup])
            chargers_after_pickup = sorted(int(STATIC_DIST[charger][pickup])
                                           for charger in CHARGERS if env.charger_online(charger))
            chargers_after_delivery = sorted(int(STATIC_DIST[charger][delivery])
                                             for charger in CHARGERS if env.charger_online(charger))
            nearest_after_pickup = chargers_after_pickup[0] if chargers_after_pickup else None
            nearest_after_delivery = chargers_after_delivery[0] if chargers_after_delivery else None
            safe_energy_to_pickup = ((pickup_moves + nearest_after_pickup) * BATTERY["move_cost"]
                                     + BATTERY["idle_cost"] + 14.0) if nearest_after_pickup is not None else None
            safe_energy_to_delivery = ((delivery_moves + nearest_after_delivery) * BATTERY["move_cost"]
                                       + BATTERY["idle_cost"] + 14.0) if nearest_after_delivery is not None else None
            direct_moves = pickup_moves + delivery_moves + 2
            queue_move_energy += (pickup_moves + delivery_moves) * BATTERY["move_cost"] + 2 * BATTERY["idle_cost"]
            if index == 0:
                route = time_aware_path(env, robot_id, pickup, horizon=12, check_mask=False)
                dynamic_moves = sum(first != second for first, second in zip(route, route[1:]))
                dynamic_waits = sum(first == second for first, second in zip(route, route[1:]))
                if route and route[-1] != pickup:
                    dynamic_moves += int(STATIC_DIST[pickup].get(route[-1], pickup_moves))
                dynamic_detour_moves = max(0, dynamic_moves - pickup_moves)
                current_dynamic_waits = dynamic_waits
                expected_wait_steps = dynamic_waits + max(0, dynamic_moves - pickup_moves) * (
                    len(env.obstacles) * float(env.cfg["obstacle_pause_prob"]) * 0.04
                    + float(env.cfg["event_rate_per_step"]) * 0.20
                )
            exposure_steps = pickup_moves + delivery_moves + direct_moves
            outage_probability = 1.0 - (1.0 - float(env.cfg["event_rate_per_step"]) * 0.30) ** exposure_steps
            cumulative_route_steps += direct_moves
            deadline_slack = int(package.deadline - env.step_count - cumulative_route_steps)
            task_rows.append({
                "package_id": package.id,
                "pickup_id": f"P{package.pickup + 1}",
                "delivery_id": f"D{package.delivery + 1}",
                "start_or_previous_delivery": list(position),
                "pickup_coordinate": list(pickup),
                "delivery_coordinate": list(delivery),
                "start_to_pickup_moves": pickup_moves,
                "start_to_pickup_energy": pickup_moves * BATTERY["move_cost"],
                "pickup_to_delivery_moves": delivery_moves,
                "pickup_to_delivery_energy": delivery_moves * BATTERY["move_cost"],
                "nearest_charger_after_pickup": {
                    "id": STATION_NAMES[next((c for c in CHARGERS
                                               if nearest_after_pickup is not None
                                               and STATIC_DIST[c][pickup] == nearest_after_pickup), None)]
                    if nearest_after_pickup is not None else None,
                    "moves": nearest_after_pickup,
                },
                "nearest_charger_after_delivery": {
                    "id": STATION_NAMES[next((c for c in CHARGERS
                                               if nearest_after_delivery is not None
                                               and STATIC_DIST[c][delivery] == nearest_after_delivery), None)]
                    if nearest_after_delivery is not None else None,
                    "moves": nearest_after_delivery,
                },
                "safe_energy_to_pickup_and_reach_charger": safe_energy_to_pickup,
                "safe_energy_to_delivery_and_reach_charger": safe_energy_to_delivery,
                "remaining_direct_route_energy": (pickup_moves + delivery_moves) * BATTERY["move_cost"]
                                                  + 2 * BATTERY["idle_cost"],
                "deadline_slack_after_static_route": deadline_slack,
                "charger_outage_probability_estimate": outage_probability,
            })
            position = delivery

        analysis[robot_id] = {
            "initial_battery": robot.battery,
            "battery_capacity": BATTERY["capacity"],
            "safe_energy_reserve": 14.0,
            "idle_energy_per_step": BATTERY["idle_cost"],
            "move_energy_per_step": BATTERY["move_cost"],
            "charge_rate_per_step": BATTERY["charge_rate"],
            "remaining_queue_direct_energy": queue_move_energy,
            "current_task_time_aware_extra_moves": dynamic_detour_moves,
            "current_task_predicted_wait_steps": current_dynamic_waits,
            "expected_wait_steps_in_current_leg": expected_wait_steps,
            "expected_wait_energy_in_current_leg": expected_wait_steps * BATTERY["idle_cost"],
            "expected_dynamic_detour_energy_in_current_leg": dynamic_detour_moves * BATTERY["move_cost"],
            "allocation_profile": getattr(env, "allocation_summary", {}).get(robot_id),
            "tasks": task_rows,
        }
    return analysis


def run_reference_episode(env, controller: ReferenceController, seed: int, difficulty: str):
    controller.reset()
    env.reset(seed=seed, difficulty=difficulty)
    energy_analysis = energy_route_analysis(env)
    action_counts = {rid: Counter() for rid in env.robot_ids}
    collision_counts = {rid: Counter() for rid in env.robot_ids}
    charger_visits = {rid: [] for rid in env.robot_ids}
    charger_outage_exposures = {rid: 0 for rid in env.robot_ids}
    outage_event_count = 0
    previous_nav = {rid: env.navigation_target_cell(env.robots[rid]) for rid in env.robot_ids}
    last_charger = {rid: None for rid in env.robot_ids}
    overdue_packages = {rid: 0 for rid in env.robot_ids}
    while not env.done():
        actions = controller.act_all(env)
        for robot_id, action in actions.items():
            action_counts[robot_id][ACTIONS[action]] += 1
        result = env.step(actions)
        new_outages = [event for event in env.tick_events if event.get("type") == "charger_outage"]
        outage_event_count += len(new_outages)
        outage_cells = {event.cell for event in env.events if event.kind == "charger_outage"}
        for robot_id, row in result.items():
            robot = env.robots[robot_id]
            if any(previous_nav.get(robot_id) == cell or robot.pos == cell for cell in outage_cells):
                charger_outage_exposures[robot_id] += 1
            current_charger = robot.pos if robot.pos in CHARGERS else None
            if current_charger is not None and current_charger != last_charger[robot_id]:
                charger_visits[robot_id].append(STATION_NAMES[current_charger])
            last_charger[robot_id] = current_charger
            previous_nav[robot_id] = env.navigation_target_cell(robot) if robot.status == "active" else None
            for event in env.tick_events:
                if event.get("type") == "collision" and event.get("robot_id") == robot_id:
                    collision_counts[robot_id]["collision"] += 1
                elif event.get("type") == "deadline_missed" and event.get("robot_id") == robot_id:
                    overdue_packages[robot_id] += 1

    outcomes = {}
    robot_success = {}
    robot_metrics = {}
    for robot_id, robot in env.robots.items():
        outcomes[robot_id] = "success" if robot.status == "finished" else (robot.failure_reason or robot.status)
        robot_success[robot_id] = robot.status == "finished"
        robot_metrics[robot_id] = {
            "success": robot_success[robot_id],
            "outcome": outcomes[robot_id],
            "deliveries": robot.deliveries,
            "collisions": robot.collisions,
            "collision_events": int(collision_counts[robot_id]["collision"]),
            "battery_end": round(robot.battery, 3),
            "energy_consumed": round(robot.energy_consumed, 3),
            "energy_charged": round(robot.energy_charged, 3),
            "charging_actions": action_counts[robot_id]["CHARGE"],
            "charger_visits": len(charger_visits[robot_id]),
            "charger_visit_locations": list(charger_visits[robot_id]),
            "charger_outage_exposures": charger_outage_exposures[robot_id],
            "charger_outage_events_in_episode": outage_event_count,
            "waiting_actions": action_counts[robot_id]["WAIT"],
            "yielded_moves": robot.yielded_moves,
            "invalid_actions": robot.invalid_actions,
            "deadline_violations": overdue_packages[robot_id],
            "final_no_progress_steps": robot.no_progress_steps,
            "deadlock_ticks": controller.deadlock_ticks[robot_id],
            "failure_step": robot.failure_step,
            "failure_position": list(robot.failure_position) if robot.failure_position else None,
        }

    return {
        "seed": int(seed),
        "difficulty": difficulty,
        "success": bool(robot_success) and all(robot_success.values()),
        "robot_success_by_id": robot_success,
        "outcomes": outcomes,
        "deliveries": sum(robot.deliveries for robot in env.robots.values()),
        "steps": env.step_count,
        "robot_metrics": robot_metrics,
        "allocated_workload": getattr(env, "allocation_summary", None),
        "initial_energy_route_analysis": energy_analysis,
        "charger_outage_events": outage_event_count,
    }
