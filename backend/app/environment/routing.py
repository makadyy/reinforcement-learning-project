"""Bounded time-aware routing helpers for the 16x16 OMNISTOCK environment."""
from __future__ import annotations

import heapq
import itertools
from collections import defaultdict

from .layout import FREE, MOVES, STATIC_DIST


def _advance_index(route, index, direction):
    next_index = index + direction
    if not 0 <= next_index < len(route):
        direction *= -1
        next_index = index + direction
    return next_index, direction


def forklift_forecast(env, horizon: int):
    """Return likely forklift cells and swaps for each future transition.

    Transition one uses each forklift's already sampled ``next`` cell, resolved
    with the same occupied-robot yielding rule as the environment. Later
    transitions propagate pause/move probabilities over patrol index and
    direction. Cells and edge transitions with probability at least 0.30 are
    treated as blocked over a 12-tick prediction window. Replanning every tick
    avoids pretending that uncertain long-range pause samples are known.
    """
    occupied = {robot.pos for robot in env.robots.values()}
    positions = {0: set()}
    swaps = {0: set()}
    if horizon <= 0:
        return positions, swaps

    states_by_obstacle = []
    for obstacle in env.obstacles:
        old = obstacle.pos
        planned = old if obstacle.next is None or obstacle.next in occupied else obstacle.next
        planned_index = getattr(obstacle, "_next_idx", obstacle.idx) if planned != old else obstacle.idx
        positions.setdefault(1, set()).add(planned)
        swaps.setdefault(1, set()).add((old, planned))
        states_by_obstacle.append((obstacle, {(planned_index, obstacle.direction): 1.0}, planned))

    for time in range(2, horizon + 1):
        positions[time] = set()
        swaps[time] = set()
        moves_now = ((env.step_count + time - 1) % env.cfg["obstacle_move_period"]) == 0
        updated_states = []
        for obstacle, distribution, _previous_cells in states_by_obstacle:
            route = obstacle.route
            pause_prob = float(env.cfg["obstacle_pause_prob"])
            next_distribution = defaultdict(float)
            edge_probability = defaultdict(float)
            for (index, direction), probability in distribution.items():
                old_cell = route[index]
                if not moves_now:
                    next_distribution[(index, direction)] += probability
                    edge_probability[(old_cell, old_cell)] += probability
                    continue
                next_distribution[(index, direction)] += probability * pause_prob
                edge_probability[(old_cell, old_cell)] += probability * pause_prob
                next_index, next_direction = _advance_index(route, index, direction)
                next_distribution[(next_index, next_direction)] += probability * (1.0 - pause_prob)
                edge_probability[(old_cell, route[next_index])] += probability * (1.0 - pause_prob)
            distribution = dict(next_distribution)
            for (index, _direction), probability in distribution.items():
                if probability >= 0.30:
                    positions[time].add(route[index])
            for edge, probability in edge_probability.items():
                if probability >= 0.30:
                    swaps[time].add(edge)
            updated_states.append((obstacle, distribution, None))
        states_by_obstacle = updated_states
    return positions, swaps


def time_aware_path(env, robot_id: str, goal: tuple, reservations=None,
                    horizon: int | None = None, check_mask: bool = True):
    """Find a low-cost path through predicted forklift and teammate occupancy.

    Search is time-expanded over ``(cell, tick)``. If the full target lies beyond
    the bounded prediction horizon, return the safest reachable frontier path
    that makes the best static-route progress; the controller replans next tick.
    """
    robot = env.robots[robot_id]
    start = robot.pos
    if start == goal:
        return [start]
    remaining_steps = max(1, int(env.cfg["max_steps"] - env.step_count))
    horizon = min(48, remaining_steps) if horizon is None else min(int(horizon), remaining_steps)
    horizon = max(1, horizon)
    reservations = reservations or {}
    fork_cells, fork_edges = forklift_forecast(env, min(horizon, 12))
    # Only aisle blockages are impassable. A charger outage leaves the cell
    # traversable; treating it as a wall made robots dance beside an offline
    # charger instead of waiting on it (seed 940009 / hard).
    blocked_events = tuple(event for event in env.events if event.kind == "blockage")
    active_mask = env.valid_actions(robot_id) if check_mask else None
    occupied_now = {other.pos for other_id, other in env.robots.items() if other_id != robot_id}
    action_sequence = itertools.count()

    from .energy import distance_map, inactive_robot_cells, route_blocked
    dead_cells = inactive_robot_cells(env, robot_id)
    goal_map = distance_map(env, goal, route_blocked(env, robot_id))

    def heuristic(cell):
        # Dynamic distance (blockages + stopped robots are walls) keeps the
        # search from steering into a corridor that a dead robot seals.
        return float(goal_map.get(cell, 1_000 + abs(cell[0] - goal[0]) + abs(cell[1] - goal[1])))

    start_state = (start, 0)
    frontier = [(heuristic(start), 0.0, next(action_sequence), start_state)]
    came_from = {start_state: None}
    cost_so_far = {start_state: 0.0}
    best_state = start_state
    best_key = (heuristic(start), 0, 0.0)
    forecast_end = max(fork_cells) if fork_cells else 0

    def holdable(cell, time_index):
        # A partial (frontier) path may only end where the robot can safely
        # keep waiting for the rest of the forecast window. Otherwise the search
        # greedily walks into a 1-wide forklift aisle toward an oncoming
        # forklift and gets frozen there (seed 940008 / hard, x=9 aisle).
        return all(cell not in fork_cells.get(t, ()) for t in range(time_index + 1, forecast_end + 1))

    while frontier:
        _priority, current_cost, _order, (cell, time_index) = heapq.heappop(frontier)
        if current_cost > cost_so_far.get((cell, time_index), float("inf")) + 1e-9:
            continue
        state = (cell, time_index)
        if cell == goal:
            best_state = state
            break
        if time_index >= horizon:
            continue

        next_time = time_index + 1
        if cell == goal:
            continue
        moves = [(action, delta) for action, delta in MOVES.items()]
        moves.append((4, (0, 0)))  # WAIT
        for action, (dx, dy) in moves:
            next_cell = (cell[0] + dx, cell[1] + dy)
            if action != 4 and (next_cell not in FREE or next_cell in dead_cells):
                continue
            if time_index == 0 and action != 4:
                if active_mask is not None and not active_mask[action]:
                    continue
                if active_mask is None and next_cell in occupied_now:
                    continue
            if any(event.cell == next_cell and event.until > env.step_count + time_index
                   for event in blocked_events):
                continue
            if next_cell in fork_cells.get(next_time, set()):
                continue
            if (next_cell, cell) in fork_edges.get(next_time, set()):
                continue
            other_next = reservations.get(next_time)
            other_previous = reservations.get(time_index)
            if other_next is not None and next_cell == other_next:
                continue
            if other_previous is not None and next_cell == other_previous and cell == other_next:
                continue

            # Waiting costs half the energy of a move (idle 1 vs move 2). A wait
            # dearer than a move made back-and-forth "dancing" the cheapest
            # way to pass time in partial plans.
            step_cost = 0.75 if action == 4 else 1.0
            new_cost = current_cost + step_cost
            new_state = (next_cell, next_time)
            if new_cost + 1e-9 >= cost_so_far.get(new_state, float("inf")):
                continue
            cost_so_far[new_state] = new_cost
            came_from[new_state] = state
            h = heuristic(next_cell)
            candidate_key = (h, -next_time, new_cost)
            if candidate_key < best_key and holdable(next_cell, next_time):
                best_key, best_state = candidate_key, new_state
            heapq.heappush(frontier, (new_cost + h, new_cost, next(action_sequence), new_state))

    path = []
    state = best_state
    while state is not None:
        path.append(state[0])
        state = came_from[state]
    path.reverse()
    return path
