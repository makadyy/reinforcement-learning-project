"""Cost-balanced allocation of the existing randomly generated package set.

The allocator changes package ownership and order only. It preserves the sampled
pickup/delivery pairs and the configured package count, and it computes deadlines
with the environment's existing cumulative distance and tightness rule.
"""
from __future__ import annotations

import math
from itertools import combinations, permutations

from .layout import CHARGERS, DELIVERIES, PICKUPS, ROBOT_STARTS, STATIC_DIST

TASK_ALLOCATION_ID = "cost_balanced_v1"


def _route_profile(robot_id: str, sequence: tuple, cfg: dict) -> tuple[float, int, int]:
    """Estimate route time, static moves, and charging visits for one package order."""
    position = ROBOT_STARTS[robot_id]
    battery = 100.0
    capacity = 100.0
    move_cost = 2.0
    charge_rate = 10.0
    elapsed = 0.0
    static_moves = 0
    charging_visits = 0
    expected_wait_per_move = (cfg["moving_obstacles"] * cfg["obstacle_pause_prob"] * 0.25
                              + cfg["event_rate_per_step"] * 2.0)

    for package in sequence:
        for target in (PICKUPS[package.pickup], DELIVERIES[package.delivery]):
            moves = int(STATIC_DIST[target][position])
            charger_moves = min(int(STATIC_DIST[charger][target]) for charger in CHARGERS)
            required = (moves + charger_moves) * move_cost + 12.0
            if battery + 1e-9 < required:
                if position in CHARGERS:
                    charger = position
                else:
                    charger = min(CHARGERS, key=lambda cell: (STATIC_DIST[cell][position], cell))
                    to_charger = int(STATIC_DIST[charger][position])
                    static_moves += to_charger
                    elapsed += to_charger * (1.0 + expected_wait_per_move)
                    battery -= to_charger * move_cost
                    position = charger
                if battery < capacity:
                    charging_visits += 1
                    charge_steps = int((capacity - battery + charge_rate - 1e-9) // charge_rate)
                    elapsed += charge_steps
                    battery = capacity
                moves = int(STATIC_DIST[target][position])

            static_moves += moves
            elapsed += moves * (1.0 + expected_wait_per_move)
            battery -= moves * move_cost
            # One service tick is required at either pickup or delivery. Pickup
            # is followed by the same charge-feasibility check as other legs.
            elapsed += 1.0
            battery -= 1.0
            position = target

    return elapsed, static_moves, charging_visits


def balance_package_queues(robots: dict, cfg: dict, base_deadline_slack: int) -> dict:
    """Assign the same sampled jobs to two robots to reduce completion imbalance.

    Each robot keeps the same number of tasks. A small exhaustive search is
    bounded by the hard-level maximum of eight packages (70 partitions and 24
    orders per four-package subset).
    """
    robot_ids = tuple(robots)
    if len(robot_ids) != 2:
        return {}
    first_id, second_id = robot_ids
    first_count, second_count = len(robots[first_id].queue), len(robots[second_id].queue)
    if first_count != second_count or first_count == 0:
        return {}

    packages = tuple(sorted(robots[first_id].queue + robots[second_id].queue,
                            key=lambda item: item.id))
    count = first_count
    profile_cache = {}

    def best_order(robot_id, subset):
        cache_key = (robot_id, tuple(sorted(item.id for item in subset)))
        if cache_key in profile_cache:
            return profile_cache[cache_key]
        candidates = []
        for sequence in permutations(subset):
            profile = _route_profile(robot_id, sequence, cfg)
            candidates.append((profile[0], profile[1], profile[2],
                               tuple(item.id for item in sequence), sequence, profile))
        best = min(candidates)
        profile_cache[cache_key] = (best[4], best[5])
        return profile_cache[cache_key]

    best = None
    all_indices = set(range(len(packages)))
    for selected in combinations(range(len(packages)), count):
        selected_set = set(selected)
        first_jobs = tuple(packages[index] for index in selected)
        second_jobs = tuple(packages[index] for index in sorted(all_indices - selected_set))
        first_sequence, first_profile = best_order(first_id, first_jobs)
        second_sequence, second_profile = best_order(second_id, second_jobs)

        duplicate_pickup = int(first_sequence[0].pickup == second_sequence[0].pickup)
        duplicate_delivery = int(first_sequence[0].delivery == second_sequence[0].delivery)
        tiebreak = (tuple(item.id for item in first_sequence), tuple(item.id for item in second_sequence))
        score = (duplicate_pickup, duplicate_delivery,
                 max(first_profile[0], second_profile[0]),
                 abs(first_profile[0] - second_profile[0]),
                 first_profile[0] + second_profile[0], tiebreak)
        candidate = (score, first_sequence, second_sequence, first_profile, second_profile)
        if best is None or score < best[0]:
            best = candidate

    _, first_sequence, second_sequence, first_profile, second_profile = best
    tightness = float(cfg["deadline_tightness"])
    for robot_id, sequence in ((first_id, first_sequence), (second_id, second_sequence)):
        position = ROBOT_STARTS[robot_id]
        cumulative_moves = 0
        for index, package in enumerate(sequence, start=1):
            pickup = PICKUPS[package.pickup]
            delivery = DELIVERIES[package.delivery]
            cumulative_moves += int(STATIC_DIST[pickup][position])
            cumulative_moves += int(STATIC_DIST[delivery][pickup]) + 2
            package.deadline = int(math.ceil(tightness * cumulative_moves)) + base_deadline_slack
            package.id = f"{robot_id[-1]}-{index}"
            position = delivery
        robots[robot_id].queue = list(sequence)

    return {
        first_id: {"estimated_route_time": round(first_profile[0], 3),
                   "static_moves": first_profile[1], "estimated_charging_visits": first_profile[2]},
        second_id: {"estimated_route_time": round(second_profile[0], 3),
                    "static_moves": second_profile[1], "estimated_charging_visits": second_profile[2]},
    }
