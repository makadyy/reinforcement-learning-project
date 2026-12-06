"""Reference layout `default_12x12_v1` (ARCHITECTURE §4.1). Origin top-left, x east, y south."""
from collections import deque

LAYOUT_ID = "default_12x12_v1"
GRID = [
    ".......C....",
    "..##.##.##..",
    "P.##.##.##..",
    "...........D",
    "..##.##.##..",
    "P.##.##.##..",
    "...........D",
    "..##.##.##..",
    "P.##.##.##..",
    "...........D",
    "..##.##.##..",
    "....C.......",
]
W = H = 12

SHELVES = frozenset((x, y) for y, row in enumerate(GRID) for x, c in enumerate(row) if c == "#")
PICKUPS = [(0, 2), (0, 5), (0, 8)]           # P1 P2 P3
DELIVERIES = [(11, 9), (11, 6), (11, 3)]     # D1 D2 D3
CHARGERS = [(4, 11), (7, 0)]                 # C1 C2
STATION_NAMES = {**{c: f"P{i+1}" for i, c in enumerate(PICKUPS)},
                 **{c: f"D{i+1}" for i, c in enumerate(DELIVERIES)},
                 **{c: f"C{i+1}" for i, c in enumerate(CHARGERS)}}
TARGET_ID = {"P1": 0, "P2": 1, "P3": 2, "D1": 3, "D2": 4, "D3": 5, "C1": 6, "C2": 7, "NONE": 8}
ROBOT_STARTS = {"robot_1": (1, 0), "robot_2": (10, 11)}

# Moving-obstacle (forklift) patrol routes, ping-pong.
PATROLS = {
    "M1": [(x, 6) for x in range(1, 11)],
    "M2": [(4, y) for y in range(1, 11)],
    "M3": [(7, y) for y in range(1, 11)],
}

FREE = frozenset((x, y) for x in range(W) for y in range(H) if (x, y) not in SHELVES)
PATROL_CELLS = frozenset(c for r in PATROLS.values() for c in r)
STATIONS = frozenset(PICKUPS + DELIVERIES + CHARGERS)
BLOCKABLE = sorted(FREE - STATIONS - PATROL_CELLS)   # 66 cells (ARCHITECTURE §4.1)

MOVES = {0: (0, -1), 1: (0, 1), 2: (-1, 0), 3: (1, 0)}   # UP DOWN LEFT RIGHT


def neighbors(c, blocked=frozenset()):
    x, y = c
    for dx, dy in MOVES.values():
        n = (x + dx, y + dy)
        if n in FREE and n not in blocked:
            yield n


def bfs_dist(goal, blocked=frozenset()):
    """Shortest-path distance from every free cell to `goal` (static layout + given blocked cells)."""
    d = {goal: 0}
    q = deque([goal])
    while q:
        c = q.popleft()
        for n in neighbors(c, blocked):
            if n not in d:
                d[n] = d[c] + 1
                q.append(n)
    return d


def bfs_path(start, goal, blocked=frozenset()):
    prev = {start: None}
    q = deque([start])
    while q:
        c = q.popleft()
        if c == goal:
            break
        for n in neighbors(c, blocked):
            if n not in prev:
                prev[n] = c
                q.append(n)
    if goal not in prev:
        return []
    path, c = [], goal
    while c is not None:
        path.append(c)
        c = prev[c]
    return path[::-1]


def connected(blocked):
    cells = FREE - set(blocked)
    start = next(iter(cells))
    return len(bfs_dist(start, frozenset(blocked))) == len(cells)


STATIC_DIST = {s: bfs_dist(s) for s in PICKUPS + DELIVERIES + CHARGERS}


def layout_view():
    return {
        "layout_id": LAYOUT_ID, "width": W, "height": H,
        "shelves": sorted(SHELVES),
        "pickups": [{"id": f"P{i+1}", "x": x, "y": y} for i, (x, y) in enumerate(PICKUPS)],
        "deliveries": [{"id": f"D{i+1}", "x": x, "y": y} for i, (x, y) in enumerate(DELIVERIES)],
        "chargers": [{"id": f"C{i+1}", "x": x, "y": y} for i, (x, y) in enumerate(CHARGERS)],
        "robot_starts": {k: list(v) for k, v in ROBOT_STARTS.items()},
        "patrols": {k: [list(c) for c in v] for k, v in PATROLS.items()},
    }
