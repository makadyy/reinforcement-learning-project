"""Run from backend/: python -m pytest -q tests/test_omnistock_16x16.py"""
import math
import pytest

from app.environment import layout
from app.environment.env import (STATE_FEATURE_ORDER, STATE_RADICES, THEORETICAL_STATE_SPACE,
                                ENCODER_VERSION, WarehouseEnv, decode_state, encode_state)


def test_canonical_layout_is_exactly_16x16():
    assert layout.LAYOUT_ID == "default_16x16_v1"
    assert (layout.W, layout.H) == (16, 16)
    assert len(layout.GRID) == 16
    assert all(len(row) == 16 for row in layout.GRID)
    view = layout.layout_view()
    assert view["width"] == view["height"] == 16


def test_station_manifest_matches_grid_and_is_reachable():
    assert len(layout.PICKUPS) == 3
    assert len(layout.DELIVERIES) == 3
    assert len(layout.CHARGERS) == 2
    assert layout.connected(())
    assert all(c in layout.FREE for c in layout.STATIONS)
    assert all(c in layout.FREE for c in layout.ROBOT_STARTS.values())
    assert all(c in layout.FREE for route in layout.PATROLS.values() for c in route)
    for station in layout.STATIONS:
        assert all(station in d for d in layout.STATIC_DIST.values())


def test_encoder_is_versioned_for_16x16_and_state_space_is_derived():
    assert ENCODER_VERSION == "se-1.3"
    assert STATE_RADICES[:2] == [16, 16]
    assert THEORETICAL_STATE_SPACE == math.prod(STATE_RADICES) == 16_325_867_520_000
    assert len(STATE_RADICES) == len(STATE_FEATURE_ORDER)


def test_mixed_radix_encoder_round_trips_and_rejects_out_of_range_features():
    features = [radix - 1 for radix in STATE_RADICES]
    state_id = encode_state(features)
    assert state_id == THEORETICAL_STATE_SPACE - 1
    assert decode_state(state_id) == tuple(features)
    with pytest.raises(ValueError, match="outside its radix"):
        encode_state([*features[:-1], STATE_RADICES[-1]])
    with pytest.raises(ValueError, match="feature"):
        encode_state(features[:-1])


def test_environment_reset_produces_two_valid_encoded_observations():
    env = WarehouseEnv(num_robots=2, difficulty="easy", shaping=False)
    obs = env.reset(seed=20261207)
    assert set(obs) == {"robot_1", "robot_2"}
    assert all(isinstance(v, int) and 0 <= v < THEORETICAL_STATE_SPACE for v in obs.values())
    assert len(env.robots) == 2


def test_inactive_robot_cell_remains_occupied():
    """A finished robot is still a physical obstacle to another active robot."""
    env = WarehouseEnv(num_robots=2, difficulty="easy", shaping=False)
    env.reset(seed=20261208)
    env.robots["robot_2"].pos = (2, 0)
    env.robots["robot_2"].status = "finished"
    assert env.valid_actions("robot_1")[3] is False
    old_pos = env.robots["robot_1"].pos
    env.step({"robot_1": 3})  # invalid command is rejected; it must not enter an occupied cell
    assert env.robots["robot_1"].status == "active"
    assert env.robots["robot_1"].pos == old_pos
    assert env.robots["robot_1"].invalid_actions == 1
    assert env.features("robot_1")[8] == 2  # RIGHT neighbor occupancy is represented as a local hazard


def test_energy_metrics_track_consumption_and_charging_separately():
    from app.environment.env import CHARGE, WAIT
    from app.environment.layout import CHARGERS

    env = WarehouseEnv(num_robots=2, difficulty="easy", shaping=False)
    env.reset(seed=20261209)
    charger_robot = env.robots["robot_1"]
    charger_robot.pos = CHARGERS[0]
    # Charge only when the current leg cannot be completed with reserve.
    charger_robot.battery = 10.0
    idle_robot = env.robots["robot_2"]

    env.step({"robot_1": CHARGE, "robot_2": WAIT})
    assert charger_robot.energy_charged == 10.0
    assert charger_robot.energy_consumed == 0.0
    assert charger_robot.battery == 20.0
    assert idle_robot.energy_consumed == 1.0


def test_battery_energy_counters_do_not_overstate_a_depletion_step():
    from app.environment.env import WAIT

    env = WarehouseEnv(num_robots=2, difficulty="easy", shaping=False)
    env.reset(seed=20261211)
    robot = env.robots["robot_1"]
    robot.battery = 1.0
    env.step({"robot_1": WAIT, "robot_2": WAIT})
    assert robot.energy_consumed == 1.0
    assert robot.energy_charged == 0.0
    assert robot.battery == 0.0
    assert robot.status == "depleted"
    assert robot.failure_reason == "battery_depleted_away_from_online_charger"
    assert robot.failure_step == 1
    assert robot.failure_position == robot.pos


def test_online_policy_fork_preserves_the_selected_algorithm():
    from app.algorithms.agents import SARSA
    from app.services.simulation import SimulationService

    class Registry:
        def __init__(self, agent):
            self.agent = agent
        def get(self, _name):
            return self.agent

    parent = SARSA(alpha=0.1, gamma=0.99, epsilon=0.0, seed=11)
    parent.Q[10] = __import__("numpy").zeros(8, dtype=__import__("numpy").float32)
    service = SimulationService()
    service.registry = Registry(parent)
    service.config.update({"agent": "sarsa", "online_learning": True})

    online = service._policy()
    assert isinstance(online, SARSA)
    assert online is not parent
    assert online.Q is not parent.Q
    assert online.epsilon == 0.02
    assert parent.epsilon == 0.0


def test_checkpoint_round_trip_is_versioned_and_integrity_checked(tmp_path):
    import numpy as np
    from app.algorithms.agents import QLearning, SARSA

    path = tmp_path / "q_learning.npz"
    agent = QLearning(alpha=0.1, gamma=0.99, epsilon=0.05, seed=4)
    agent.Q[123] = np.arange(8, dtype=np.float32)
    agent.save(str(path), {"episodes": 100})

    loaded = QLearning().load(str(path))
    assert np.array_equal(loaded.Q[123], agent.Q[123])
    with pytest.raises(ValueError, match="algorithm mismatch"):
        SARSA().load(str(path))

    # A bit flip must not silently load as a valid policy.
    with path.open("r+b") as f:
        f.seek(-1, 2)
        byte = f.read(1)
        f.seek(-1, 2)
        f.write(bytes([byte[0] ^ 0x01]))
    with pytest.raises(ValueError, match="checksum mismatch"):
        QLearning().load(str(path))


def test_policy_reconfiguration_is_serialized_and_applied_on_new_episode():
    import asyncio
    from app.algorithms.agents import SARSA
    from app.services.simulation import SimulationService

    class Registry:
        def __init__(self):
            self.agent = SARSA(seed=19)
        def get(self, _name):
            return self.agent

    service = SimulationService()
    service.registry = Registry()
    # The validated guided pair is now the default agent; this test exercises the
    # legacy ensemble -> single-policy reconfiguration path, so pin the legacy default.
    service.config["agent"] = "ensemble"
    service.status = "running"
    with pytest.raises(ValueError, match="PAUSE_BEFORE_POLICY_CHANGE"):
        asyncio.run(service.configure(agent="sarsa"))
    assert service.config["agent"] == "ensemble"  # rejected update is atomic

    # Ensembles now support online learning (isolated member children), but the
    # mode still cannot change while running.
    with pytest.raises(ValueError, match="PAUSE_BEFORE_POLICY_CHANGE"):
        asyncio.run(service.configure(online_learning=True))
    assert service.config["online_learning"] is False

    service.status = "paused"
    with pytest.raises(ValueError, match="INVALID_AGENT"):
        asyncio.run(service.configure(agent="not-a-policy"))
    with pytest.raises(ValueError, match="INVALID_DIFFICULTY"):
        asyncio.run(service.configure(difficulty="impossible"))
    with pytest.raises(ValueError, match="INVALID_ROBOT_COUNT"):
        asyncio.run(service.configure(num_robots=3))
    with pytest.raises(ValueError, match="INVALID_SPEED"):
        asyncio.run(service.configure(speed=float("nan")))
    assert service.config["difficulty"] == "easy"
    assert service.config["num_robots"] == 2
    assert service.config["speed"] == 4.0

    asyncio.run(service.configure(agent="sarsa"))
    assert service._needs_new_episode is True
    service._new_episode()
    assert service._needs_new_episode is False
    assert service.agent.algorithm == "sarsa"


def test_live_snapshot_exposes_no_planner_route():
    """The UI contract carries robot state, never an auxiliary planned route."""
    assert not hasattr(layout, "bfs_path")
    assert not hasattr(layout, "bfs_dist")
    assert callable(layout.grid_distance_map)
    env = WarehouseEnv(num_robots=2, difficulty="easy", shaping=False)
    env.reset(seed=20261210)
    snapshot = env.snapshot()
    assert all("path" not in robot for robot in snapshot["robots"])


def test_training_samples_all_team_next_actions_before_any_q_update():
    """Shared-policy team updates must not privilege the first robot in dict order."""
    from types import SimpleNamespace
    from app.training.train import run_episode

    class FakeEnv:
        def __init__(self):
            self.step_count = 0
            self.robots = {
                "robot_1": SimpleNamespace(total_reward=0.0, deliveries=0),
                "robot_2": SimpleNamespace(total_reward=0.0, deliveries=0),
            }

        def reset(self, seed=None, difficulty=None):
            self.step_count = 0
            return {"robot_1": 1, "robot_2": 2}

        def valid_actions(self, rid):
            return [True, True]

        def step(self, actions):
            self.step_count += 1
            return {
                "robot_1": {"obs": 11, "reward": 0.0, "shaping": 0.0, "terminated": False, "truncated": False, "outcome": None},
                "robot_2": {"obs": 12, "reward": 0.0, "shaping": 0.0, "terminated": False, "truncated": False, "outcome": None},
            }

        def done(self):
            return self.step_count >= 1

    class RecordingAgent:
        algorithm = "sarsa"

        def __init__(self):
            self.updates = 0
            self.action_update_versions = []
            self.bootstrap_update_versions = []

        def act(self, state, mask, eps=None):
            self.action_update_versions.append(self.updates)
            return 0

        def bootstrap(self, state, mask, action):
            self.bootstrap_update_versions.append(self.updates)
            return 0.0

        def update(self, *args):
            self.updates += 1

    agent = RecordingAgent()
    run_episode(agent, FakeEnv(), learn=True, seed=42)
    # Two initial actions and two next actions; none may observe a prior peer update.
    assert agent.action_update_versions == [0, 0, 0, 0]
    assert agent.bootstrap_update_versions == [0, 0]
    assert agent.updates == 2


def test_off_policy_training_selects_next_behavior_after_team_updates():
    """QL/Expected-SARSA must not execute a stale action sampled before shared-Q updates."""
    from types import SimpleNamespace
    from app.training.train import run_episode

    class FakeEnv:
        def __init__(self):
            self.step_count = 0
            self.robots = {
                "robot_1": SimpleNamespace(total_reward=0.0, deliveries=0),
                "robot_2": SimpleNamespace(total_reward=0.0, deliveries=0),
            }

        def reset(self, seed=None, difficulty=None):
            self.step_count = 0
            return {"robot_1": 1, "robot_2": 2}

        def active_ids(self):
            return [] if self.done() else ["robot_1", "robot_2"]

        def valid_actions(self, rid):
            return [True, True]

        def step(self, actions):
            self.step_count += 1
            return {
                "robot_1": {"obs": 11 + self.step_count, "reward": 0.0, "shaping": 0.0, "terminated": False, "truncated": False, "outcome": None},
                "robot_2": {"obs": 21 + self.step_count, "reward": 0.0, "shaping": 0.0, "terminated": False, "truncated": False, "outcome": None},
            }

        def done(self):
            return self.step_count >= 2

    class RecordingAgent:
        algorithm = "q_learning"

        def __init__(self):
            self.updates = 0
            self.action_update_versions = []
            self.bootstrap_update_versions = []

        def act(self, state, mask, eps=None):
            self.action_update_versions.append(self.updates)
            return 0

        def bootstrap(self, state, mask, action):
            self.bootstrap_update_versions.append(self.updates)
            return 0.0

        def update(self, *args):
            self.updates += 1

    agent = RecordingAgent()
    run_episode(agent, FakeEnv(), learn=True, seed=43)
    assert agent.action_update_versions == [0, 0, 2, 2]
    assert agent.bootstrap_update_versions == [0, 0, 2, 2]
    assert agent.updates == 4


def test_online_update_samples_behavior_actions_with_algorithm_correct_timing():
    """Only SARSA carries a pre-update next action; QL/Expected-SARSA act after the update."""
    import asyncio
    from app.services.simulation import SimulationService

    class FakePolicy:
        def __init__(self, algorithm):
            self.algorithm = algorithm
            self.updates = 0
            self.action_versions = []
            self.bootstrap_versions = []

        def act(self, state, mask, eps=0.0):
            self.action_versions.append(self.updates)
            return 0

        def bootstrap(self, state, mask, action):
            self.bootstrap_versions.append((self.updates, action))
            return 0.0

        def update(self, *args, **kwargs):
            self.updates += 1

    class FakeEnv:
        def __init__(self):
            self.step_count = 0
            self.tick_events = []

        def active_ids(self):
            return ["robot_1", "robot_2"]

        def valid_actions(self, rid):
            return [True] * 8

        def step(self, actions):
            self.step_count += 1
            return {
                rid: {"obs": state + 10, "reward": 0.0, "shaping": 0.0,
                      "terminated": False, "truncated": False}
                for rid, state in (("robot_1", 1), ("robot_2", 2))
            }

        def snapshot(self):
            return {"step": self.step_count, "robots": []}

        def done(self):
            return False

    for algorithm in ("q_learning", "expected_sarsa", "sarsa"):
        service = SimulationService()
        policy = FakePolicy(algorithm)
        service.config["agent"] = algorithm  # legacy se-1.3 observation path
        service.env = FakeEnv()
        service.agent = service.online_agent = policy
        service._obs = {"robot_1": 1, "robot_2": 2}
        service.config["online_learning"] = True
        asyncio.run(service._tick_locked())
        first_pending = dict(service._pending_actions)
        asyncio.run(service._tick_locked())

        assert policy.updates == 4
        if algorithm == "sarsa":
            assert len(first_pending) == 2
            assert policy.action_versions == [0, 0, 0, 0, 2, 2]
            assert service.online_updates == 4
        else:
            assert first_pending == {}
            assert policy.action_versions == [0, 0, 2, 2]
            assert service.online_updates == 4


def test_random_blockage_never_spawns_under_a_robot_or_forklift():
    from app.environment.layout import BLOCKABLE

    env = WarehouseEnv(num_robots=2, difficulty="easy", shaping=False)
    env.reset(seed=20261212)
    occupied = env.robots["robot_1"].pos
    assert occupied in BLOCKABLE

    class ForcedEventRng:
        def random(self):
            return 0.0  # trigger a blockage event
        def integers(self, high):
            return BLOCKABLE.index(occupied) if high == len(BLOCKABLE) else 0

    env.rng["events"] = ForcedEventRng()
    env._events_tick()
    assert occupied not in env.blocked_cells()
    assert all(e.cell != occupied for e in env.events)


def test_charger_planner_uses_next_leg_and_does_not_shuttle_for_full_package_route():
    from app.environment.layout import CHARGERS, PICKUPS, STATIC_DIST

    env = WarehouseEnv(num_robots=2, difficulty="easy", shaping=False)
    env.reset(seed=900000)
    robot = env.robots["robot_2"]
    task_target = env.target_cell(robot)

    # The complete pickup+delivery route may exceed one charge, but the next
    # station and a post-station charger must be reachable before dispatch.
    assert env.required_energy(robot) < 100
    assert env.navigation_target_cell(robot) == task_target

    # Starting at the charger fully charged must send the robot toward its
    # task, not back to the same charger.
    robot.pos = CHARGERS[1]
    robot.battery = 100.0
    assert env.navigation_target_cell(robot) == task_target
    start_distance = STATIC_DIST[task_target][robot.pos]
    step_away = next(
        (robot.pos[0] + dx, robot.pos[1] + dy)
        for action, (dx, dy) in __import__("app.environment.env", fromlist=["MOVES"]).MOVES.items()
        if env.valid_actions("robot_2")[action]
        and STATIC_DIST[task_target].get((robot.pos[0] + dx, robot.pos[1] + dy), 10**6) < start_distance
    )
    robot.pos = step_away
    robot.battery -= 2.0
    assert env.navigation_target_cell(robot) == task_target


def test_encoder_exposes_team_battery_and_terminal_status():
    env = WarehouseEnv(num_robots=2, difficulty="easy", shaping=False)
    env.reset(seed=20261208)
    robot_1 = env.robots["robot_1"]
    robot_2 = env.robots["robot_2"]
    robot_2.battery = 20.0
    features = env.features("robot_1")
    # The final features are teammate stage, battery bucket, terminal status,
    # and shared navigation-target conflict.
    assert features[-4] in (0, 1, 2)
    assert features[-3] == 2
    assert features[-2] == 0  # active teammate
    assert features[-1] in (0, 1)
    assert env.observe("robot_1") < THEORETICAL_STATE_SPACE
    robot_2.status = "finished"
    assert env.features("robot_1")[-2] == 1


def test_pickup_and_delivery_transitions_are_committed_exactly_once():
    from app.environment.env import PICKUP, DELIVER
    from app.environment.layout import PICKUPS, DELIVERIES

    env = WarehouseEnv(num_robots=2, difficulty="easy", shaping=False)
    env.reset(seed=20261208)
    env.obstacles = []  # isolate task-state transitions from stochastic forklift collisions
    robot = env.robots["robot_1"]
    package = robot.package
    robot.pos = PICKUPS[package.pickup]
    env.step({"robot_1": PICKUP, "robot_2": 4})
    assert package.state == "carried"
    assert robot.carrying is True
    assert robot.deliveries == 0

    robot.pos = DELIVERIES[package.delivery]
    env.step({"robot_1": DELIVER, "robot_2": 4})
    assert package.state == "delivered"
    assert robot.deliveries == 1
    assert robot.current == 1
    assert any(event["type"] == "package_delivered" for event in env.tick_events)


def test_active_target_reservation_resolves_pickup_and_delivery_duplicates():
    from app.environment.layout import PICKUPS, DELIVERIES

    env = WarehouseEnv(num_robots=2, difficulty="easy", shaping=False)
    env.reset(seed=20261208)
    one, two = env.robots["robot_1"], env.robots["robot_2"]
    two.package.pickup = one.package.pickup
    env._ensure_active_targets_unique()
    assert one.package.pickup != two.package.pickup

    one.package.state = two.package.state = "carried"
    two.package.delivery = one.package.delivery
    env._ensure_active_targets_unique()
    assert one.package.delivery != two.package.delivery


def test_independent_robot_policy_updates_do_not_mutate_the_other_q_table():
    import numpy as np
    from app.algorithms.agents import QLearning, RobotPolicySet

    first = QLearning(seed=1)
    second = QLearning(seed=2)
    policies = RobotPolicySet({"robot_1": first, "robot_2": second})
    policies.update_for("robot_1", 101, 0, 5.0, 102, False, [True] * 8, None, 0.0)
    assert 101 in first.Q
    assert 101 not in second.Q
    assert policies.q_table_size == len(first.Q) + len(second.Q) == 1


def test_report_store_survives_reset_and_service_reconstruction(tmp_path, monkeypatch):
    import asyncio
    from app.services import simulation as simulation_module
    from app.services.reporting import ReportStore

    monkeypatch.setattr(simulation_module, "ROOT", str(tmp_path))
    store = ReportStore(tmp_path / "data" / "reports")
    saved = store.persist({
        "episode": 17, "success": False, "team_reward": 21.5,
        "robots": [{"id": "robot_2", "status": "timeout", "failure_reason": "episode_step_limit_reached",
                    "failure_step": 220, "battery_end": 31, "trajectory": [{"step": 0, "battery_pct": 100}]}],
    })
    assert saved["persisted"] is True
    first_service = simulation_module.SimulationService()
    assert first_service.last_episode["report_id"] == saved["report_id"]
    asyncio.run(first_service.reset())
    assert first_service.last_episode["report_id"] == saved["report_id"]

    restarted = simulation_module.SimulationService()
    assert restarted.episode == 17
    assert restarted.last_episode["robots"][0]["failure_step"] == 220
    assert restarted.report_store.get(saved["report_id"])["persisted"] is True
    listed = restarted.report_store.list_recent(10)
    assert listed[0]["report_id"] == saved["report_id"]


def test_every_starting_task_has_a_reachable_next_station_and_following_charger():
    from app.environment.layout import CHARGERS, FREE, PICKUPS, DELIVERIES, STATIC_DIST

    env = WarehouseEnv(num_robots=2, difficulty="easy", shaping=False)
    for seed in range(900000, 900100):
        env.reset(seed=seed)
        for robot in env.robots.values():
            target = env.target_cell(robot)
            nearest_post_charger = min(STATIC_DIST[charger][target] for charger in CHARGERS)
            conservative_energy = (STATIC_DIST[target][robot.pos] + nearest_post_charger) * 2 + 10
            assert conservative_energy <= 100
            # The dynamic planner includes current safe-path detours/waits,
            # charger-outage reserve, one service tick, and a larger reserve.
            assert env.required_energy(robot) >= conservative_energy
