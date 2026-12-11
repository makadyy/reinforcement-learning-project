"""
Live simulation runner (ARCHITECTURE §7.2). The only place outside training that calls env.step.

Every action comes from a trained checkpoint (or the Ensemble of them). Nothing is scripted:
if no checkpoint exists, the agent cannot be started (AGENT_NOT_TRAINED).

Bonus hooks used live:
  * Online RL (Bonus 3): a forked paired policy set keeps learning with the selected
    Q-Learning / SARSA / Expected-SARSA update rule while frozen parent checkpoints stay untouched.
  * Adaptive environment (Bonus 4): after each episode the difficulty for the NEXT episode is raised
    or lowered from the recent success rate. Difficulty never changes mid-episode or changes the layout.
"""
import asyncio
import copy
import hashlib
import json
import os
import time
import uuid
from datetime import datetime, timezone
from collections import deque

import numpy as np

from app.algorithms.agents import ALGORITHMS, EnsembleAgent, RobotPolicySet, task_terminal
from app.environment.env import (WarehouseEnv, ACTIONS, ENCODER_VERSION, STATE_FEATURE_ORDER,
                                 STATE_RADICES, THEORETICAL_STATE_SPACE)
from app.environment.layout import LAYOUT_ID
from app.environment.task_allocation import TASK_ALLOCATION_ID
from app.services.reporting import EpisodeRecorder, ReportStore
from app.services.guided_registry import GUIDED_AGENT_ID, GuidedRegistry, file_stamp
from app.environment import guided_encoder as ge

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CKPT = os.path.join(ROOT, "data", "checkpoints")
LEVELS = ["easy", "medium", "hard"]
GUIDED_ENCODER_LABEL = ge.GUIDED_ENCODER_VERSION
AGENT_LABELS = {"q_learning": "Q-Learning", "sarsa": "SARSA", "expected_sarsa": "Expected SARSA",
                "ensemble": "Ensemble (Q-Averaging)", "ensemble_vote": "Ensemble (Majority Vote)",
                GUIDED_AGENT_ID: "Guided Expected SARSA (se-2.1)"}
# Policies that may fork an online-learning child. Ensembles never mix encoders:
# they combine only the three legacy se-1.3 algorithms.
ONLINE_ELIGIBLE = tuple(ALGORITHMS) + (GUIDED_AGENT_ID,)
# The guided pair was trained/evaluated with two cooperating robots only; a one-robot
# run would be an untested configuration, so it is refused rather than misreported.
GUIDED_NUM_ROBOTS = 2


def adaptive_difficulty_transition(current: str, recent_successes, window: int = 5):
    """Return the next difficulty only after a full evidence window.

    The 0.80 / 0.30 thresholds leave a neutral band to reduce oscillation.
    A transition consumes the window; callers should clear it after a change.
    """
    if current not in LEVELS or window < 1 or len(recent_successes) < window:
        return None
    rate = float(np.mean([bool(x) for x in list(recent_successes)[-window:]]))
    index = LEVELS.index(current)
    if rate >= 0.80 and index < len(LEVELS) - 1:
        return LEVELS[index + 1]
    if rate <= 0.30 and index > 0:
        return LEVELS[index - 1]
    return None


class PolicyRegistry:
    """Load only complete, integrity-checked checkpoints.

    Legacy agents (q_learning / sarsa / expected_sarsa and their ensembles) use the
    environment's native se-1.3 encoder and live in backend/data/checkpoints.
    ``expected_sarsa_guided`` is a separate se-2.1-guided policy pair named by
    experiments/omnistock_rl/active_checkpoint.json (see guided_registry.py).

    New training writes independent `${algorithm}_robot_1/2` tables. Shared legacy
    tables are rejected so cooperative two-robot simulation cannot silently reuse
    one policy for both robots.
    """
    def __init__(self, guided=None):
        self._cache = {}
        self.guided = guided or GuidedRegistry()
        self.last_loaded_meta = {}

    def guided_artifacts(self):
        return self.guided.artifacts()

    def unavailable_reason(self, name):
        if name == GUIDED_AGENT_ID:
            return self.guided.status()["reason"]
        if self.trained(name):
            return None
        return ("No valid se-1.3 checkpoint pair (encoder/layout/integrity check failed or not trained yet)"
                if not name.startswith("ensemble") else "Requires all three legacy se-1.3 checkpoint pairs")

    def path(self, name, robot_id=None):
        suffix = f"_{robot_id}" if robot_id else ""
        return os.path.join(CKPT, f"{name}{suffix}.npz")

    def _read_valid_meta(self, name, checkpoint, robot_id=None):
        meta_path = os.path.splitext(checkpoint)[0] + ".json"
        if not os.path.isfile(meta_path) or not os.path.isfile(checkpoint):
            return None
        try:
            with open(meta_path, "r", encoding="utf-8") as stream:
                meta = json.load(stream)
            if (meta.get("encoder") != ENCODER_VERSION or meta.get("encoder_version") != ENCODER_VERSION
                    or meta.get("schema_version") != 4
                    or meta.get("state_radices") != list(STATE_RADICES)
                    or meta.get("state_feature_order") != list(STATE_FEATURE_ORDER)
                    or meta.get("action_space_version") != "warehouse-actions-v1"
                    or meta.get("actions") != list(ACTIONS)
                    or meta.get("layout_id") != LAYOUT_ID
                    or meta.get("task_allocation") != TASK_ALLOCATION_ID
                    or meta.get("theoretical_state_space") != THEORETICAL_STATE_SPACE
                    or meta.get("algorithm") != name or not meta.get("sha256")
                    or meta.get("checkpoint_sha256") != meta.get("sha256")):
                return None
            if robot_id and (meta.get("robot_id") != robot_id or meta.get("independent_policy") is not True):
                return None
            digest = hashlib.sha256()
            with open(checkpoint, "rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            if digest.hexdigest() != meta["sha256"]:
                return None
            return meta
        except (OSError, ValueError, TypeError):
            return None

    def _paired_meta(self, name):
        robot_ids = ("robot_1", "robot_2")
        pairs = {rid: self._read_valid_meta(name, self.path(name, rid), rid) for rid in robot_ids}
        if any(meta is None for meta in pairs.values()):
            return None
        first = pairs[robot_ids[0]]
        pair_id = first.get("policy_pair_id")
        if not pair_id or any(meta.get("policy_pair_id") != pair_id for meta in pairs.values()):
            return None
        if any(meta.get("seed") != first.get("seed") or meta.get("episodes") != first.get("episodes")
               for meta in pairs.values()):
            return None
        return {
            **{key: value for key, value in first.items() if key not in ("sha256", "q_table_size", "robot_id")},
            "algorithm": name,
            "robot_ids": list(robot_ids),
            "q_table_size": sum(int(meta.get("q_table_size", 0)) for meta in pairs.values()),
            "q_table_size_by_robot": {rid: int(meta.get("q_table_size", 0)) for rid, meta in pairs.items()},
            "sha256_by_robot": {rid: meta.get("sha256") for rid, meta in pairs.items()},
            "independent_policy": True,
        }

    def trained(self, name):
        if name == GUIDED_AGENT_ID:
            return self.guided.status()["available"]
        if name.startswith("ensemble"):
            return all(self.trained(n) for n in ALGORITHMS)
        # Cooperative 2-robot mode must never silently reuse one shared Q-table.
        return self._paired_meta(name) is not None

    def meta(self, name):
        if name == GUIDED_AGENT_ID:
            return self.guided.status()["meta"]
        if name.startswith("ensemble"):
            return None
        return self._paired_meta(name)

    def get(self, name):
        if name == GUIDED_AGENT_ID:
            status = self.guided.status()
            if not status["available"]:
                raise LookupError(f"AGENT_NOT_TRAINED: {status['reason']}")
            policy, meta = self.guided.load()
            # Identity of the tables actually handed to the simulation (same load() call).
            self.last_loaded_meta[GUIDED_AGENT_ID] = meta
            return policy
        if not self.trained(name):
            raise LookupError("AGENT_NOT_TRAINED")
        if name.startswith("ensemble"):
            members = [self.get(n) for n in ALGORITHMS]
            strategy = "q_average" if name == "ensemble" else "majority_vote"
            return RobotPolicySet({
                rid: EnsembleAgent([member.policy_for(rid) if hasattr(member, "policy_for") else member
                                    for member in members], strategy)
                for rid in ("robot_1", "robot_2")
            })

        paired_meta = self._paired_meta(name)
        if paired_meta is None:
            raise LookupError("AGENT_NOT_TRAINED")
        paths = {rid: self.path(name, rid) for rid in ("robot_1", "robot_2")}
        stamp = tuple((rid, file_stamp(paths[rid]), file_stamp(os.path.splitext(paths[rid])[0] + ".json"))
                      for rid in paths)
        cache_key = f"{name}:paired"
        if cache_key not in self._cache or self._cache[cache_key][0] != stamp:
            policies = {rid: ALGORITHMS[name]().load(path) for rid, path in paths.items()}
            self._cache[cache_key] = (stamp, RobotPolicySet(policies))
        return self._cache[cache_key][1]


class SimulationService:
    def __init__(self):
        self.registry = PolicyRegistry()
        # The validated guided pair is the default; if it fails validation the
        # previous default stays and agents_view() reports the exact reason.
        default_agent = GUIDED_AGENT_ID if self.registry.trained(GUIDED_AGENT_ID) else "ensemble"
        self.advisor = None                # RouteAdvisor for guided observations
        self.config = {"agent": default_agent, "difficulty": "easy", "num_robots": 2, "speed": 4.0,
                       "online_learning": False, "adaptive_difficulty": False}
        self.status = "idle"              # idle | running | paused
        self.clients = set()
        self.events = deque(maxlen=60)
        self.report_store = ReportStore(os.path.join(ROOT, "data", "reports"))
        restored_reports = self.report_store.load_recent(30)
        self.episode_history = deque(reversed(restored_reports), maxlen=30)
        self.last_episode = restored_reports[0] if restored_reports else None
        self.episode = max((int(row.get("episode", 0)) for row in restored_reports), default=0)
        self.session = {"episodes": 0, "successes": 0, "rewards": [], "deliveries": 0, "robot_successes": 0, "robot_episodes": 0}
        self.recent = deque(maxlen=5)
        self.online_agent, self.online_updates = None, 0
        self.online_lineage = None
        self._pending_actions = {}
        self._needs_new_episode = False
        self.env = None
        self.agent = None
        self._task = None
        self._state_lock = asyncio.Lock()
        self._obs = {}
        self._episode_pause = 0
        self.recorder = None               # facts of the running episode (reporting.py)
        self.loaded_policy = None          # identity of the policy the running episode uses

    # ------------------------------------------------------------ state
    def agents_view(self):
        out = []
        for k, label in AGENT_LABELS.items():
            m = self.registry.meta(k) if not k.startswith("ensemble") else None
            trained = self.registry.trained(k)
            row = {"id": k, "label": label, "trained": trained,
                   "q_table_size": m and m.get("q_table_size"), "episodes": m and m.get("episodes"),
                   "encoder": GUIDED_ENCODER_LABEL if k == GUIDED_AGENT_ID else ENCODER_VERSION,
                   "online_learning_supported": k in ONLINE_ELIGIBLE,
                   "reason": None if trained else self.registry.unavailable_reason(k),
                   "required_num_robots": GUIDED_NUM_ROBOTS if k == GUIDED_AGENT_ID else None}
            if k == GUIDED_AGENT_ID and m:
                row["checkpoint"] = {key: m.get(key) for key in (
                    "checkpoint_id", "policy_pair_id", "algorithm", "encoder", "layout_id", "task_allocation",
                    "training_seed", "training_episodes", "alpha", "gamma", "q_table_size_by_robot",
                    "sha256_by_robot", "legacy_unpaired_metadata")}
            out.append(row)
        return out

    def session_view(self):
        s = self.session
        n = s["episodes"]
        return {"source": "live_session", "episodes": n,
                "success_rate": s["successes"] / n if n else None,
                "robot_success_rate": s["robot_successes"] / s["robot_episodes"] if s["robot_episodes"] else None,
                "avg_reward": float(np.mean(s["rewards"])) if s["rewards"] else None,
                "deliveries": s["deliveries"], "online_updates": self.online_updates,
                "loaded_policy": self.loaded_policy,
                "online_lineage": ({k: v for k, v in self.online_lineage.items() if k != "path"}
                                   if self.online_lineage else None)}

    def state_view(self):
        return {"status": self.status, "config": self.config, "episode": self.episode,
                "session": self.session_view(), "snapshot": self.env.snapshot() if self.env else None,
                "events": list(self.events)}

    # ------------------------------------------------------------ broadcast
    async def broadcast(self, msg):
        data = json.dumps(msg)
        dead = []
        for ws in self.clients:
            try:
                await ws.send_text(data)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.clients.discard(ws)

    def log(self, kind, message, robot_id=None):
        e = {"time": time.strftime("%H:%M:%S"), "type": kind, "message": message, "robot_id": robot_id}
        self.events.appendleft(e)
        return e

    # ------------------------------------------------------------ control
    async def configure(self, **kw):
        async with self._state_lock:
            updates = {k: v for k, v in kw.items() if v is not None and k in self.config}
            candidate = {**self.config, **updates}
            if candidate["agent"] not in AGENT_LABELS:
                raise ValueError("INVALID_AGENT")
            if candidate["difficulty"] not in LEVELS:
                raise ValueError("INVALID_DIFFICULTY")
            if isinstance(candidate["num_robots"], bool) or candidate["num_robots"] not in (1, 2):
                raise ValueError("INVALID_ROBOT_COUNT")
            try:
                speed = float(candidate["speed"])
            except (TypeError, ValueError):
                raise ValueError("INVALID_SPEED") from None
            if not np.isfinite(speed) or not 0.25 <= speed <= 20.0:
                raise ValueError("INVALID_SPEED")
            candidate["speed"] = speed
            if candidate["agent"] == GUIDED_AGENT_ID and candidate["num_robots"] != GUIDED_NUM_ROBOTS:
                # ft51b was trained and evaluated only as a cooperating two-robot pair.
                raise ValueError("GUIDED_REQUIRES_TWO_ROBOTS")
            if candidate["online_learning"] and candidate["agent"] not in ONLINE_ELIGIBLE:
                raise ValueError("ONLINE_REQUIRES_SINGLE_POLICY")
            policy_fields = ("agent", "online_learning", "difficulty", "num_robots")
            changed_policy = any(k in updates and updates[k] != self.config[k] for k in policy_fields)
            if changed_policy and self.status == "running":
                raise ValueError("PAUSE_BEFORE_POLICY_CHANGE")
            self.config.update(updates)
            if changed_policy:
                self._flush_online_child_safely()
                self.online_agent = None
                self.online_updates = 0
                self.online_lineage = None
                self._pending_actions = {}
                self._needs_new_episode = True
            return dict(self.config)

    def _policy(self):
        base = self.registry.get(self.config["agent"])
        if self.config["online_learning"]:
            if self.config["agent"] not in ONLINE_ELIGIBLE:
                raise ValueError("ONLINE_REQUIRES_SINGLE_POLICY")
            if self.online_agent is None:
                # Fork the selected algorithm, not a hard-coded Q-Learning agent.
                # This preserves Q-Learning / SARSA / Expected-SARSA update semantics.
                self.online_agent = copy.deepcopy(base)
                # A paired policy set has one Q-table per robot. Deepcopy already
                # isolates every member; do not create a misleading shared .Q.
                self.online_agent.epsilon = 0.02
                self.online_updates = 0
                meta_reader = getattr(self.registry, "meta", None)
                parent_meta = meta_reader(self.config["agent"]) if callable(meta_reader) else {}
                parent_meta = parent_meta or {}
                child_id = uuid.uuid4().hex[:16]
                child_dir = os.path.join(CKPT, "online_sessions")
                self.online_lineage = {
                    "child_id": child_id,
                    "parent_checkpoint": self.config["agent"],
                    "parent_sha256": parent_meta.get("sha256"),
                    "parent_sha256_by_robot": parent_meta.get("sha256_by_robot"),
                    "algorithm": self.online_agent.algorithm,
                    "created_at_utc": datetime.now(timezone.utc).isoformat(),
                    "episodes": 0,
                    "updates": 0,
                    "path": os.path.join(child_dir, f"{child_id}.npz"),
                }
            return self.online_agent
        return base

    def _loaded_policy_identity(self):
        agent_id = self.config["agent"]
        ident = {"agent": agent_id, "label": AGENT_LABELS.get(agent_id, agent_id),
                 "encoder": GUIDED_ENCODER_LABEL if agent_id == GUIDED_AGENT_ID else ENCODER_VERSION,
                 "online_child": bool(self.config["online_learning"])}
        if agent_id == GUIDED_AGENT_ID:
            meta = self.registry.last_loaded_meta.get(GUIDED_AGENT_ID) or {}
            ident.update({k: meta.get(k) for k in ("checkpoint_id", "policy_pair_id", "sha256_by_robot",
                                                    "training_seed", "training_episodes")})
            ident["online_child_id"] = (self.online_lineage or {}).get("child_id") if self.config["online_learning"] else None
        return ident

    def _new_episode(self):
        self.agent = self._policy()
        self.loaded_policy = self._loaded_policy_identity()
        if self.env is None or len(self.env.robot_ids) != self.config["num_robots"]:
            self.env = WarehouseEnv(self.config["num_robots"], self.config["difficulty"], shaping=True,
                                    task_allocation="cost_balanced")
            self.advisor = None
        native_obs = self.env.reset(difficulty=self.config["difficulty"])
        if self._guided():
            # se-2.1-guided policies must see se-2.1 state IDs, never the env's se-1.3 IDs.
            if self.advisor is None:
                self.advisor = ge.RouteAdvisor()
            self.advisor.reset()
            self._obs = {rid: ge.observe(self.env, rid, self.advisor)[0] for rid in self.env.active_ids()}
        else:
            self._obs = native_obs
        startup_events = list(self.env.tick_events)
        self._pending_actions = {}
        self._needs_new_episode = False
        self._episode_pause = 0
        self.episode += 1
        self.recorder = EpisodeRecorder(self.episode, self.config, self.env.snapshot(), startup_events)
        for event in startup_events:
            if event.get("type") != "episode_start":
                self.log(event["type"], event["message"], event.get("robot_id"))
        self.log("episode_start", f"Episode {self.episode} started: {AGENT_LABELS[self.config['agent']]}, "
                                  f"{self.config['difficulty']}, {self.config['num_robots']} robot(s)")

    def _guided(self):
        return self.config["agent"] == GUIDED_AGENT_ID

    def _next_observations(self, res):
        """Next state IDs in the selected policy's own encoding (None when terminal)."""
        if not self._guided():
            # Legacy se-1.3 agents keep using the environment's native observation.
            return {rid: r["obs"] for rid, r in res.items()}
        nxt = {}
        for rid, r in res.items():
            terminal = task_terminal(r["terminated"], r["truncated"])
            if terminal or self.env.robots[rid].status != "active":
                nxt[rid] = None
            else:
                nxt[rid] = ge.observe(self.env, rid, self.advisor)[0]
        return nxt

    async def start(self):
        async with self._state_lock:
            if self.status != "running":
                if self.env is None or self._needs_new_episode or self.env.done():
                    self._new_episode()
                self.status = "running"
                self._ensure_task()
            view = self.state_view()
        await self.broadcast({"type": "state", **view})
        return view

    async def pause(self):
        async with self._state_lock:
            self.status = "paused"
            view = self.state_view()
        await self.broadcast({"type": "state", **view})
        return view

    async def resume(self):
        if self.env is None:
            return await self.start()
        async with self._state_lock:
            if self._needs_new_episode:
                self._new_episode()
            self.status = "running"
            self._ensure_task()
            view = self.state_view()
        await self.broadcast({"type": "state", **view})
        return view

    async def reset(self):
        old_task = None
        async with self._state_lock:
            self.status = "idle"
            old_task, self._task = self._task, None
            if old_task is not None and old_task is not asyncio.current_task() and not old_task.done():
                old_task.cancel()
            self.env = None
            self.advisor = None
            self._flush_online_child_safely()
            self.session = {"episodes": 0, "successes": 0, "rewards": [], "deliveries": 0, "robot_successes": 0, "robot_episodes": 0}
            self.recent.clear()
            self.online_agent, self.online_updates = None, 0
            self._pending_actions = {}
            self._needs_new_episode = False
            self._episode_pause = 0
            self.agent = None
            self.recorder = None
            self.loaded_policy = None
            # Completed reports are persistent artifacts and survive simulation reset.
            self.log("reset", "Simulation reset")
            view = self.state_view()
        if old_task is not None and old_task is not asyncio.current_task():
            await asyncio.gather(old_task, return_exceptions=True)
        await self.broadcast({"type": "state", **view})
        return view

    async def single_step(self):
        async with self._state_lock:
            if self.env is None or self._needs_new_episode or self.env.done():
                self._new_episode()
            self.status = "paused"
            await self._tick_locked()
            view = self.state_view()
        await self.broadcast({"type": "state", **view})
        return view

    def _ensure_task(self):
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._run())

    async def _run(self):
        # Keep one worker alive across pause/resume. It exits only on reset/idle.
        while self.status != "idle":
            if self.status == "paused":
                await asyncio.sleep(0.05)
                continue
            if self.status != "running":
                await asyncio.sleep(0.05)
                continue
            try:
                if self._episode_pause > 0:
                    async with self._state_lock:
                        if self.status != "running":
                            continue
                        self._episode_pause -= 1
                        if self._episode_pause == 0:
                            self._new_episode()
                else:
                    await self._tick()
                await asyncio.sleep(1.0 / max(0.25, float(self.config["speed"])))
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                async with self._state_lock:
                    self.status = "paused"
                    event = self.log("runtime_error", f"Simulation paused after an internal error: {type(exc).__name__}: {exc}")
                    view = self.state_view()
                await self.broadcast({"type": "runtime_error", "event": event, **view})

    # ------------------------------------------------------------ one tick
    async def _tick(self):
        async with self._state_lock:
            if self.status != "running":
                return
            await self._tick_locked()

    async def _tick_locked(self):
        env, agent = self.env, self.agent
        online = agent is not None and agent is self.online_agent
        epsilon = 0.02 if online else 0.0
        uses_sarsa = online and agent.algorithm == "sarsa"

        # SARSA must execute the same next action it bootstraps from. Q-Learning
        # and Expected SARSA sample the next behavior action after the current update.
        acts = {}
        for rid in env.active_ids():
            pending = self._pending_actions.pop(rid, None) if uses_sarsa else None
            policy = agent.policy_for(rid) if hasattr(agent, "policy_for") else agent
            acts[rid] = pending if pending is not None else policy.act(self._obs[rid], env.valid_actions(rid), epsilon)

        res = env.step(acts)
        next_obs = self._next_observations(res)
        shared_team_signal = (sum(float(row["reward"]) for row in res.values()) / max(1, len(res)))
        next_actions = {}
        next_masks = {}
        bootstrap_values = {}
        for rid, r in res.items():
            terminal = task_terminal(r["terminated"], r["truncated"])
            mask2 = env.valid_actions(rid) if not terminal else None
            next_masks[rid] = mask2
            policy = agent.policy_for(rid) if hasattr(agent, "policy_for") else agent
            if uses_sarsa and mask2 is not None and next_obs[rid] is not None:
                next_actions[rid] = policy.act(next_obs[rid], mask2, epsilon)
        if online:
            for rid, r in res.items():
                # Terminal is computed per robot (a stale loop variable used to leak here).
                if task_terminal(r["terminated"], r["truncated"]) or next_obs[rid] is None:
                    bootstrap_values[rid] = 0.0
                else:
                    policy = agent.policy_for(rid) if hasattr(agent, "policy_for") else agent
                    bootstrap_values[rid] = policy.bootstrap(next_obs[rid], next_masks[rid], next_actions.get(rid))

        # All next actions and target values are captured against the same
        # pre-update Q table before applying either robot's online update.
        for rid, r in res.items():
            mask2 = next_masks[rid]
            a2 = next_actions.get(rid)
            if online:
                policy = agent.policy_for(rid) if hasattr(agent, "policy_for") else agent
                online_reward = float(r["reward"]) + float(r["shaping"]) + 0.20 * shared_team_signal
                policy.update(self._obs[rid], acts[rid], online_reward,
                              next_obs[rid], task_terminal(r["terminated"], r["truncated"]) or next_obs[rid] is None,
                              mask2, a2, bootstrap_values[rid])
                self.online_updates += 1
                if self.online_lineage is not None:
                    self.online_lineage["updates"] = self.online_updates
                    if self.online_updates % 250 == 0:
                        self._flush_online_child_safely()
            if next_obs[rid] is not None:
                self._obs[rid] = next_obs[rid]
        if uses_sarsa:
            self._pending_actions = {rid: action for rid, action in next_actions.items()
                                     if not res[rid]["truncated"]}
        elif online:
            self._pending_actions = {}
        new_events = [self.log(e["type"], e["message"], e.get("robot_id")) for e in env.tick_events]
        snap = env.snapshot()
        named = {k: ACTIONS[v] for k, v in acts.items()}
        if self.recorder is not None:
            self.recorder.observe(snap, named, new_events)
        await self.broadcast({"type": "tick", "episode": self.episode, "snapshot": snap,
                              "actions": named, "events": new_events,
                              "session": self.session_view()})
        if env.done():
            await self._end_episode()

    def _persist_online_child(self):
        """Persist an online child with explicit parent/checkpoint lineage.

        The frozen source checkpoint is never overwritten. The child is written to
        data/checkpoints/online_sessions and can be audited or resumed separately.
        """
        if self.online_agent is None or not self.online_lineage:
            return None
        path = self.online_lineage["path"]
        os.makedirs(os.path.dirname(path), exist_ok=True)
        metadata = {
            "lineage_type": "online_child",
            "child_id": self.online_lineage["child_id"],
            "parent_checkpoint": self.online_lineage["parent_checkpoint"],
            "parent_sha256": self.online_lineage["parent_sha256"],
            "parent_sha256_by_robot": self.online_lineage.get("parent_sha256_by_robot"),
            "policy_pair_id": self.online_lineage["child_id"],
            "online_updates": int(self.online_updates),
            "online_episodes": int(self.online_lineage["episodes"]),
            "created_at_utc": self.online_lineage["created_at_utc"],
            "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        if hasattr(self.online_agent, "policies"):
            saved = {}
            base, ext = os.path.splitext(path)
            for robot_id, policy in self.online_agent.policies.items():
                child_path = f"{base}_{robot_id}{ext or '.npz'}"
                saved[robot_id] = policy.save(child_path, {**metadata, "robot_id": robot_id,
                                                            "independent_policy": True})
            self.online_lineage["last_saved_paths"] = [f"{base}_{rid}{ext or '.npz'}" for rid in self.online_agent.policies]
        else:
            saved = self.online_agent.save(path, metadata)
        self.online_lineage["last_saved_at_utc"] = metadata["saved_at_utc"]
        return saved if isinstance(saved, dict) else path

    def _flush_online_child_safely(self):
        try:
            return self._persist_online_child()
        except Exception as exc:
            self.log("online_checkpoint_error", f"Online child checkpoint could not be saved: {type(exc).__name__}: {exc}")
            return None

    async def _end_episode(self):
        env = self.env
        robots = list(env.robots.values())
        success = all(r.status == "finished" for r in robots)
        s = self.session
        s["episodes"] += 1
        s["successes"] += success
        s["robot_successes"] += sum(r.status == "finished" for r in robots)
        s["robot_episodes"] += len(robots)
        team = sum(r.total_reward for r in robots)
        s["rewards"].append(team)
        s["deliveries"] += sum(r.deliveries for r in robots)
        self.recent.append(success)
        if self.online_agent is not None and self.online_lineage is not None:
            self.online_lineage["episodes"] += 1
            self.online_lineage["updates"] = self.online_updates
            self._flush_online_child_safely()
        if self.recorder is not None:
            report = self.recorder.finish(env, env.snapshot(), success)
            report["policy"] = self.loaded_policy
            try:
                self.last_episode = self.report_store.persist(report)
            except Exception as exc:
                # Keep the report visible in memory and make the persistence fault explicit.
                report["persisted"] = False
                report["persistence_error"] = f"{type(exc).__name__}: {exc}"
                self.last_episode = report
                self.log("report_persistence_error", f"Episode report could not be persisted: {type(exc).__name__}: {exc}")
            self.episode_history.append(self.last_episode)
            self.recorder = None
        outcome = ", ".join(f"Robot 0{r.id[-1]}: {r.status}" for r in robots)
        evs = [self.log("episode_end", f"Episode {self.episode} {'SUCCESS' if success else 'ended'} ({outcome}), team reward {team:.1f}")]
        if self.config["adaptive_difficulty"]:
            next_level = adaptive_difficulty_transition(self.config["difficulty"], self.recent, window=5)
            if next_level is not None:
                rate = float(np.mean(self.recent))
                self.config["difficulty"] = next_level
                self.recent.clear()
                evs.append(self.log("difficulty_changed", f"Adaptive env: success {rate:.0%}, next episode is {next_level}"))
        await self.broadcast({"type": "episode_end", "episode": self.episode, "success": success, "team_reward": team,
                              "report_ready": self.last_episode is not None,
                              "events": evs, "session": self.session_view(), "config": self.config})
        self._episode_pause = 3 if self.status == "running" else 0
