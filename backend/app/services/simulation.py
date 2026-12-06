"""
Live simulation runner (ARCHITECTURE §7.2). The only place outside training that calls env.step.

Every action comes from a trained checkpoint (or the Ensemble of them). Nothing is scripted:
if no checkpoint exists, the agent cannot be started (AGENT_NOT_TRAINED).

Bonus hooks used live:
  * Online RL (Bonus 3): a forked copy of the selected policy keeps learning from each transition
    (Q-learning update) while the frozen checkpoint stays untouched.
  * Adaptive environment (Bonus 4): after each episode the difficulty for the NEXT episode is raised
    or lowered from the recent success rate. Difficulty never changes mid-episode or changes the layout.
"""
import asyncio
import copy
import json
import os
import time
from collections import deque

import numpy as np

from app.algorithms.agents import ALGORITHMS, EnsembleAgent, QLearning
from app.environment.env import WarehouseEnv, ACTIONS
from app.services.reporting import EpisodeRecorder

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CKPT = os.path.join(ROOT, "data", "checkpoints")
LEVELS = ["easy", "medium", "hard"]
AGENT_LABELS = {"q_learning": "Q-Learning", "sarsa": "SARSA", "expected_sarsa": "Expected SARSA",
                "ensemble": "Ensemble (Q-Averaging)", "ensemble_vote": "Ensemble (Majority Vote)"}


class PolicyRegistry:
    def __init__(self):
        self._cache = {}

    def path(self, name):
        return os.path.join(CKPT, f"{name}.npz")

    def trained(self, name):
        if name.startswith("ensemble"):
            return all(os.path.exists(self.path(n)) for n in ALGORITHMS)
        return os.path.exists(self.path(name))

    def meta(self, name):
        p = os.path.join(CKPT, f"{name}.json")
        return json.load(open(p)) if os.path.exists(p) else None

    def get(self, name):
        if not self.trained(name):
            raise LookupError("AGENT_NOT_TRAINED")
        if name.startswith("ensemble"):
            members = [self.get(n) for n in ALGORITHMS]
            return EnsembleAgent(members, "q_average" if name == "ensemble" else "majority_vote")
        mtime = os.path.getmtime(self.path(name))
        if name not in self._cache or self._cache[name][0] != mtime:
            self._cache[name] = (mtime, ALGORITHMS[name]().load(self.path(name)))
        return self._cache[name][1]


class SimulationService:
    def __init__(self):
        self.registry = PolicyRegistry()
        self.config = {"agent": "ensemble", "difficulty": "easy", "num_robots": 2, "speed": 4.0,
                       "online_learning": False, "adaptive_difficulty": False}
        self.status = "idle"              # idle | running | paused
        self.clients = set()
        self.events = deque(maxlen=60)
        self.episode = 0
        self.session = {"episodes": 0, "successes": 0, "rewards": [], "deliveries": 0, "robot_successes": 0, "robot_episodes": 0}
        self.recent = deque(maxlen=5)
        self.online_agent, self.online_updates = None, 0
        self.env = None
        self.agent = None
        self._task = None
        self._obs = {}
        self._episode_pause = 0
        self.recorder = None               # facts of the running episode (reporting.py)
        self.last_episode = None           # summary of the last finished episode
        self.episode_history = deque(maxlen=30)

    # ------------------------------------------------------------ state
    def agents_view(self):
        out = []
        for k, label in AGENT_LABELS.items():
            m = self.registry.meta(k) if not k.startswith("ensemble") else None
            out.append({"id": k, "label": label, "trained": self.registry.trained(k),
                        "q_table_size": m and m.get("q_table_size"), "episodes": m and m.get("episodes"),
                        "reason": None if self.registry.trained(k) else "No checkpoint yet: run training first"})
        return out

    def session_view(self):
        s = self.session
        n = s["episodes"]
        return {"source": "live_session", "episodes": n,
                "success_rate": s["successes"] / n if n else None,
                "robot_success_rate": s["robot_successes"] / s["robot_episodes"] if s["robot_episodes"] else None,
                "avg_reward": float(np.mean(s["rewards"])) if s["rewards"] else None,
                "deliveries": s["deliveries"], "online_updates": self.online_updates}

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
    def configure(self, **kw):
        for k, v in kw.items():
            if v is not None and k in self.config:
                self.config[k] = v
        if "online_learning" in kw and kw["online_learning"] is not None:
            self.online_agent = None
        return self.config

    def _policy(self):
        base = self.registry.get(self.config["agent"])
        if self.config["online_learning"]:
            if self.config["agent"] not in ALGORITHMS:
                raise ValueError("ONLINE_REQUIRES_SINGLE_POLICY")
            if self.online_agent is None:
                self.online_agent = QLearning(alpha=0.1, gamma=0.99, epsilon=0.02)
                self.online_agent.Q = copy.deepcopy(base.Q)      # fork; the frozen checkpoint is never modified
                self.online_updates = 0
            return self.online_agent
        return base

    def _new_episode(self):
        self.agent = self._policy()
        if self.env is None or len(self.env.robot_ids) != self.config["num_robots"]:
            self.env = WarehouseEnv(self.config["num_robots"], self.config["difficulty"], shaping=True)
        self._obs = self.env.reset(difficulty=self.config["difficulty"])
        self.episode += 1
        self.recorder = EpisodeRecorder(self.episode, self.config, self.env.snapshot())
        self.log("episode_start", f"Episode {self.episode} started: {AGENT_LABELS[self.config['agent']]}, "
                                  f"{self.config['difficulty']}, {self.config['num_robots']} robot(s)")

    async def start(self):
        self._new_episode()
        self.status = "running"
        self._ensure_task()
        await self.broadcast({"type": "state", **self.state_view()})

    async def pause(self):
        self.status = "paused"
        await self.broadcast({"type": "state", **self.state_view()})

    async def resume(self):
        if self.env is None:
            return await self.start()
        self.status = "running"
        self._ensure_task()
        await self.broadcast({"type": "state", **self.state_view()})

    async def reset(self):
        self.status = "idle"
        self.env, self.episode = None, 0
        self.session = {"episodes": 0, "successes": 0, "rewards": [], "deliveries": 0, "robot_successes": 0, "robot_episodes": 0}
        self.recent.clear()
        self.online_agent, self.online_updates = None, 0
        self.recorder, self.last_episode = None, None
        self.episode_history.clear()
        self.log("reset", "Simulation reset")
        await self.broadcast({"type": "state", **self.state_view()})

    async def single_step(self):
        if self.env is None or self.env.done():
            self._new_episode()
        self.status = "paused"
        await self._tick()

    def _ensure_task(self):
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._run())

    async def _run(self):
        while self.status == "running":
            if self._episode_pause > 0:
                self._episode_pause -= 1
                if self._episode_pause == 0:
                    self._new_episode()
            else:
                await self._tick()
            await asyncio.sleep(1.0 / max(0.25, float(self.config["speed"])))

    # ------------------------------------------------------------ one tick
    async def _tick(self):
        env, agent = self.env, self.agent
        acts = {rid: agent.act(self._obs[rid], env.valid_actions(rid), 0.02 if agent is self.online_agent else 0.0)
                for rid in env.active_ids()}
        res = env.step(acts)
        for rid, r in res.items():
            if agent is self.online_agent:
                mask2 = env.valid_actions(rid) if not r["terminated"] else None
                agent.update(self._obs[rid], acts[rid], r["reward"] + r["shaping"], r["obs"], r["terminated"], mask2)
                self.online_updates += 1
            self._obs[rid] = r["obs"]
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
        if self.recorder is not None:
            self.last_episode = self.recorder.finish(env, env.snapshot(), success)
            self.episode_history.append(self.last_episode)
            self.recorder = None
        outcome = ", ".join(f"Robot 0{r.id[-1]}: {r.status}" for r in robots)
        evs = [self.log("episode_end", f"Episode {self.episode} {'SUCCESS' if success else 'ended'} ({outcome}), team reward {team:.1f}")]
        if self.config["adaptive_difficulty"] and len(self.recent) >= 3:
            rate = float(np.mean(self.recent))
            i = LEVELS.index(self.config["difficulty"])
            if rate >= 0.8 and i < 2:
                self.config["difficulty"] = LEVELS[i + 1]; self.recent.clear()
                evs.append(self.log("difficulty_changed", f"Adaptive env: success {rate:.0%}, next episode is {LEVELS[i + 1]}"))
            elif rate <= 0.3 and i > 0:
                self.config["difficulty"] = LEVELS[i - 1]; self.recent.clear()
                evs.append(self.log("difficulty_changed", f"Adaptive env: success {rate:.0%}, next episode is {LEVELS[i - 1]}"))
        await self.broadcast({"type": "episode_end", "episode": self.episode, "success": success, "team_reward": team,
                              "report_ready": self.last_episode is not None,
                              "events": evs, "session": self.session_view(), "config": self.config})
        self._episode_pause = 3 if self.status == "running" else 0
