"""HierarchicalPolicySet: SMDP manager (option choice) + per-option tabular workers.

Manager (per robot), SMDP Q-learning over the hrl-mgr-v1 abstract state:
    option o started in s at t, lasts tau primitive steps, ends in s'
    R      = sum_{k<tau} gamma_m^k * r^M_{t+k}
    target = R + gamma_m^tau * max_{o' in I(s')} Q_M(s', o')     (R alone if the episode ended)
    Q_M(s, o) += alpha_m * (target - Q_M(s, o))
    r^M_t  = r_env(own) + shaping(own) + TEAM_SHARE * sum r_env(teammates)

Worker (per robot, one table per option), one-step Q-learning over hrl-wkr-v1:
    target = r_w + gamma_w * max_{a' valid} Q_o(s'_w, a')      (r_w alone when the option or episode ends)
    r_w is defined in options.options_definition()["worker_reward"].
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone

import numpy as np

from app.environment.env import ACTIONS, CHARGE, DELIVER, N_ACTIONS, PICKUP
from app.environment.layout import LAYOUT_ID
from . import options as op

SCHEMA_VERSION = "hrl-ckpt-v1"
ALGORITHM = "hierarchical_smdp"
ALL_ROBOT_IDS = ("robot_1", "robot_2")
DEFAULT_HYPER = dict(alpha_manager=0.1, gamma_manager=0.99, alpha_worker=0.1, gamma_worker=0.95,
                     team_share=0.25, q_init=0.0)
IDENTITY_FIELDS = ("schema_version", "algorithm", "encoder", "options_version", "robot_ids",
                   "policy_pair_id", "training_seed", "training_episodes")


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class TabularQ:
    """Sparse tabular Q: state id -> float32[n_actions]."""

    def __init__(self, n_actions, q_init=0.0):
        self.n = n_actions
        self.q_init = q_init
        self.Q = {}

    def row(self, s):
        r = self.Q.get(s)
        if r is None:
            r = self.Q[s] = np.full(self.n, self.q_init, dtype=np.float32)
        return r

    def best_value(self, s, mask):
        valid = np.flatnonzero(mask)
        q = self.Q.get(s)
        if q is None:
            return float(self.q_init)
        return float(q[valid].max())

    def act(self, s, mask, eps, rng):
        valid = np.flatnonzero(mask)
        if eps > 0 and rng.random() < eps:
            return int(rng.choice(valid))
        q = self.Q.get(s)
        if q is None:
            return int(rng.choice(valid))
        qv = q[valid]
        best = valid[np.abs(qv - qv.max()) < 1e-9]
        return int(best[0]) if len(best) == 1 else int(rng.choice(best))

    def update(self, s, a, target, alpha):
        q = self.row(s)
        q[a] += alpha * (target - q[a])

    def to_arrays(self):
        keys = np.fromiter(self.Q.keys(), dtype=np.int64, count=len(self.Q))
        vals = np.stack(list(self.Q.values())) if self.Q else np.zeros((0, self.n), np.float32)
        return keys, vals

    @classmethod
    def from_arrays(cls, keys, vals, n_actions, state_space, q_init=0.0):
        if vals.ndim != 2 or vals.shape[1] != n_actions or len(keys) != len(vals):
            raise ValueError(f"Q-table shape {vals.shape} does not match {n_actions} actions")
        if len(keys) and (keys.min() < 0 or keys.max() >= state_space):
            raise ValueError("Q-table state id outside encoder state space")
        t = cls(n_actions, q_init)
        t.Q = {int(k): v.astype(np.float32).copy() for k, v in zip(keys, vals)}
        return t


class HierarchicalPolicySet:
    algorithm = ALGORITHM
    encoder = op.ENCODER_ID
    options_version = op.OPTIONS_VERSION

    def __init__(self, robot_ids=("robot_1",), seed=0, hyper=None):
        robot_ids = list(robot_ids)
        if not robot_ids or any(r not in ALL_ROBOT_IDS for r in robot_ids):
            raise ValueError(f"robot_ids must be a non-empty subset of {ALL_ROBOT_IDS}")
        self.robot_ids = robot_ids
        self.seed = int(seed)
        self.hyper = dict(DEFAULT_HYPER, **(hyper or {}))
        self.managers = {rid: TabularQ(op.N_OPTIONS, self.hyper["q_init"]) for rid in robot_ids}
        self.workers = {rid: {o: TabularQ(N_ACTIONS, self.hyper["q_init"]) for o in range(op.N_OPTIONS)}
                        for rid in robot_ids}
        self.manager_updates = Counter()
        self.worker_updates = Counter()
        self.options_started = Counter()
        self.advisor = op.OptionRouteAdvisor()
        self.meta = {}
        self._new_runtime()

    # ------------------------------------------------------------------ runtime
    def _new_runtime(self):
        self.rt = {rid: op.OptionRuntime() for rid in self.robot_ids}
        self.last_termination = {rid: None for rid in self.robot_ids}
        self.last_manager_state = {rid: -1 for rid in self.robot_ids}
        self.rngs = {rid: np.random.default_rng([self.seed, i]) for i, rid in enumerate(self.robot_ids)}
        self.episode_stats = {rid: {"option_counts": Counter(), "durations": defaultdict(list),
                                    "terminations": Counter()} for rid in self.robot_ids}
        self._pending_worker = {}

    def reset_episode(self, env):
        if list(env.robot_ids) != self.robot_ids:
            raise ValueError(f"env robots {env.robot_ids} != policy robots {self.robot_ids}")
        self.advisor.reset()
        self._new_runtime()
        es = int(env.episode_seed or 0)
        self.rngs = {rid: np.random.default_rng([self.seed, es, i]) for i, rid in enumerate(self.robot_ids)}

    def _goals_services(self, env, masks):
        goals, services = {}, {}
        for rid in env.active_ids():
            rt = self.rt[rid]
            if rt.option is None or rt.ended:
                goals[rid], services[rid] = env.robots[rid].pos, None
                continue
            goals[rid] = rt.subgoal
            services[rid] = op.service_action(env, rid, rt, masks[rid])
        return goals, services

    def _start_option(self, env, rid, eps):
        rng = self.rngs[rid]
        s = op.manager_state(env, rid)
        init = op.initiation(env, rid)
        o = self.managers[rid].act(s, init, eps, rng)
        rt = op.OptionRuntime(option=o, start_state=s, ended=False,
                              start_charge_advised=op.charge_advised(env, env.robots[rid]))
        if o == op.GO_TO_TASK_STATION:
            rt.subgoal = env.target_cell(env.robots[rid])
        elif o == op.GO_CHARGE:
            rt.subgoal = op.charge_subgoal(env, rid)
        else:
            rt.subgoal, rt.hold = op.yield_subgoal(env, rid, self.advisor)
        self.rt[rid] = rt
        self.last_manager_state[rid] = s
        self.options_started[rid] += 1
        self.episode_stats[rid]["option_counts"][op.OPTION_NAMES[o]] += 1

    def act_all(self, env, eps=0.0, worker_eps=None):
        worker_eps = eps if worker_eps is None else worker_eps
        active = env.active_ids()
        masks = {rid: env.valid_actions(rid) for rid in active}
        for rid in active:
            rt = self.rt[rid]
            if rt.option is not None and not rt.ended and rt.pre.get("step") is not None \
                    and rt.pre.get("observed_step") != env.step_count and rt.pre.get("step") != env.step_count:
                # observe_transition was skipped by the caller: evaluate beta_o without learning.
                reason = op.termination_reason(env, rid, rt, None, masks[rid])
                if reason:
                    self._end_option(rid, reason)
            if self.rt[rid].option is None or self.rt[rid].ended:
                self._start_option(env, rid, eps)
            else:
                self.rt[rid].subgoal = op.current_subgoal(env, rid, self.rt[rid])
        goals, services = self._goals_services(env, masks)
        advice = self.advisor.advise(env, goals, services)
        actions = {}
        for rid in active:
            rt = self.rt[rid]
            robot = env.robots[rid]
            sw = op.worker_state(env, rid, advice[rid], masks[rid], rt.stall, rt.subgoal)
            a = self.workers[rid][rt.option].act(sw, masks[rid], worker_eps, self.rngs[rid])
            actions[rid] = a
            rt.pre = {"step": env.step_count, "worker_state": sw, "valid": bool(masks[rid][a]),
                      "dist": op.subgoal_distance(env, rid, rt.subgoal), "carrying": robot.carrying,
                      "deliveries": robot.deliveries, "battery": robot.battery, "pos": robot.pos,
                      "subgoal": rt.subgoal}
        return actions

    def _end_option(self, rid, reason):
        rt = self.rt[rid]
        rt.ended = True
        self.last_termination[rid] = reason
        st = self.episode_stats[rid]
        st["durations"][op.OPTION_NAMES[rt.option]].append(rt.tau)
        st["terminations"][f"{op.OPTION_NAMES[rt.option]}:{reason.split(':')[0]}"] += 1

    @staticmethod
    def smdp_target(R, discount, next_best, terminal):
        """SMDP target: R if terminal else R + gamma^tau * max_{o' in I(s')} Q(s', o')."""
        return float(R) if terminal else float(R) + float(discount) * float(next_best)

    def _manager_update(self, rid, s_next, init_next, terminal):
        rt = self.rt[rid]
        mgr = self.managers[rid]
        target = self.smdp_target(rt.R, rt.discount,
                                  0.0 if terminal else mgr.best_value(s_next, init_next), terminal)
        mgr.update(rt.start_state, rt.option, target, self.hyper["alpha_manager"])
        self.manager_updates[rid] += 1
        return target

    def observe_transition(self, env, actions, step_result, learn=True):
        h = self.hyper
        ended_now = {}
        for rid in actions:
            rt = self.rt[rid]
            if rt.option is None or rt.ended:
                continue
            row = step_result[rid]
            robot = env.robots[rid]
            pre = rt.pre
            r_env = float(row["reward"])
            team = sum(float(step_result[o]["reward"]) for o in step_result if o != rid)
            r_m = r_env + float(row.get("shaping", 0.0)) + h["team_share"] * team
            rt.R += rt.discount * r_m
            rt.discount *= h["gamma_manager"]
            rt.tau += 1
            a = int(actions[rid])
            did = None
            if a == PICKUP and robot.carrying and not pre["carrying"]:
                did = PICKUP
            elif a == DELIVER and robot.deliveries > pre["deliveries"]:
                did = DELIVER
            elif a == CHARGE and pre["valid"] and robot.battery > pre["battery"]:
                did = CHARGE
            if did == CHARGE and pre["subgoal"] is not None and robot.pos == pre["subgoal"]:
                rt.charged_once = True
            done = bool(row["terminated"] or row["truncated"]) or robot.status != "active"
            if done:
                reason = f"episode_end:{row.get('outcome') or robot.status}"
                d_after = pre["dist"]
                mask_after = None
            else:
                mask_after = env.valid_actions(rid)
                d_after = op.subgoal_distance(env, rid, pre["subgoal"])
                # Stall = ticks since the best (minimum) subgoal distance of this option improved.
                # Back-and-forth "dancing" therefore does not reset it; waiting ON the subgoal
                # charger (e.g. during an outage) is not a stall.
                if rt.best_goal != pre["subgoal"] or rt.best_dist is None:
                    rt.best_goal, rt.best_dist = pre["subgoal"], pre["dist"]
                if did is not None or d_after < rt.best_dist:
                    rt.stall = 0
                    rt.best_dist = min(rt.best_dist, d_after)
                elif not (rt.option == op.GO_CHARGE and d_after == 0):
                    rt.stall += 1
                reason = op.termination_reason(env, rid, rt, did, mask_after)
                if reason is None and rt.option == op.GO_TO_TASK_STATION and did is None \
                        and robot.package is not None and robot.carrying != pre["carrying"]:
                    reason = "subgoal_reached"
            # ---- worker reward
            hold = rt.option == op.YIELD and rt.hold
            r_w = 0.0 if hold else op.PROGRESS_SCALE * (pre["dist"] - d_after)
            if did == CHARGE and rt.option == op.GO_CHARGE and robot.pos == pre["subgoal"]:
                r_w += op.CHARGE_TICK_BONUS
            if reason in op.SUCCESS_TERMINATIONS or (reason or "").startswith("episode_end:success"):
                r_w += op.COMPLETION_BONUS[rt.option]
            if reason in op.FAILED_TERMINATIONS:
                r_w += op.FAILED_TERMINATION_PENALTY
            if robot.status == "crashed":
                r_w += op.COLLISION_PENALTY
            if not pre["valid"]:
                r_w += op.INVALID_PENALTY
            r_w -= op.ENERGY_COST * max(0.0, pre["battery"] - robot.battery)
            r_w += op.EXTRINSIC_SHARE * r_env
            if learn:
                worker = self.workers[rid][rt.option]
                if reason is None:
                    ended_now[rid] = None
                    self._pending_worker[rid] = (rt.option, pre["worker_state"], a, r_w, mask_after)
                else:
                    worker.update(pre["worker_state"], a, r_w, h["alpha_worker"])
                    self.worker_updates[rid] += 1
            if reason is not None:
                if learn:
                    if done:
                        self._manager_update(rid, None, None, True)
                    else:
                        self._manager_update(rid, op.manager_state(env, rid), op.initiation(env, rid), False)
                self._end_option(rid, reason)
            rt.pre["observed_step"] = env.step_count
        # Non-terminal worker updates need s'_w = advice toward the same subgoal on the new state.
        if self._pending_worker:
            active = env.active_ids()
            masks = {rid: env.valid_actions(rid) for rid in active}
            goals, services = self._goals_services(env, masks)
            advice = self.advisor.advise(env, goals, services)
            for rid, (o, sw, a, r_w, mask2) in self._pending_worker.items():
                rt = self.rt[rid]
                s2 = op.worker_state(env, rid, advice[rid], masks[rid], rt.stall, goals[rid])
                worker = self.workers[rid][o]
                worker.update(sw, a, r_w + h["gamma_worker"] * worker.best_value(s2, masks[rid]),
                              h["alpha_worker"])
                self.worker_updates[rid] += 1
            self._pending_worker = {}

    def telemetry(self):
        out = {}
        for rid in self.robot_ids:
            rt = self.rt[rid]
            out[rid] = {"option": op.OPTION_NAMES[rt.option] if rt.option is not None else "NONE",
                        "option_step": int(rt.tau), "manager_state": int(self.last_manager_state[rid]),
                        "last_termination": self.last_termination[rid],
                        "options_started": int(self.options_started[rid]),
                        "manager_updates": int(self.manager_updates[rid]),
                        "worker_updates": int(self.worker_updates[rid])}
        return out

    # ------------------------------------------------------------------ persistence
    def clone(self):
        child = HierarchicalPolicySet(self.robot_ids, self.seed, copy.deepcopy(self.hyper))
        child.managers = copy.deepcopy(self.managers)
        child.workers = copy.deepcopy(self.workers)
        child.manager_updates = Counter(self.manager_updates)
        child.worker_updates = Counter(self.worker_updates)
        child.options_started = Counter(self.options_started)
        child.meta = copy.deepcopy(self.meta)
        return child

    def _artifact_names(self):
        names = [f"manager_{rid}.npz" for rid in self.robot_ids]
        names += [f"worker_{rid}_{name}.npz" for rid in self.robot_ids for name in op.OPTION_NAMES]
        return names + ["options.json"]

    def save(self, directory, meta=None):
        os.makedirs(directory, exist_ok=True)
        artifacts = {}

        def put_q(name, table):
            keys, vals = table.to_arrays()
            path = os.path.join(directory, name)
            tmp = path + ".tmp.npz"
            np.savez_compressed(tmp, keys=keys, values=vals)
            os.replace(tmp, path)
            artifacts[name] = _sha256(path)

        for rid in self.robot_ids:
            put_q(f"manager_{rid}.npz", self.managers[rid])
            for o, name in enumerate(op.OPTION_NAMES):
                put_q(f"worker_{rid}_{name}.npz", self.workers[rid][o])
        opath = os.path.join(directory, "options.json")
        with open(opath, "w", encoding="utf-8") as f:
            json.dump(op.options_definition(), f, indent=2, sort_keys=True)
        artifacts["options.json"] = _sha256(opath)
        meta = dict(meta or {})
        payload = {
            **meta,
            "schema_version": SCHEMA_VERSION,
            "algorithm": ALGORITHM,
            "encoder": op.ENCODER_ID,
            "manager_encoder": {"version": op.MANAGER_ENCODER_VERSION, "feature_order": op.MANAGER_FEATURE_ORDER,
                                "radices": op.MANAGER_RADICES, "state_space": op.MANAGER_STATE_SPACE},
            "worker_encoder": {"version": op.WORKER_ENCODER_VERSION, "feature_order": op.WORKER_FEATURE_ORDER,
                               "radices": op.WORKER_RADICES, "state_space": op.WORKER_STATE_SPACE},
            "options_version": op.OPTIONS_VERSION,
            "option_names": op.OPTION_NAMES,
            "actions": list(ACTIONS),
            "layout_id": LAYOUT_ID,
            "robot_ids": list(self.robot_ids),
            "policy_pair_id": meta.get("policy_pair_id") or uuid.uuid4().hex,
            "training_seed": meta.get("training_seed", self.seed),
            "training_episodes": meta.get("training_episodes"),
            "hyperparameters": dict(self.hyper),
            "manager_updates": dict(self.manager_updates),
            "worker_updates": dict(self.worker_updates),
            "q_table_sizes": {rid: {"manager": len(self.managers[rid].Q),
                                    **{n: len(self.workers[rid][o].Q) for o, n in enumerate(op.OPTION_NAMES)}}
                              for rid in self.robot_ids},
            "created_at": datetime.now(timezone.utc).isoformat(),
            "sha256_by_artifact": artifacts,
        }
        mpath = os.path.join(directory, "metadata.json")
        with open(mpath + ".tmp", "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        os.replace(mpath + ".tmp", mpath)
        self.meta = payload
        return payload

    @classmethod
    def load(cls, directory):
        mpath = os.path.join(directory, "metadata.json")
        if not os.path.isfile(mpath):
            raise ValueError(f"metadata.json missing in {directory}")
        try:
            with open(mpath, encoding="utf-8") as f:
                meta = json.load(f)
        except json.JSONDecodeError as exc:
            raise ValueError(f"metadata.json unreadable: {exc}") from exc
        checks = {"schema_version": SCHEMA_VERSION, "algorithm": ALGORITHM, "encoder": op.ENCODER_ID,
                  "options_version": op.OPTIONS_VERSION, "option_names": op.OPTION_NAMES, "actions": list(ACTIONS),
                  "layout_id": LAYOUT_ID}
        for k, v in checks.items():
            if meta.get(k) != v:
                raise ValueError(f"checkpoint {k}={meta.get(k)!r} does not match expected {v!r}")
        if meta.get("manager_encoder", {}).get("radices") != op.MANAGER_RADICES or \
                meta.get("worker_encoder", {}).get("radices") != op.WORKER_RADICES:
            raise ValueError("checkpoint encoder radices do not match this code")
        robot_ids = meta.get("robot_ids")
        if not isinstance(robot_ids, list) or not robot_ids or any(r not in ALL_ROBOT_IDS for r in robot_ids):
            raise ValueError(f"invalid robot_ids {robot_ids!r}")
        pol = cls(robot_ids, meta.get("training_seed", 0), meta.get("hyperparameters"))
        shas = meta.get("sha256_by_artifact")
        if not isinstance(shas, dict) or set(shas) != set(pol._artifact_names()):
            raise ValueError("artifact list in metadata does not match the expected artifacts")
        for name, expected in shas.items():
            path = os.path.join(directory, name)
            if not os.path.isfile(path):
                raise ValueError(f"artifact missing: {name}")
            if _sha256(path) != expected:
                raise ValueError(f"SHA-256 mismatch for {name}: checkpoint was modified")
        with open(os.path.join(directory, "options.json"), encoding="utf-8") as f:
            if json.load(f) != json.loads(json.dumps(op.options_definition())):
                raise ValueError("options.json does not match the options definition in code")

        def get_q(name, n, space):
            with np.load(os.path.join(directory, name)) as z:
                return TabularQ.from_arrays(z["keys"], z["values"], n, space, pol.hyper["q_init"])

        for rid in robot_ids:
            pol.managers[rid] = get_q(f"manager_{rid}.npz", op.N_OPTIONS, op.MANAGER_STATE_SPACE)
            for o, name in enumerate(op.OPTION_NAMES):
                pol.workers[rid][o] = get_q(f"worker_{rid}_{name}.npz", N_ACTIONS, op.WORKER_STATE_SPACE)
        pol.meta = meta
        return pol

    @staticmethod
    def checkpoint_identity(directory):
        return checkpoint_identity(directory)


def checkpoint_identity(directory):
    """SHA-256 of every artifact (recomputed, plus metadata.json) and identity metadata."""
    mpath = os.path.join(directory, "metadata.json")
    with open(mpath, encoding="utf-8") as f:
        meta = json.load(f)
    shas = {name: _sha256(os.path.join(directory, name)) for name in sorted(meta.get("sha256_by_artifact", {}))}
    shas["metadata.json"] = _sha256(mpath)
    return {"sha256_by_artifact": shas, "metadata": {k: meta.get(k) for k in IDENTITY_FIELDS}}
