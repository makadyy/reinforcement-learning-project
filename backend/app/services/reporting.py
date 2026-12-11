"""
Episode recording + intelligent performance report.

EpisodeRecorder observes every live tick (snapshot, chosen actions, env events) and keeps only what the
simulation really tracks. build_report() turns the last finished episode, the live session history and the
offline training / evaluation result files into sections, observations, conclusions and recommendations.

Rules: every number comes from recorded data; when something is not tracked it is reported as missing
(None), never estimated. Training, fixed-seed evaluation and the live session are kept separate.
"""
import json
import os
import time
import uuid
from pathlib import Path
from collections import Counter, deque

from app.environment.env import BATTERY

AGENT_LABELS = {"q_learning": "Q-Learning", "sarsa": "SARSA", "expected_sarsa": "Expected SARSA",
                "ensemble": "Ensemble (Q-Averaging)", "ensemble_vote": "Ensemble (Majority Vote)"}
WARN_TYPES = ("collision", "battery_warning", "battery_depleted", "deadline_missed", "aisle_blocked", "charger_outage")


def _pct(a, b):
    return None if not b else a / b


class ReportStore:
    """Crash-safe JSON persistence for completed episode reports."""

    def __init__(self, directory, keep=1000):
        self.directory = Path(directory)
        self.keep = max(30, int(keep))
        self.directory.mkdir(parents=True, exist_ok=True)

    def persist(self, report):
        report = dict(report)
        report_id = report.get("report_id") or f"{int(report.get('episode', 0)):06d}-{uuid.uuid4().hex[:12]}"
        report["report_id"] = report_id
        report["persisted"] = True
        report["persistence_pending"] = False
        destination = self.directory / f"episode_{report_id}.json"
        temporary = self.directory / f".{destination.name}.{uuid.uuid4().hex}.tmp"
        payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
        try:
            with temporary.open("w", encoding="utf-8", newline="\n") as stream:
                stream.write(payload)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, destination)
            # Bound disk usage without touching recent reports; the newest report
            # and its trajectory are always retained.
            existing = sorted(self.directory.glob("episode_*.json"),
                              key=lambda p: p.stat().st_mtime, reverse=True)
            for stale in existing[self.keep:]:
                try:
                    stale.unlink()
                except OSError:
                    pass
            # Best-effort directory fsync: supported on POSIX, not required on Windows.
            try:
                fd = os.open(str(self.directory), os.O_RDONLY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
            except OSError:
                pass
        finally:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
        return report

    def load_recent(self, limit=30):
        loaded = []
        files = sorted(self.directory.glob("episode_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        for path in files[:max(1, int(limit))]:
            try:
                with path.open("r", encoding="utf-8") as stream:
                    row = json.load(stream)
                if isinstance(row, dict) and isinstance(row.get("robots"), list):
                    row["persisted"] = True
                    row.setdefault("report_id", path.stem.removeprefix("episode_"))
                    loaded.append(row)
            except (OSError, ValueError, TypeError):
                continue
        return loaded

    def get(self, report_id):
        # IDs are generated locally; reject path separators and unexpected forms.
        if not isinstance(report_id, str) or not report_id or any(ch not in "0123456789abcdef-" for ch in report_id.lower()):
            return None
        path = self.directory / f"episode_{report_id}.json"
        try:
            with path.open("r", encoding="utf-8") as stream:
                row = json.load(stream)
            if isinstance(row, dict) and isinstance(row.get("robots"), list):
                row["persisted"] = True
                row.setdefault("report_id", report_id)
                return row
        except (OSError, ValueError, TypeError):
            return None
        return None

    def list_recent(self, limit=30):
        rows = self.load_recent(limit)
        # Do not send full per-tick trajectories in the history listing; retrieve
        # a selected report by ID through GET /report?report_id=... instead.
        return [{
            "report_id": row.get("report_id"), "episode": row.get("episode"),
            "finished_at": row.get("finished_at"), "agent": row.get("agent"),
            "agent_label": row.get("agent_label"), "difficulty": row.get("difficulty"),
            "seed": row.get("seed"), "success": row.get("success"),
            "team_reward": row.get("team_reward"), "packages_delivered": row.get("packages_delivered"),
            "packages_total": row.get("packages_total"), "steps": row.get("steps"),
            "persisted": bool(row.get("persisted", True)),
            "robots": [{"id": robot.get("id"), "status": robot.get("status"),
                        "failure_reason": robot.get("failure_reason"), "deliveries": robot.get("deliveries"),
                        "battery_end": robot.get("battery_end")} for robot in row.get("robots", [])],
        } for row in rows]



class EpisodeRecorder:
    """Per-episode facts, collected from real ticks only."""

    def __init__(self, episode, config, snapshot, initial_events=()):
        self.episode = episode
        self.config = dict(config)
        self.started = time.time()
        self.max_steps = snapshot["max_steps"]
        self.difficulty = snapshot["difficulty"]
        self.seed = snapshot["seed"]
        self.events = Counter()
        self.timeline = []                     # (step, type, message, robot) of notable events
        for event in initial_events:
            if event.get("type") == "episode_start":
                continue
            self.events[event["type"]] += 1
            self.timeline.append({"step": 0, "type": event["type"], "message": event["message"],
                                  "robot_id": event.get("robot_id")})
        self.robots = {}
        for r in snapshot["robots"]:
            self.robots[r["id"]] = dict(
                id=r["id"], active_steps=0, moves=0, waits=0, charge_steps=0, actions=Counter(),
                battery_start=r["battery_pct"], battery_min=r["battery_pct"], battery_end=r["battery_pct"],
                longest_stall=0, stall=0, pos=(r["x"], r["y"]), trajectory=[{
                    "step": 0, "x": r["x"], "y": r["y"], "status": r["status"],
                    "battery_pct": r["battery_pct"], "action": None, "task": r.get("task"),
                    "carrying": r.get("carrying", False), "target": r.get("target"),
                }])

    def observe(self, snapshot, actions, events):
        step = snapshot["step"]
        for e in events:
            self.events[e["type"]] += 1
            if e["type"] not in ("episode_start",):
                self.timeline.append({"step": step, "type": e["type"], "message": e["message"], "robot_id": e.get("robot_id")})
        for r in snapshot["robots"]:
            rec = self.robots.get(r["id"])
            if rec is None:
                continue
            act = actions.get(r["id"])
            pos = (r["x"], r["y"])
            if act is not None:
                rec["active_steps"] += 1
                rec["actions"][act] += 1
                if act == "WAIT": rec["waits"] += 1
                if act == "CHARGE": rec["charge_steps"] += 1
                if pos != rec["pos"]:
                    rec["moves"] += 1; rec["stall"] = 0
                elif act not in ("CHARGE", "PICKUP", "DELIVER"):
                    rec["stall"] += 1; rec["longest_stall"] = max(rec["longest_stall"], rec["stall"])
            rec["battery_min"] = min(rec["battery_min"], r["battery_pct"])
            rec["battery_end"] = r["battery_pct"]
            rec["pos"] = pos
            rec["trajectory"].append({
                "step": step, "x": r["x"], "y": r["y"], "status": r["status"],
                "battery_pct": r["battery_pct"], "action": act,
                "task": r.get("task"), "carrying": r.get("carrying", False),
                "target": r.get("target"), "navigation_target": r.get("navigation_target"),
                "no_progress_steps": r.get("no_progress_steps", 0),
            })

    def finish(self, env, snapshot, success):
        robots = []
        for rid, rec in self.robots.items():
            r = env.robots[rid]
            pk = [p for p in r.queue]
            robots.append(dict(
                id=rid, status=r.status, deliveries=r.deliveries, packages=len(pk),
                pickups=sum(p.state in ("carried", "delivered") for p in pk),
                overdue=sum(bool(p.overdue) for p in pk), reward=round(r.total_reward, 2),
                collisions=r.collisions, yielded_moves=r.yielded_moves, invalid_actions=r.invalid_actions,
                active_steps=rec["active_steps"], moves=rec["moves"], waits=rec["waits"], charge_steps=rec["charge_steps"],
                actions=dict(rec["actions"]), battery_start=rec["battery_start"], battery_end=rec["battery_end"],
                battery_min=rec["battery_min"], energy_consumed=round(r.energy_consumed, 1),
                energy_charged=round(r.energy_charged, 1),
                battery_net_change_pct=round(rec["battery_end"] - rec["battery_start"], 1),
                longest_stall=rec["longest_stall"],
                failure_reason=r.failure_reason,
                failure_step=r.failure_step,
                failure_position=list(r.failure_position) if r.failure_position else None,
                trajectory=rec["trajectory"],
            ))
        packages = snapshot["packages"]
        return dict(
            episode=self.episode, finished_at=time.strftime("%Y-%m-%d %H:%M:%S"), wall_seconds=round(time.time() - self.started, 1),
            agent=self.config["agent"], agent_label=AGENT_LABELS.get(self.config["agent"], self.config["agent"]),
            difficulty=self.difficulty, seed=self.seed, online_learning=self.config["online_learning"],
            adaptive_difficulty=self.config["adaptive_difficulty"],
            steps=snapshot["step"], max_steps=self.max_steps, success=success,
            team_reward=round(sum(r["reward"] for r in robots), 2),
            packages_total=len(packages), packages_delivered=sum(p["state"] == "delivered" for p in packages),
            packages_overdue=sum(bool(p["overdue"]) for p in packages),
            packages=packages, robots=robots, events=dict(self.events), timeline=self.timeline[-40:],
            recording_schema="episode-report-v2", persistence_pending=True,
        )


# ============================================================================ report
def _load(results_dir, name):
    p = os.path.join(results_dir, f"{name}.json")
    try:
        return json.load(open(p)) if os.path.exists(p) else None
    except (OSError, ValueError):
        return None


def _f(x, d=1):
    return "—" if x is None else f"{x:.{d}f}"


def _status_word(s):
    return {"finished": "finished all its packages", "crashed": "was stopped by a collision",
            "depleted": "ran out of battery", "timeout": "ran out of time", "active": "was still working"}.get(s, s)


def build_report(sim, results_dir, episode_override=None):
    ep = episode_override if episode_override is not None else sim.last_episode
    history = list(sim.episode_history)
    sess = sim.session_view()
    curves = _load(results_dir, "training_curves")
    evaluation = _load(results_dir, "evaluation")
    observations, recommendations = [], []

    def obs(kind, text, severity="info", section=None):
        observations.append({"kind": kind, "text": text, "severity": severity, "section": section})

    def rec(text, why, section=None):
        recommendations.append({"text": text, "evidence": why, "section": section})

    if ep is None:
        return {"available": False, "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "message": "No episode has finished yet. Start the simulation and let one episode complete.",
                "session": sess, "training": _training_block(curves, None), "evaluation": _evaluation_block(evaluation, None, None),
                "guided": _guided_block(sim, None)}

    robots = ep["robots"]
    n_rob = len(robots)
    finished = [r for r in robots if r["status"] == "finished"]
    del_rate = _pct(ep["packages_delivered"], ep["packages_total"])

    # ---------------------------------------------------------------- task completion
    if del_rate is not None:
        missing = ep["packages_total"] - ep["packages_delivered"]
        txt = f"{ep['packages_delivered']} of {ep['packages_total']} packages {'was' if ep['packages_delivered'] == 1 else 'were'} delivered ({100 * del_rate:.0f}%)."
        if missing:
            txt += f" {missing} package{'s' if missing > 1 else ''} did not reach the delivery zone."
        obs("observation", txt, "good" if missing == 0 else ("warning" if del_rate >= 0.5 else "critical"), "tasks")
    for r in robots:
        if r["status"] != "finished":
            cause = r.get("failure_reason") or {"crashed": "a collision ended its run", "depleted": "its battery reached zero",
                     "timeout": "the step limit was reached"}.get(r["status"], r["status"])
            obs("conclusion", f"Robot {r['id'][-1]} delivered {r['deliveries']}/{r['packages']} packages; failure: {cause}.",
                "critical" if r["status"] in ("crashed", "depleted") else "warning", "failures")
    if ep["packages_overdue"]:
        obs("observation", f"{ep['packages_overdue']} package{'s were' if ep['packages_overdue'] > 1 else ' was'} delivered or still pending after its deadline.", "warning", "tasks")

    # ---------------------------------------------------------------- policy activity (measured from actual simulation actions)
    stalls = [r for r in robots if r["longest_stall"] >= 8]
    for r in stalls:
        top = max(r["actions"].items(), key=lambda kv: kv[1])[0] if r["actions"] else "—"
        obs("observation", f"Robot {r['id'][-1]} stayed in place for up to {r['longest_stall']} consecutive steps; its most frequent action was {top}.",
            "warning", "navigation")
    if stalls:
        rec("Check the WAIT behaviour in states near moving forklifts; consider a small per-step penalty for waiting.",
            f"Longest stationary streak: {max(r['longest_stall'] for r in stalls)} steps.", "navigation")
    # ---------------------------------------------------------------- obstacles / recovery
    ev = ep["events"]
    coll = ev.get("collision", 0)
    if coll:
        obs("observation", f"{coll} collision{'s' if coll > 1 else ''} occurred (−30 reward each; a forklift hit ends the robot's run).", "critical", "obstacles")
        rec("Train more episodes with moving obstacles, or raise the collision penalty, before increasing difficulty.",
            f"{coll} collision event(s) this episode.", "obstacles")
    if ev.get("aisle_blocked") or ev.get("charger_outage"):
        obs("observation", f"Disruptions: {ev.get('aisle_blocked', 0)} blocked aisle(s), {ev.get('charger_outage', 0)} charger outage(s); "
                           f"{ev.get('event_cleared', 0)} cleared during the episode.", "info", "obstacles")

    # ---------------------------------------------------------------- resources
    for r in robots:
        if r["status"] == "depleted":
            rec(f"Encourage earlier charging for Robot {r['id'][-1]}'s situation (battery bucket thresholds or charge reward).",
                f"Battery went from {r['battery_start']}% to 0% with {r['charge_steps']} charging step(s).", "resources")
    used = sum(r["energy_consumed"] for r in robots)  # gross energy consumed
    charged = sum(r["energy_charged"] for r in robots)
    net_change = sum(r["battery_net_change_pct"] for r in robots)  # percentage points
    dels = sum(r["deliveries"] for r in robots)
    step_share = _pct(ep["steps"], ep["max_steps"])

    # ---------------------------------------------------------------- RL / reward context
    live_rewards = [h["team_reward"] for h in history]
    if len(history) >= 3:
        first, last = history[0], history[-1]
        recent_success = sum(h["success"] for h in history[-5:]) / len(history[-5:])
        obs("observation", f"Across the last {len(history)} live episodes, team success was {100 * sum(h['success'] for h in history) / len(history):.0f}% "
                           f"and the average team reward {sum(live_rewards) / len(live_rewards):.1f}.", "info", "rl")
        if ep["online_learning"]:
            obs("conclusion", f"Online learning is on: compare the last 5 episodes ({100 * recent_success:.0f}% success) with earlier ones to judge improvement; "
                              f"{sess['online_updates']} live Q-updates so far.", "info", "rl")
    ev_block = _evaluation_block(evaluation, ep["agent"], ep["difficulty"])
    if ev_block and ev_block.get("current"):
        cur = ev_block["current"]
        obs("conclusion", f"In the fixed-seed evaluation ({cur['episodes']} seeds, {ep['difficulty']}), {ep['agent_label']} reaches "
                          f"{100 * cur['success_rate']:.1f}% team success and {cur['avg_reward']:.1f} average reward. "
                          f"This episode's reward of {ep['team_reward']:.1f} is {'above' if ep['team_reward'] > cur['avg_reward'] else 'below'} that average.",
            "info", "rl")
        best = ev_block.get("best")
        if best and best["agent"] != ep["agent"] and best["success_rate"] > cur["success_rate"] + 0.02:
            rec(f"Switch the live policy to {best['label']}.",
                f"On the same evaluation suite it reaches {100 * best['success_rate']:.1f}% vs {100 * cur['success_rate']:.1f}% team success.", "rl")
    guided = _guided_block(sim, ep)
    if guided and guided.get("episode_used_guided") and guided.get("level"):
        lv = guided["level"]
        obs("conclusion", f"Active guided checkpoint {guided['checkpoint_id']} ({guided['encoder']}) reaches "
                          f"{lv['team_count']}/{lv['n']} team successes on {ep['difficulty']} in its "
                          f"{'held-out' if guided.get('evaluation_kind') == 'final_holdout' else ''} evaluation "
                          f"(Robot 1 {lv['robot_1_count']}/{lv['n']}, Robot 2 {lv['robot_2_count']}/{lv['n']}).", "info", "rl")
        if guided.get("episode_matches_active_checkpoint") is False:
            obs("observation", "This episode ran with different Q-table files than the currently active checkpoint.", "warning", "rl")
    if n_rob and len(finished) == n_rob:
        obs("conclusion", "Every robot completed its whole package queue, so this episode counts as a team success.", "good", "summary")
        if not ep["adaptive_difficulty"] and ep["difficulty"] != "hard":
            rec("Try the next difficulty level (or turn on adaptive difficulty).", "All robots finished their queues this episode.", "rl")

    # ---------------------------------------------------------------- executive summary
    outcome = "succeeded" if ep["success"] else "did not fully succeed"
    robot_lines = "; ".join(f"Robot {r['id'][-1]} {_status_word(r['status'])}" for r in robots)
    exec_text = (f"Episode {ep['episode']} ({ep['difficulty']}, {ep['agent_label']}) {outcome}: "
                 f"{ep['packages_delivered']}/{ep['packages_total']} packages delivered in {ep['steps']} of {ep['max_steps']} steps, "
                 f"team reward {ep['team_reward']:.1f}. {robot_lines}.")
    crit = [o for o in observations if o["severity"] == "critical"]
    speech = (f"Episode {ep['episode']} is complete. "
              + (f"All {ep['packages_total']} packages were delivered. " if ep["packages_delivered"] == ep["packages_total"]
                 else f"{ep['packages_delivered']} of {ep['packages_total']} packages {'was' if ep['packages_delivered'] == 1 else 'were'} delivered. ")
              + (f"{len(crit)} {'issues need' if len(crit) > 1 else 'issue needs'} attention. " if crit else "")
              + "The performance report is ready.")

    return {
        "available": True,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source": ("persisted_report" if episode_override is not None else "live_session · last finished episode"),
        "episode": ep,
        "summary": {"text": exec_text, "speech": speech, "success": ep["success"]},
        "overview": {"agent": ep["agent_label"], "difficulty": ep["difficulty"], "seed": ep["seed"], "robots": n_rob,
                     "online_learning": ep["online_learning"], "adaptive_difficulty": ep["adaptive_difficulty"],
                     "max_steps": ep["max_steps"], "wall_seconds": ep["wall_seconds"]},
        "kpis": {"delivery_rate": del_rate, "team_reward": ep["team_reward"], "steps": ep["steps"], "max_steps": ep["max_steps"],
                 "step_share": step_share, "robots_finished": len(finished), "robots": n_rob,
                 "collisions": coll, "energy_consumed": used, "energy_charged": charged,
                 "battery_net_change_pct": net_change,
                 "energy_per_delivery": (used / dels) if dels else None, "overdue": ep["packages_overdue"]},
        "history": [{"episode": h["episode"], "team_reward": h["team_reward"], "success": h["success"],
                     "delivered": h["packages_delivered"], "total": h["packages_total"], "steps": h["steps"],
                     "difficulty": h["difficulty"], "agent": h["agent"]} for h in history],
        "session": sess,
        "training": _training_block(curves, ep["agent"]),
        "evaluation": ev_block,
        "guided": guided,
        "observations": observations,
        "recommendations": recommendations,
    }


GUIDED_ID = "expected_sarsa_guided"


def _guided_block(sim, ep):
    """Active se-2.1-guided checkpoint facts, kept separate from legacy se-1.3 results.

    Numbers come only from the manifest-bound evaluation report; nothing is estimated.
    """
    registry = getattr(sim, "registry", None)
    if registry is None or not hasattr(registry, "guided_artifacts"):
        return None
    try:
        art = registry.guided_artifacts()
    except Exception as exc:  # never break the episode report
        return {"available": False, "reason": f"{type(exc).__name__}: {exc}"}
    meta = (art.get("checkpoint") or {}).get("meta")
    evaluation = art.get("evaluation") or {}
    diff = (ep or {}).get("difficulty") or "easy"
    level = (evaluation.get("levels") or {}).get(diff)
    episode_policy = (ep or {}).get("policy")
    used = bool(ep) and ep.get("agent") == GUIDED_ID
    matches = None
    if used and meta and episode_policy:
        matches = episode_policy.get("sha256_by_robot") == meta.get("sha256_by_robot")
    return {
        "available": bool(meta), "reason": (art.get("checkpoint") or {}).get("reason"),
        "encoder": meta and meta.get("encoder"), "checkpoint_id": meta and meta.get("checkpoint_id"),
        "sha256_by_robot": meta and meta.get("sha256_by_robot"),
        "evaluation_kind": (art.get("manifest") or {}).get("evaluation_kind"),
        "evaluation_binding": art.get("evaluation_binding"),
        "seed_start": evaluation.get("seed_start"), "episodes_per_level": evaluation.get("episodes_per_level"),
        "difficulty": diff,
        "level": level and {k: level.get(k) for k in (
            "n", "team_count", "robot_1_count", "robot_2_count", "team", "robot_1", "robot_2",
            "team_ci95", "robot_1_ci95", "robot_2_ci95", "advice_agreement", "fairness_gap_pp",
            "delivery_completion", "quality_totals")},
        "episode_used_guided": used, "episode_policy": episode_policy,
        "episode_matches_active_checkpoint": matches,
    }


def _training_block(curves, agent):
    if not curves:
        return None
    out = {"episodes": curves.get("episodes"), "difficulty": curves.get("train_difficulty"), "agents": {},
           "encoder": "se-1.3", "legacy": True}
    for k, c in curves.get("curves", {}).items():
        if not c:
            continue
        out["agents"][k] = {"label": AGENT_LABELS.get(k, k), "first": c[0], "last": c[-1],
                            "best_success": max(p["success_rate"] for p in c)}
    out["live_agent"] = agent
    return out


def _evaluation_block(evaluation, agent, difficulty):
    if not evaluation:
        return None
    ev = evaluation.get("evaluation", {})
    diff = difficulty or "easy"
    rows = [{"agent": k, "label": AGENT_LABELS.get(k, k), **{kk: v[diff][kk] for kk in ("success_rate", "robot_success_rate", "avg_reward", "avg_deliveries", "avg_steps")},
             "episodes": v[diff]["episodes"], "outcomes": v[diff].get("outcomes")} for k, v in ev.items() if diff in v]
    best = max(rows, key=lambda r: r["success_rate"]) if rows else None
    return {"suite": evaluation.get("suite"), "difficulty": diff, "rows": rows, "best": best,
            "encoder": "se-1.3", "legacy": True,
            "current": next((r for r in rows if r["agent"] == agent), None)}
