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
from collections import Counter, deque

from app.environment.env import BATTERY

AGENT_LABELS = {"q_learning": "Q-Learning", "sarsa": "SARSA", "expected_sarsa": "Expected SARSA",
                "ensemble": "Ensemble (Q-Averaging)", "ensemble_vote": "Ensemble (Majority Vote)"}
WARN_TYPES = ("collision", "battery_warning", "battery_depleted", "deadline_missed", "aisle_blocked", "charger_outage")


def _pct(a, b):
    return None if not b else a / b


class EpisodeRecorder:
    """Per-episode facts, collected from real ticks only."""

    def __init__(self, episode, config, snapshot):
        self.episode = episode
        self.config = dict(config)
        self.started = time.time()
        self.max_steps = snapshot["max_steps"]
        self.difficulty = snapshot["difficulty"]
        self.seed = snapshot["seed"]
        self.events = Counter()
        self.timeline = []                     # (step, type, message, robot) of notable events
        self.robots = {}
        for r in snapshot["robots"]:
            self.robots[r["id"]] = dict(
                id=r["id"], active_steps=0, moves=0, waits=0, charge_steps=0, actions=Counter(),
                battery_start=r["battery_pct"], battery_min=r["battery_pct"], battery_end=r["battery_pct"],
                reroutes=0, detours=0, legs=[], leg=None, longest_stall=0, stall=0, pos=(r["x"], r["y"]),
                last_path=r["path"], last_target=(r["target"] or {}).get("name"))
            self._open_leg(self.robots[r["id"]], r, 0)

    @staticmethod
    def _open_leg(rec, r, step):
        tgt = r.get("target")
        rec["leg"] = None if not tgt else {"target": tgt["name"], "start_step": step,
                                           "optimal": max(0, len(r["path"]) - 1), "kind": "delivery" if r["carrying"] else "pickup"}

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
            tgt = (r["target"] or {}).get("name")
            if tgt != rec["last_target"]:
                # leg finished (or abandoned when the robot stopped being active)
                if rec["leg"] is not None:
                    leg = rec["leg"]; leg["actual"] = step - leg["start_step"]; leg["completed"] = r["status"] in ("active", "finished")
                    rec["legs"].append(leg)
                self._open_leg(rec, r, step)
            elif tgt and rec["last_path"] and r["path"]:
                lp = [tuple(c) for c in rec["last_path"]]
                if pos != rec["pos"] and len(lp) > 1 and pos != lp[1]:
                    rec["detours"] += 1           # policy stepped off the shortest route
                else:
                    expected = len(lp) - 2 if pos != rec["pos"] else len(lp) - 1
                    if len(r["path"]) - 1 > expected:
                        rec["reroutes"] += 1      # environment change made the shortest route longer
            rec["last_target"], rec["last_path"], rec["pos"] = tgt, r["path"], pos

    def finish(self, env, snapshot, success):
        robots = []
        for rid, rec in self.robots.items():
            r = env.robots[rid]
            if rec["leg"] is not None:                      # leg still open when the episode ended
                leg = rec["leg"]; leg["actual"] = snapshot["step"] - leg["start_step"]; leg["completed"] = False
                rec["legs"].append(leg); rec["leg"] = None
            done_legs = [l for l in rec["legs"] if l["completed"] and l["actual"] > 0]
            opt, act = sum(l["optimal"] for l in done_legs), sum(l["actual"] for l in done_legs)
            pk = [p for p in r.queue]
            robots.append(dict(
                id=rid, status=r.status, deliveries=r.deliveries, packages=len(pk),
                pickups=sum(p.state in ("carried", "delivered") for p in pk),
                overdue=sum(bool(p.overdue) for p in pk), reward=round(r.total_reward, 2),
                collisions=r.collisions, invalid_actions=r.invalid_actions,
                active_steps=rec["active_steps"], moves=rec["moves"], waits=rec["waits"], charge_steps=rec["charge_steps"],
                actions=dict(rec["actions"]), battery_start=rec["battery_start"], battery_end=rec["battery_end"],
                battery_min=rec["battery_min"], battery_used=rec["battery_start"] - rec["battery_end"],
                reroutes=rec["reroutes"], detours=rec["detours"], longest_stall=rec["longest_stall"],
                legs=[{k: l[k] for k in ("target", "kind", "optimal", "actual", "completed")} for l in rec["legs"]],
                path_efficiency=round(opt / act, 3) if act else None,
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


def build_report(sim, results_dir):
    ep = sim.last_episode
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
                "session": sess, "training": _training_block(curves, None), "evaluation": _evaluation_block(evaluation, None, None)}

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
            cause = {"crashed": "a collision ended its run", "depleted": "its battery reached zero",
                     "timeout": "the step limit was reached"}.get(r["status"], r["status"])
            obs("conclusion", f"Robot {r['id'][-1]} delivered {r['deliveries']}/{r['packages']} packages; {cause}.",
                "critical" if r["status"] in ("crashed", "depleted") else "warning", "failures")
    if ep["packages_overdue"]:
        obs("observation", f"{ep['packages_overdue']} package{'s were' if ep['packages_overdue'] > 1 else ' was'} delivered or still pending after its deadline.", "warning", "tasks")

    # ---------------------------------------------------------------- navigation
    effs = [r["path_efficiency"] for r in robots if r["path_efficiency"] is not None]
    if effs:
        avg_eff = sum(effs) / len(effs)
        obs("observation", f"Completed route legs used {100 * avg_eff:.0f}% path efficiency on average "
                           f"(shortest BFS distance at leg start ÷ steps actually taken; time spent charging on the way counts as extra steps).", "good" if avg_eff >= 0.8 else "warning", "navigation")
        if avg_eff < 0.7:
            rec("Add a distance-to-target term to reward shaping or train longer on this difficulty.",
                f"Average path efficiency was {100 * avg_eff:.0f}%, so robots took noticeably longer than the shortest route.", "navigation")
    stalls = [r for r in robots if r["longest_stall"] >= 8]
    for r in stalls:
        top = max(r["actions"].items(), key=lambda kv: kv[1])[0] if r["actions"] else "—"
        obs("observation", f"Robot {r['id'][-1]} stayed in place for up to {r['longest_stall']} consecutive steps; its most frequent action was {top}.",
            "warning", "navigation")
    if stalls:
        rec("Check the WAIT behaviour in states near moving forklifts; consider a small per-step penalty for waiting.",
            f"Longest stationary streak: {max(r['longest_stall'] for r in stalls)} steps.", "navigation")
    reroutes = sum(r["reroutes"] for r in robots)
    detours = sum(r["detours"] for r in robots)
    if reroutes:
        obs("observation", f"A change in the warehouse (blocked aisle) lengthened a robot's shortest route {reroutes} time{'s' if reroutes > 1 else ''}.", "info", "obstacles")
    if detours:
        obs("observation", f"The policy stepped off the shortest route {detours} time{'s' if detours > 1 else ''} "
                           f"(sometimes deliberate, e.g. to avoid a forklift; the environment does not record why).", "info", "navigation")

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
    used = sum(r["battery_used"] for r in robots)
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
        "source": "live_session · last finished episode",
        "episode": ep,
        "summary": {"text": exec_text, "speech": speech, "success": ep["success"]},
        "overview": {"agent": ep["agent_label"], "difficulty": ep["difficulty"], "seed": ep["seed"], "robots": n_rob,
                     "online_learning": ep["online_learning"], "adaptive_difficulty": ep["adaptive_difficulty"],
                     "max_steps": ep["max_steps"], "wall_seconds": ep["wall_seconds"]},
        "kpis": {"delivery_rate": del_rate, "team_reward": ep["team_reward"], "steps": ep["steps"], "max_steps": ep["max_steps"],
                 "step_share": step_share, "robots_finished": len(finished), "robots": n_rob,
                 "path_efficiency": (sum(effs) / len(effs)) if effs else None, "collisions": coll,
                 "battery_used": used, "battery_per_delivery": (used / dels) if dels else None,
                 "reroutes": reroutes, "detours": detours, "overdue": ep["packages_overdue"]},
        "history": [{"episode": h["episode"], "team_reward": h["team_reward"], "success": h["success"],
                     "delivered": h["packages_delivered"], "total": h["packages_total"], "steps": h["steps"],
                     "difficulty": h["difficulty"], "agent": h["agent"]} for h in history],
        "session": sess,
        "training": _training_block(curves, ep["agent"]),
        "evaluation": ev_block,
        "observations": observations,
        "recommendations": recommendations,
    }


def _training_block(curves, agent):
    if not curves:
        return None
    out = {"episodes": curves.get("episodes"), "difficulty": curves.get("train_difficulty"), "agents": {}}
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
            "current": next((r for r in rows if r["agent"] == agent), None)}
