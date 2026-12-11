"""OMNI command registry: a fixed, safe set of intents matched by keyword rules (not a trained NLU model).

Each intent returns {reply, action, ui}. `ui` tells the frontend what to show:
  route   – page to open (e.g. "/simulation/3d")
  robot   – robot to select in the inspector ("robot_1" / "robot_2")
  panel   – panel to highlight ("inspector", "events", "minimap")
  view    – 3D camera ("cinematic", "top", "focus", "hero")
  zoom    – "in" | "out";  reset_camera / fullscreen – booleans
"""
import json
import os
import re
from dataclasses import dataclass
from typing import Awaitable, Callable, Optional

LEVELS = ["easy", "medium", "hard"]
SPEEDS = [1, 2, 4, 8, 12, 20]
AGENT_NAMES = {
    "q_learning": "Q-Learning", "sarsa": "SARSA", "expected_sarsa": "Expected SARSA",
    "ensemble": "Ensemble (Q-averaging)", "ensemble_vote": "Ensemble (majority vote)",
}
PAGES = [  # (regex, route, spoken name)
    (r"dash ?board|home|overview", "/", "the dashboard"),
    (r"\b(2d|two d|2 d|grid)\b", "/simulation/2d", "the 2D simulation"),
    (r"\b(3d|three d|3 d|simulation|warehouse|twin)\b", "/simulation/3d", "the 3D simulation"),
    (r"training|learning curves?", "/training", "the training page"),
    (r"analytics|charts?|statistics|stats", "/analytics", "analytics"),
    (r"voice|assistant|omni", "/voice", "voice control"),
    (r"algorithms?", "/algorithms", "the algorithms page"),
    (r"settings?", "/settings", "settings"),
    (r"about", "/about", "the about page"),
]


@dataclass
class Ctx:
    text: str
    sim: object
    results_dir: str

    @property
    def snap(self):
        return self.sim.env.snapshot() if self.sim.env else None

    def robot(self) -> Optional[str]:
        t = self.text
        if re.search(r"\b(robot|r|number|bot)\s*#?\s*(1|one|won|first)\b|\b(first|1st) robot\b|\br1\b", t):
            return "robot_1"
        if re.search(r"\b(robot|r|number|bot)\s*#?\s*(2|two|to|too|second)\b|\b(second|2nd) robot\b|\br2\b", t):
            return "robot_2"
        return None


def _name(rid):
    return f"Robot {rid[-1]}"


def _robot_line(r):
    s = f"{_name(r['id'])} is {r['status']}, {r['battery_pct']}% battery"
    if r.get("carrying"):
        s += ", carrying a package"
    if r.get("target"):
        s += f", heading to {r['target']['name']}"
    s += f", {r['deliveries']} delivered"
    return s


async def _broadcast(sim):
    await sim.broadcast({"type": "state", **sim.state_view()})


# ---------------------------------------------------------------- handlers
async def h_help(c):
    return {"reply": "You can say: start, pause, resume, restart, reset, next step, faster, slower, "
                     "harder, easier, use SARSA, open status, robot 2 status, follow robot 1, battery, "
                     "deliveries, success rate, what happened, top view, zoom in, open analytics. "
                     "The full list is on the Voice page.", "action": "help", "ui": {"route": "/voice", "panel": "commands"}}


async def h_hello(c):
    return {"reply": "Hello! I'm OMNI. Say 'start simulation' or 'open status'.", "action": "hello", "ui": None}


async def h_restart(c):
    await c.sim.reset(); await c.sim.start()
    return {"reply": "Restarted with a fresh episode.", "action": "restart", "ui": {"route": "/simulation/3d"}}


async def h_start(c):
    if c.sim.status == "paused" and c.sim.env is not None:
        await c.sim.resume(); return {"reply": "Resuming the simulation.", "action": "resume", "ui": {"route": "/simulation/3d"}}
    if c.sim.status == "running":
        return {"reply": "The simulation is already running.", "action": "start", "ui": {"route": "/simulation/3d"}}
    await c.sim.start()
    return {"reply": "Simulation started. Watch the robots go!", "action": "start", "ui": {"route": "/simulation/3d"}}


async def h_pause(c):
    await c.sim.pause(); return {"reply": "Simulation paused.", "action": "pause", "ui": None}


async def h_resume(c):
    await c.sim.resume(); return {"reply": "Resuming the simulation.", "action": "resume", "ui": None}


async def h_reset(c):
    await c.sim.reset(); return {"reply": "Simulation reset. Say start when you're ready.", "action": "reset", "ui": None}


async def h_step(c):
    await c.sim.single_step()
    s = c.snap
    return {"reply": f"Stepped once. Now at step {s['step'] if s else 0}.", "action": "step", "ui": None}


async def h_speed(c):
    t, cur = c.text, float(c.sim.config["speed"])
    m = re.search(r"\b(\d{1,2})\b", t)
    if m and re.search(r"speed|ticks?|x\b|times", t):
        v = max(1, min(20, int(m.group(1))))
    elif re.search(r"fast|quick|speed up|increase speed|faster", t):
        v = next((s for s in SPEEDS if s > cur), SPEEDS[-1])
    else:
        v = next((s for s in reversed(SPEEDS) if s < cur), SPEEDS[0])
    await c.sim.configure(speed=float(v)); await _broadcast(c.sim)
    return {"reply": f"Speed set to {v} ticks per second.", "action": "speed", "ui": None}


async def h_difficulty(c):
    t, cur = c.text, LEVELS.index(c.sim.config["difficulty"])
    named = next((lv for lv in LEVELS if re.search(rf"\b{lv}\b", t)), None)
    if named:
        lv = named
    elif re.search(r"increase|harder|raise|up\b|more difficult", t):
        lv = LEVELS[min(2, cur + 1)]
    else:
        lv = LEVELS[max(0, cur - 1)]
    await c.sim.configure(difficulty=lv); await _broadcast(c.sim)
    return {"reply": f"Difficulty set to {lv}. It applies from the next episode.", "action": "difficulty", "ui": None}


async def h_agent(c):
    t = c.text
    if re.search(r"vote|majority", t): a = "ensemble_vote"
    elif re.search(r"ensemble|average|combined", t): a = "ensemble"
    elif re.search(r"expected", t): a = "expected_sarsa"
    elif re.search(r"\bsarsa\b|salsa|sasa", t): a = "sarsa"
    else: a = "q_learning"
    if c.sim.config.get("online_learning") and a.startswith("ensemble"):
        return {"reply": "Online learning needs a single policy. Turn online learning off first.", "action": "agent", "ui": None}
    await c.sim.configure(agent=a); await _broadcast(c.sim)
    return {"reply": f"Switched to {AGENT_NAMES[a]}. Pause the simulation before changing policies, then resume to start a fresh episode with this policy.",
            "action": "agent", "ui": None}


async def h_toggle(c):
    t = c.text
    key = "online_learning" if re.search(r"online", t) else "adaptive_difficulty"
    on = not re.search(r"\b(off|disable|stop|deactivate)\b", t)
    if key == "online_learning" and on and c.sim.config["agent"].startswith("ensemble"):
        return {"reply": "Online learning needs a single policy. Say 'use expected SARSA' first.", "action": key, "ui": None}
    await c.sim.configure(**{key: on}); await _broadcast(c.sim)
    label = "Online learning" if key == "online_learning" else "Adaptive difficulty"
    return {"reply": f"{label} {'on' if on else 'off'}.", "action": key, "ui": None}


async def h_follow(c):
    rid = c.robot() or "robot_1"
    return {"reply": f"Following {_name(rid)}.", "action": "follow",
            "ui": {"route": "/simulation/3d", "robot": rid, "view": "focus", "panel": "inspector"}}


async def h_status(c):
    rid, s = c.robot(), c.snap
    ui = {"route": "/simulation/3d", "panel": "inspector"}
    if rid: ui["robot"] = rid
    if not s:
        return {"reply": "No episode is running yet. Say 'start simulation'.", "action": "status", "ui": ui}
    robots = [r for r in s["robots"] if not rid or r["id"] == rid]
    if not robots:
        return {"reply": f"{_name(rid)} is not in this episode.", "action": "status", "ui": ui}
    return {"reply": ". ".join(_robot_line(r) for r in robots) + ".", "action": "status", "ui": ui}


async def h_battery(c):
    rid, s = c.robot(), c.snap
    if not s: return {"reply": "No episode is running yet.", "action": "battery", "ui": None}
    rs = [r for r in s["robots"] if not rid or r["id"] == rid]
    return {"reply": ". ".join(f"{_name(r['id'])} has {r['battery_pct']}% battery" for r in rs) + ".", "action": "battery",
            "ui": {"route": "/simulation/3d", "panel": "inspector", **({"robot": rid} if rid else {})}}


async def h_score(c):
    s, sess = c.snap, c.sim.session_view()
    parts = []
    if s:
        parts.append(f"This episode: step {s['step']} of {s['max_steps']}, team reward {s['team_reward']:.1f}, "
                     f"{sum(r['deliveries'] for r in s['robots'])} delivered")
    parts.append(f"This session: {sess['deliveries']} deliveries over {sess['episodes']} episodes")
    return {"reply": ". ".join(parts) + ".", "action": "score", "ui": None}


async def h_success(c):
    sess = c.sim.session_view()
    if not sess["episodes"]:
        return {"reply": "No episode has finished yet, so there is no success rate.", "action": "success", "ui": None}
    return {"reply": f"Team success rate is {100 * sess['success_rate']:.1f}% over {sess['episodes']} episodes, "
                     f"average reward {sess['avg_reward']:.1f}.", "action": "success", "ui": None}


async def h_events(c):
    ev = [e for e in list(c.sim.events) if e["type"] != "episode_start"][:3]
    if not ev:
        return {"reply": "Nothing has happened yet.", "action": "events", "ui": {"panel": "events"}}
    msg = ". ".join(re.sub(r"\brobot_(\d)", r"Robot \1", e["message"]) for e in ev)
    return {"reply": f"Latest: {msg}.", "action": "events", "ui": {"route": "/simulation/3d", "panel": "events"}}


async def h_which_agent(c):
    cfg = c.sim.config
    return {"reply": f"The robots use {AGENT_NAMES[cfg['agent']]} on {cfg['difficulty']} difficulty at speed {cfg['speed']:g}"
                     f"{', online learning on' if cfg['online_learning'] else ''}"
                     f"{', adaptive difficulty on' if cfg['adaptive_difficulty'] else ''}.", "action": "config", "ui": None}


async def h_best(c):
    p = os.path.join(c.results_dir, "evaluation.json")
    if not os.path.exists(p):
        return {"reply": "There are no evaluation results yet.", "action": "best", "ui": {"route": "/analytics"}}
    ev = json.load(open(p))["evaluation"]
    best = max(ev.items(), key=lambda kv: kv[1]["easy"]["success_rate"])
    return {"reply": f"On the fixed evaluation seeds, {AGENT_NAMES.get(best[0], best[0])} is best with "
                     f"{100 * best[1]['easy']['success_rate']:.1f}% team success on easy.", "action": "best", "ui": {"route": "/analytics"}}


async def h_camera(c):
    t = c.text
    if re.search(r"zoom in|closer|zoom closer", t): ui, r = {"zoom": "in"}, "Zooming in."
    elif re.search(r"zoom out|further|farther|wider", t): ui, r = {"zoom": "out"}, "Zooming out."
    elif re.search(r"full ?screen", t): ui, r = {"fullscreen": True}, "Toggling fullscreen."
    elif re.search(r"reset (the )?camera|default view|normal view", t): ui, r = {"reset_camera": True, "view": "cinematic"}, "Camera reset."
    elif re.search(r"top|bird|above|overhead|map view", t): ui, r = {"view": "top"}, "Top-down view."
    else: ui, r = {"view": "cinematic"}, "3D view."
    return {"reply": r, "action": "camera", "ui": {"route": "/simulation/3d", **ui}}


async def h_open(c):
    t = c.text
    for rx, route, name in PAGES:
        if re.search(rx, t):
            return {"reply": f"Opening {name}.", "action": "navigate", "ui": {"route": route}}
    return None


# ---------------------------------------------------------------- registry (order matters)
@dataclass
class Intent:
    name: str
    group: str
    pattern: str
    examples: list
    handler: Callable[[Ctx], Awaitable[Optional[dict]]]


INTENTS = [
    Intent("help", "Help", r"\bhelp\b|what can you (do|say)|commands|what do you understand", ["help", "what can you do"], h_help),
    Intent("camera", "Camera (3D)", r"zoom (in|out)|full ?screen|reset (the )?camera|default view|top[- ]?(down )?view|bird'?s? ?eye|overhead|3d view|cinematic",
           ["top view", "3D view", "zoom in", "zoom out", "reset camera", "fullscreen"], h_camera),
    Intent("follow", "Robots", r"\b(follow|track|focus on|watch|camera on)\b", ["follow robot 1", "focus on robot 2"], h_follow),
    Intent("battery", "Robots", r"battery|charge level|power level", ["battery", "robot 2 battery"], h_battery),
    Intent("status", "Robots", r"status|inspector|where is|where are|how is|what is robot|show (me )?(the )?robot|open robot|robots?\s*(1|2|one|two)\b|\br[12]\b",
           ["open status", "robot status", "robot 2 status", "show robot 1", "where is robot 2"], h_status),
    Intent("online", "Learning", r"online (learning|rl)|adaptive( difficulty)?", ["online learning on", "online learning off", "adaptive difficulty on"], h_toggle),
    Intent("agent", "Learning", r"\b(use|switch|change|set|select)\b.*\b(q ?learning|sarsa|salsa|expected|ensemble|vote|majority|algorithm|agent|policy)|^(q ?learning|sarsa|expected sarsa|ensemble)$",
           ["use SARSA", "switch to Q-learning", "use expected SARSA", "use ensemble", "use majority vote"], h_agent),
    Intent("which_agent", "Learning", r"which (algorithm|agent|policy)|what (algorithm|agent|policy)|current (algorithm|agent|settings|config)", ["which algorithm", "current settings"], h_which_agent),
    Intent("best", "Learning", r"\bbest\b|which is better|compare", ["best algorithm", "compare algorithms"], h_best),
    Intent("open", "Navigation", r"\b(open|show|go to|take me|navigate|switch to|display)\b",
           ["open dashboard", "open 2D", "open 3D", "open training", "open analytics", "open voice", "open settings"], h_open),
    Intent("restart", "Simulation", r"\brestart\b|start (over|again)|new episode", ["restart", "new episode"], h_restart),
    Intent("reset", "Simulation", r"\breset\b|clear (everything|all)", ["reset"], h_reset),
    Intent("step", "Simulation", r"\b(next|one|single) step\b|\bstep( once| forward)?$", ["next step", "one step"], h_step),
    Intent("speed", "Simulation", r"faster|slower|speed|slow down|hurry|quick", ["faster", "slower", "speed 8"], h_speed),
    Intent("difficulty", "Simulation", r"difficult|harder|easier|\b(easy|medium|hard) (mode|level)\b|^(easy|medium|hard)$",
           ["harder", "easier", "set difficulty hard", "medium mode"], h_difficulty),
    Intent("pause", "Simulation", r"\b(pause|stop|hold|freeze|wait)\b", ["pause", "stop"], h_pause),
    Intent("resume", "Simulation", r"\b(resume|continue|unpause|go on|keep going)\b", ["resume", "continue"], h_resume),
    Intent("start", "Simulation", r"\b(start|run|play|begin|go)\b", ["start simulation", "run", "play"], h_start),
    Intent("success", "Reports", r"success|win rate|how well", ["success rate"], h_success),
    Intent("score", "Reports", r"deliver|score|reward|points|progress|how many", ["deliveries", "reward", "progress"], h_score),
    Intent("events", "Reports", r"what happened|events?|news|latest|any problems?|warnings?|alerts?", ["what happened", "latest events"], h_events),
    Intent("hello", "Help", r"\b(hi|hello|hey|good (morning|evening))\b", ["hello"], h_hello),
]


def catalog():
    return [{"name": i.name, "group": i.group, "examples": i.examples} for i in INTENTS]


async def handle(text: str, sim, results_dir: str) -> dict:
    t = re.sub(r"[^\w#' ]+", " ", text.lower()).strip()
    t = re.sub(r"\s+", " ", t)
    c = Ctx(t, sim, results_dir)
    for it in INTENTS:
        if re.search(it.pattern, t):
            try:
                out = await it.handler(c)
            except LookupError:
                return {"reply": "No compatible 16x16 policy checkpoint is available yet. Train the current algorithms before starting the simulation.", "action": it.name, "ui": {"route": "/training"}}
            except ValueError as e:
                code = str(e)
                if code == "PAUSE_BEFORE_POLICY_CHANGE":
                    reply = "Pause the simulation first. Then change the algorithm, difficulty, online-learning mode or robot count."
                elif code == "ONLINE_REQUIRES_SINGLE_POLICY":
                    reply = "Online learning needs one selected policy. Choose Q-Learning, SARSA or Expected SARSA instead of an ensemble."
                elif code == "INVALID_DIFFICULTY":
                    reply = "Choose easy, medium or hard difficulty."
                elif code == "INVALID_ROBOT_COUNT":
                    reply = "This warehouse supports one or two robots only."
                elif code == "INVALID_AGENT":
                    reply = "Choose a valid trained algorithm or ensemble policy."
                elif code == "INVALID_SPEED":
                    reply = "Simulation speed must be between 0.25 and 20."
                else:
                    reply = f"I couldn't do that: {code}."
                return {"reply": reply, "action": it.name, "ui": None}
            if out is not None:
                out.setdefault("ui", None)
                out["intent"] = it.name
                return out
    # page names alone ("analytics", "dashboard") are navigation too
    for rx, route, name in PAGES:
        if re.fullmatch(rf"(the )?({rx})( page)?", t):
            return {"reply": f"Opening {name}.", "action": "navigate", "ui": {"route": route}, "intent": "open"}
    return {"reply": f"Sorry, I didn't understand “{text.strip()}”. Say 'help' to hear what I can do.", "action": None, "ui": None, "intent": None}
