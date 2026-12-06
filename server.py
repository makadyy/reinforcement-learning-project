"""
Runs the 3D simulation GUI:  python server.py   ->  open http://localhost:8765

The browser only draws. Every action is chosen here, by the real trained Q-tables
(or by the Ensemble that combines them), inside the real WarehouseEnv.
"""
import json
import os
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from urllib.parse import urlparse, parse_qs

from agents import QLearning, SARSA, MonteCarlo, EnsembleAgent, OnlineQAgent
from warehouse_env import WarehouseEnv, layout_info, ACTIONS
from train import CHANGED_LAYOUT

HERE = os.path.dirname(os.path.abspath(__file__))
PORT = 8770


def load(cls, file):
    return cls().load(os.path.join(HERE, "models", file))


ql, sarsa, mc = load(QLearning, "qlearning.npy"), load(SARSA, "sarsa.npy"), load(MonteCarlo, "monte_carlo.npy")
AGENTS = {
    "ql": ql, "sarsa": sarsa, "mc": mc,
    "vote": EnsembleAgent([ql, sarsa, mc], "vote"),
    "avg": EnsembleAgent([ql, sarsa, mc], "avg"),
}
LABELS = {"ql": "Q-Learning", "sarsa": "SARSA", "mc": "Monte Carlo",
          "vote": "Ensemble - Majority Vote", "avg": "Ensemble - Q-Value Averaging",
          "online": "Online Q-Learning (keeps learning) - bonus"}
online = OnlineQAgent(ql.Q)
online_updates = 0


def run_episode(key, level, changed, seed):
    global online_updates
    env = WarehouseEnv(level, extra_blocked=CHANGED_LAYOUT if changed else (), seed=seed)
    agent = online if key == "online" else AGENTS[key]
    s = env.reset()
    frames = [{**env.snapshot(), "action": None, "reward": 0, "event": "start"}]
    done = False
    while not done:
        a = agent.act(s) if key == "online" else agent.act(s, 0.0)
        s2, r, done, info = env.step(a)
        if key == "online":
            agent.learn(s, a, r, s2, done, info)
            online_updates += 1
        s = s2
        frames.append({**env.snapshot(), "action": ACTIONS[a], "reward": r, "event": info["event"] or info["reason"]})
    return {"frames": frames, "success": info["success"], "reason": info["reason"],
            "total_reward": env.total, "steps": env.t, "online_updates": online_updates}


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=HERE, **kw)

    def log_message(self, *a):
        pass

    def _json(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        global online, online_updates
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        if url.path == "/":
            self.path = "/web/index.html"
            return super().do_GET()
        if url.path == "/api/meta":
            summary_path = os.path.join(HERE, "results", "summary.json")
            summary = json.load(open(summary_path)) if os.path.exists(summary_path) else None
            return self._json({"layout": layout_info(CHANGED_LAYOUT), "agents": LABELS, "summary": summary})
        if url.path == "/api/episode":
            seed = int(q["seed"]) if q.get("seed") else None
            return self._json(run_episode(q.get("agent", "ql"), int(q.get("level", 2)),
                                          q.get("changed") == "1", seed))
        if url.path == "/api/reset_online":
            online, online_updates = OnlineQAgent(ql.Q), 0
            return self._json({"ok": True})
        return super().do_GET()


if __name__ == "__main__":
    print(f"Warehouse RL simulation running at http://localhost:{PORT}")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
