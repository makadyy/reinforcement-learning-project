"""OMNISTOCK API.   cd backend && python -m uvicorn app.main:app --port 8000"""
import asyncio
import json
import os
import re
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.environment.env import BATTERY, REWARD, DIFFICULTY, ACTIONS, STATE_FEATURE_ORDER, STATE_RADICES, THEORETICAL_STATE_SPACE
from app.environment.layout import layout_view
from app.services.simulation import SimulationService, ROOT

app = FastAPI(title="OMNISTOCK API", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
sim = SimulationService()
RESULTS = os.path.join(ROOT, "results")
API = "/api/v1"


class SimConfig(BaseModel):
    agent: Optional[Literal["q_learning", "sarsa", "expected_sarsa", "ensemble", "ensemble_vote"]] = None
    difficulty: Optional[Literal["easy", "medium", "hard"]] = None
    num_robots: Optional[Literal[1, 2]] = None
    speed: Optional[float] = None
    online_learning: Optional[bool] = None
    adaptive_difficulty: Optional[bool] = None


class Command(BaseModel):
    text: str


@app.get(f"{API}/health")
def health():
    return {"status": "ok", "simulation": sim.status}


@app.get(f"{API}/config")
def config():
    return {"layout": layout_view(), "battery": BATTERY, "reward": REWARD, "difficulty": DIFFICULTY, "actions": ACTIONS,
            "encoder": {"name": "omnistock_tabular", "version": "se-1.1", "feature_order": STATE_FEATURE_ORDER,
                        "radices": STATE_RADICES, "theoretical_size": THEORETICAL_STATE_SPACE},
            "extensions": {"multi_agent": {"status": "partial", "note": "2 robots, shared policy, independent learners"},
                           "online_learning": {"status": "implemented"}, "adaptive_environment": {"status": "implemented"},
                           "hierarchical_rl": {"status": "not_implemented"}, "voice_gmm_hmm": {"status": "not_implemented", "note": "Recognition (MFCC + GMM-HMM) not built"},
                           "offline_tts": {"status": "implemented", "note": "pyttsx3 server-side WAV"}}}


@app.get(f"{API}/agents")
def agents():
    return {"agents": sim.agents_view()}


@app.get(f"{API}/results")
def results():
    out = {}
    for name in ("training_curves", "evaluation"):
        p = os.path.join(RESULTS, f"{name}.json")
        out[name] = json.load(open(p)) if os.path.exists(p) else None
    return out


@app.get(f"{API}/simulation")
def simulation_state():
    return sim.state_view()


@app.post(f"{API}/simulation/configure")
async def configure(cfg: SimConfig):
    c = sim.configure(**cfg.model_dump())
    await sim.broadcast({"type": "state", **sim.state_view()})
    return c


async def _guard(coro):
    try:
        await coro
    except LookupError:
        raise HTTPException(409, {"code": "AGENT_NOT_TRAINED", "message": "This agent has no checkpoint yet. Train it first."})
    except ValueError as e:
        raise HTTPException(409, {"code": str(e), "message": "Online learning needs a single trained policy (not the Ensemble)."})
    return sim.state_view()


@app.post(f"{API}/simulation/start")
async def start():
    return await _guard(sim.start())


@app.post(f"{API}/simulation/pause")
async def pause():
    return await _guard(sim.pause())


@app.post(f"{API}/simulation/resume")
async def resume():
    return await _guard(sim.resume())


@app.post(f"{API}/simulation/reset")
async def reset():
    return await _guard(sim.reset())


@app.post(f"{API}/simulation/step")
async def step():
    return await _guard(sim.single_step())


@app.post(f"{API}/assistant/command")
async def assistant_command(cmd: Command):
    """Text commands for OMNI (a fixed, safe command registry; not the GMM-HMM voice model)."""
    t = cmd.text.lower()
    if re.search(r"\b(start|run|play)\b", t):
        await _guard(sim.start()); return {"reply": "Simulation started. Watch the robots go!", "action": "start"}
    if re.search(r"\b(pause|stop|hold)\b", t):
        await sim.pause(); return {"reply": "Simulation paused.", "action": "pause"}
    if re.search(r"\b(resume|continue)\b", t):
        await _guard(sim.resume()); return {"reply": "Resuming the simulation.", "action": "resume"}
    if re.search(r"\breset\b", t):
        await sim.reset(); return {"reply": "Simulation reset.", "action": "reset"}
    if re.search(r"(increase|harder|raise).*difficult|difficult.*(up|increase)", t):
        lv = ["easy", "medium", "hard"]; i = min(2, lv.index(sim.config["difficulty"]) + 1)
        sim.configure(difficulty=lv[i]); await sim.broadcast({"type": "state", **sim.state_view()})
        return {"reply": f"Difficulty set to {lv[i]} for the next episode.", "action": "difficulty"}
    if re.search(r"(decrease|easier|lower).*difficult", t):
        lv = ["easy", "medium", "hard"]; i = max(0, lv.index(sim.config["difficulty"]) - 1)
        sim.configure(difficulty=lv[i]); await sim.broadcast({"type": "state", **sim.state_view()})
        return {"reply": f"Difficulty set to {lv[i]} for the next episode.", "action": "difficulty"}
    if re.search(r"status|robot", t):
        snap = sim.env.snapshot() if sim.env else None
        if not snap:
            return {"reply": "No episode is running yet. Say 'start simulation'.", "action": "status"}
        parts = [f"Robot 0{r['id'][-1]} is {r['status']} with {r['battery_pct']}% battery"
                 + (f", heading to {r['target']['name']}" if r['target'] else "") for r in snap["robots"]]
        return {"reply": ". ".join(parts) + ".", "action": "status"}
    return {"reply": "Try: start simulation, pause, reset, show robot status, increase difficulty.", "action": None}


class SpeechRequest(BaseModel):
    text: str


@app.post(f"{API}/ext/voice_interaction/speak")
async def speak(req: SpeechRequest):
    from app.extensions import voice_tts
    text = req.text.strip()[:400]
    if not text:
        raise HTTPException(422, {"code": "EMPTY_TEXT", "message": "Text is required."})
    if not voice_tts.available():
        raise HTTPException(503, {"code": "TTS_UNAVAILABLE", "message": "Offline TTS engine (pyttsx3) is not installed."})
    try:
        return await asyncio.to_thread(voice_tts.synthesize, text)
    except Exception as e:
        raise HTTPException(500, {"code": "TTS_FAILED", "message": f"TTS failed: {e}"})


@app.websocket(f"{API}/ws")
async def ws(websocket: WebSocket):
    await websocket.accept()
    sim.clients.add(websocket)
    await websocket.send_text(json.dumps({"type": "state", **sim.state_view()}))
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        sim.clients.discard(websocket)


# Serve the built frontend (frontend/dist) when present.
DIST = os.path.join(os.path.dirname(ROOT), "frontend", "dist")
if os.path.isdir(DIST):
    app.mount("/assets", StaticFiles(directory=os.path.join(DIST, "assets")), name="assets")

    @app.get("/{path:path}")
    def spa(path: str):
        f = os.path.join(DIST, path)
        return FileResponse(f if path and os.path.isfile(f) else os.path.join(DIST, "index.html"))
