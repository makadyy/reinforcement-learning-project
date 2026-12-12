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
from pydantic import BaseModel, Field

from app.environment.env import (BATTERY, REWARD, DIFFICULTY, ACTIONS, ENCODER_VERSION, STATE_FEATURE_ORDER,
                                 STATE_RADICES, THEORETICAL_STATE_SPACE)
from app.environment import guided_encoder as ge
from app.environment.layout import layout_view
from app.services.simulation import SimulationService, ROOT
from app.services.guided_registry import EXPERIMENTS_DIR
from app.services.training_jobs import MAX_RUNNING, TrainingJobs

app = FastAPI(title="OMNISTOCK API", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
sim = SimulationService()
jobs = TrainingJobs()
RESULTS = os.path.join(ROOT, "results")
API = "/api/v1"


class SimConfig(BaseModel):
    agent: Optional[Literal["q_learning", "sarsa", "expected_sarsa", "ensemble", "ensemble_vote",
                            "expected_sarsa_guided", "hierarchical_smdp"]] = None
    difficulty: Optional[Literal["easy", "medium", "hard"]] = None
    num_robots: Optional[Literal[1, 2]] = None
    speed: Optional[float] = Field(default=None, ge=0.25, le=20.0)
    online_learning: Optional[bool] = None
    adaptive_difficulty: Optional[bool] = None


class Command(BaseModel):
    text: str


class TrainingRequest(BaseModel):
    kind: Literal["train", "evaluate"]
    family: Literal["compact", "hrl"] = "compact"
    algorithm: Optional[Literal["q_learning", "sarsa", "expected_sarsa"]] = None
    num_robots: Optional[Literal[1, 2]] = None
    episodes: Optional[int] = Field(default=None, ge=1, le=20000)
    seed: Optional[int] = Field(default=None, ge=1, le=99999)
    alpha: float = Field(default=0.1, gt=0, le=1)
    gamma: float = Field(default=0.99, gt=0, le=1)
    schedule: str = "easy,medium,hard,hard"
    checkpoint: Optional[str] = None
    ensemble: Optional[Literal["q_average", "majority_vote"]] = None
    members: Optional[list[str]] = None
    split: Optional[Literal["development", "promotion_gate", "final_holdout_v2"]] = None


class PromoteRequest(BaseModel):
    policy_id: Literal["q_learning", "sarsa", "expected_sarsa", "expected_sarsa_guided", "hierarchical_smdp"]
    num_robots: Literal[1, 2]
    checkpoint: str
    development_report: str
    promotion_gate_report: str
    final_report: Optional[str] = None
    confirm: bool = False


@app.get(f"{API}/health")
def health():
    return {"status": "ok", "simulation": sim.status}


@app.get(f"{API}/config")
def config():
    return {"layout": layout_view(), "battery": BATTERY, "reward": REWARD, "difficulty": DIFFICULTY, "actions": ACTIONS,
            # The environment's native observation encoder (used by the legacy agents)
            # is distinct from the guided policy's own encoder.
            "encoder": {"name": "omnistock_tabular", "version": ENCODER_VERSION, "role": "environment_native",
                        "used_by": ["q_learning", "sarsa", "expected_sarsa", "ensemble", "ensemble_vote"],
                        "feature_order": STATE_FEATURE_ORDER,
                        "radices": STATE_RADICES, "theoretical_size": THEORETICAL_STATE_SPACE},
            "guided_encoder": {"name": "omnistock_guided", "version": ge.GUIDED_ENCODER_VERSION,
                               "role": "policy_observation", "used_by": ["expected_sarsa_guided"],
                               "feature_order": ge.GUIDED_FEATURE_ORDER, "radices": ge.GUIDED_RADICES,
                               "theoretical_size": ge.GUIDED_STATE_SPACE,
                               "note": "The route-advisor action is an input feature only; the learned Q-table selects every action."},
            "extensions": {"multi_agent": {"status": "partial", "note": "Independent per-robot Q-tables, active target reservation, teammate/energy state and shared team reward are integrated; promotion still requires the held-out multi-seed evaluation gate."},
                           "online_learning": {"status": "partial", "note": "Online updates are supported for paired single-policy Q-Learning, SARSA, Expected SARSA and Guided Expected SARSA (se-2.1 observations, isolated child; frozen parent untouched); ensemble online updates remain unsupported."},
                           "adaptive_environment": {"status": "partial", "note": "Live episode-boundary difficulty adjustment exists; controlled paired experiment and hysteresis validation are not complete."},
                           "hierarchical_rl": {"status": "see_registry", "note": "Learned Options/SMDP manager-worker policy (hierarchical_smdp); availability per robot count is reported by /api/v1/policies."},
                           "voice_gmm_hmm": {"status": "partial", "note": "MFCC + diagonal GMM-HMM recognizer with background-model rejection is integrated (/api/v1/voice). Only a synthetic TTS smoke-test dataset exists; it is NOT validated on held-out human recordings. Browser SpeechRecognition remains a labelled fallback."},
                           "offline_tts": {"status": "implemented", "note": "pyttsx3 server-side WAV"}}}


@app.get(f"{API}/agents")
def agents():
    return {"agents": sim.agents_view()}


@app.get(f"{API}/results")
def results():
    # Legacy se-1.3 training artifacts keep their keys; they do not describe the guided policy.
    out = {"legacy_encoder": ENCODER_VERSION}
    for name in ("training_curves", "evaluation"):
        p = os.path.join(RESULTS, f"{name}.json")
        out[name] = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None
    out["guided_rl"] = sim.registry.guided_artifacts()
    return out


@app.get(f"{API}/policies")
def policies():
    """Central registry: every policy, solo/paired variants, identity, evaluation status and reasons."""
    out = []
    for row in sim.registry.policies_view():
        for n, v in row["variants"].items():
            if v["available"]:
                ev = sim.registry.evaluation(row["id"], int(n))
                v["evaluation"] = {k: ev.get(k) for k in ("evaluation_kind", "checkpoint_id")}
                for key in ("development", "promotion_gate", "final"):
                    rep = ev.get(key)
                    v["evaluation"][key] = ({"seed_start": rep["seed_start"], "episodes_per_level": rep["episodes_per_level"],
                                             "levels": rep["levels"]} if rep else None)
                    v["evaluation"][f"{key}_binding"] = ev.get(f"{key}_binding")
        out.append(row)
    return {"policies": out, "seed_splits": json.load(open(os.path.join(EXPERIMENTS_DIR, "seed_splits.json"), encoding="utf-8"))}


@app.get(f"{API}/training/jobs")
def training_jobs():
    return {"jobs": [jobs.get(j["id"]) for j in jobs.list()[:20]], "max_running": MAX_RUNNING,
            "note": "Jobs run in separate processes; progress is read from each worker's progress file."}


@app.post(f"{API}/training/jobs")
def training_submit(req: TrainingRequest):
    try:
        return jobs.submit({k: v for k, v in req.model_dump().items() if v is not None})
    except (ValueError, RuntimeError) as e:
        raise HTTPException(409, {"code": "TRAINING_REQUEST_REJECTED", "message": str(e)})


@app.get(f"{API}/training/jobs/{{job_id}}")
def training_job(job_id: str):
    try:
        return jobs.get(job_id)
    except KeyError:
        raise HTTPException(404, {"code": "UNKNOWN_JOB", "message": "No such training job."})


@app.post(f"{API}/training/jobs/{{job_id}}/{{action}}")
def training_control(job_id: str, action: Literal["pause", "resume", "cancel"]):
    try:
        return jobs.control(job_id, action)
    except KeyError:
        raise HTTPException(404, {"code": "UNKNOWN_JOB", "message": "No such training job."})
    except ValueError as e:
        raise HTTPException(409, {"code": "JOB_STATE", "message": str(e)})


@app.get(f"{API}/training/candidates")
def training_candidates():
    return {"candidates": jobs.candidates()}


@app.post(f"{API}/training/promote")
def training_promote(req: PromoteRequest):
    """Promotion gate. Without confirm=true it only reports eligibility; with it, it promotes (hash-bound)."""
    from app.services.guided_registry import _read_json as read_report
    base = EXPERIMENTS_DIR
    reasons, eligible = [], True
    try:
        dev = read_report(os.path.join(base, req.development_report), "development report")
        gate = read_report(os.path.join(base, req.promotion_gate_report), "promotion gate report")
    except Exception as e:
        raise HTTPException(409, {"code": "PROMOTION_REJECTED", "message": str(e)})
    if dev.get("seed_split") != "development":
        eligible = False
        reasons.append("development report is not on the development split")
    if gate.get("seed_split") != "promotion_gate":
        eligible = False
        reasons.append("promotion gate report is not on the promotion_gate split")
    cur = sim.registry.evaluation(req.policy_id, req.num_robots)
    active_gate = cur.get("promotion_gate")
    if active_gate:
        cand = sum(v["team_count"] for v in gate["levels"].values())
        act = sum(v["team_count"] for v in active_gate["levels"].values())
        if cand < act:
            eligible = False
        reasons.append(f"promotion gate team successes: candidate {cand} vs active {act}")
    else:
        reasons.append("no active variant for this policy/robot count; integrity checks decide")
    if not eligible or not req.confirm:
        return {"eligible": eligible, "promoted": False, "reasons": reasons}
    try:
        manifest = sim.registry.promote(req.policy_id, req.num_robots, os.path.join(base, req.checkpoint),
                                        os.path.join(base, req.development_report),
                                        os.path.join(base, req.promotion_gate_report),
                                        os.path.join(base, req.final_report) if req.final_report else None)
    except Exception as e:
        raise HTTPException(409, {"code": "PROMOTION_REJECTED", "message": str(e)})
    return {"eligible": True, "promoted": True, "reasons": reasons, "manifest": manifest}


@app.get(f"{API}/simulation")
def simulation_state():
    return sim.state_view()


@app.post(f"{API}/simulation/configure")
async def configure(cfg: SimConfig):
    try:
        c = await sim.configure(**cfg.model_dump())
    except ValueError as e:
        code = str(e)
        message = ("Pause the simulation before changing the policy, difficulty, online-learning mode or fleet size."
                   if code == "PAUSE_BEFORE_POLICY_CHANGE" else
                   "Online learning requires one single-policy agent. Select Q-Learning, SARSA, Expected SARSA or Guided Expected SARSA first."
                   if code == "ONLINE_REQUIRES_SINGLE_POLICY" else
                   "Choose one of the available trained algorithms or ensemble policies."
                   if code == "INVALID_AGENT" else
                   "Difficulty must be easy, medium or hard."
                   if code == "INVALID_DIFFICULTY" else
                   "The warehouse supports one or two robots only."
                   if code == "INVALID_ROBOT_COUNT" else
                   "Simulation speed must be a finite number from 0.25 to 20."
                   if code == "INVALID_SPEED" else
                   "Guided Expected SARSA (se-2.1) was trained and evaluated only with two cooperating robots. "
                   "Select 2 robots, or choose a legacy policy for a one-robot run."
                   if code == "GUIDED_REQUIRES_TWO_ROBOTS" else code)
        if code.startswith("VARIANT_UNAVAILABLE: "):
            code, message = "VARIANT_UNAVAILABLE", code.partition(": ")[2]
        raise HTTPException(409, {"code": code, "message": message})
    await sim.broadcast({"type": "state", **sim.state_view()})
    return c


async def _guard(coro):
    try:
        await coro
    except LookupError as e:
        detail = str(e).partition(": ")[2]
        raise HTTPException(409, {"code": "AGENT_NOT_TRAINED",
                                  "message": detail or "No valid checkpoint pair for this agent (missing, or failed the encoder/layout/integrity check)."})
    except ValueError as e:
        code = str(e)
        message = ("Online learning requires one trained single-policy agent, not an Ensemble." if code == "ONLINE_REQUIRES_SINGLE_POLICY" else
                   "Pause the simulation before changing the policy, difficulty, online-learning mode or fleet size." if code == "PAUSE_BEFORE_POLICY_CHANGE" else
                   "The selected checkpoint failed validation (encoder, layout, task allocation or SHA-256 integrity). Retrain or restore a valid paired checkpoint.")
        raise HTTPException(409, {"code": code, "message": message})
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
    """OMNI commands: a fixed, safe keyword-rule registry (app/assistant/commands.py), not the GMM-HMM voice model.
    Returns {reply, action, intent, ui}; `ui` tells the frontend which page/robot/panel/camera to show."""
    from app.assistant import commands
    return await commands.handle(cmd.text, sim, RESULTS)


@app.get(f"{API}/report")
def report(report_id: Optional[str] = None):
    """Return the latest completed report or one historical, persisted episode."""
    from app.services.reporting import build_report
    if report_id:
        episode = sim.report_store.get(report_id)
        if episode is None:
            raise HTTPException(404, {"code": "REPORT_NOT_FOUND", "message": "The requested saved report does not exist."})
        return build_report(sim, RESULTS, episode_override=episode)
    return build_report(sim, RESULTS)


@app.get(f"{API}/reports")
def reports(limit: int = 30):
    """Persisted episode history, newest first. Limit is bounded to protect the API."""
    limit = max(1, min(int(limit), 100))
    rows = sim.report_store.list_recent(limit)
    return {"reports": rows, "count": len(rows)}


@app.get(f"{API}/assistant/commands")
def assistant_commands():
    from app.assistant import commands
    return {"commands": commands.catalog()}


class SpeechRequest(BaseModel):
    text: str
    rate: Optional[int] = None          # words per minute, 130-210 (OMNI default 172)


@app.post(f"{API}/ext/voice_interaction/speak")
async def speak(req: SpeechRequest):
    from app.extensions import voice_tts
    text = req.text.strip()[:400]
    if not text:
        raise HTTPException(422, {"code": "EMPTY_TEXT", "message": "Text is required."})
    if not voice_tts.available():
        raise HTTPException(503, {"code": "TTS_UNAVAILABLE", "message": "Offline TTS engine (pyttsx3) is not installed."})
    try:
        rate = max(130, min(210, req.rate or voice_tts.DEFAULT_RATE))
        return await asyncio.to_thread(voice_tts.synthesize, text, rate)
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
# Voice bonus (MFCC + GMM-HMM). Must be registered before the SPA catch-all GET route.
from app.api import voice_routes  # noqa: E402
app.include_router(voice_routes.router)

if os.path.isdir(os.path.join(DIST, "assets")):
    app.mount("/assets", StaticFiles(directory=os.path.join(DIST, "assets")), name="assets")

    @app.get("/{path:path}")
    def spa(path: str):
        f = os.path.join(DIST, path)
        return FileResponse(f if path and os.path.isfile(f) else os.path.join(DIST, "index.html"))
