"""Voice (MFCC + GMM-HMM) API.  Mounted by app.main with:  app.include_router(voice_routes.router)

  GET  /api/v1/voice/status            model loaded?, model id, dataset kind, eval summary, command list
  GET  /api/v1/voice/commands          closed vocabulary (label, phrase, intent)
  POST /api/v1/voice/samples           multipart: label, speaker, wav -> stored in the real-recording store
  POST /api/v1/voice/train             start background training (separate process) -> {job_id}
  GET  /api/v1/voice/train/{job_id}    training job status
  POST /api/v1/voice/recognize         multipart: wav [, execute] -> {intent, label, confidence, score_margin,
                                       accepted, clarification, command}

Accepted intents are executed through app/assistant/commands.py (the same handler as
POST /api/v1/assistant/command); rejected / low-confidence results are NEVER executed. All audio is processed
on this machine; nothing is sent to an external service.
"""
from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Awaitable, Callable, Literal, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.voice import audio, dataset, paths, recognizer
from app.voice.vocabulary import BY_LABEL, OOV_LABEL, VoiceCommand, catalog

router = APIRouter(prefix="/api/v1/voice", tags=["voice"])
MAX_UPLOAD_BYTES = 2 * 1024 * 1024
AUDIO_POLICY = "Audio is processed locally by the OMNISTOCK backend and never sent to an external service."


class Settings:
    def __init__(self):
        self.recordings_root = paths.RECORDINGS
        self.synthetic_root = paths.SYNTHETIC_SMOKE
        self.models_root = paths.MODELS
        self.jobs_root = paths.VOICE_DATA / "jobs"
        self.train_workers = 2


SETTINGS = Settings()


def configure(**kw):
    """Override storage locations (used by tests)."""
    for k, v in kw.items():
        if not hasattr(SETTINGS, k):
            raise AttributeError(k)
        setattr(SETTINGS, k, Path(v) if k.endswith("_root") else v)
    _cache.invalidate()


# ---------------------------------------------------------------------- active model cache
class _ModelCache:
    def __init__(self):
        self._lock = threading.Lock()
        self._key = None
        self._rec = None
        self._error = None

    def invalidate(self):
        with self._lock:
            self._key = self._rec = self._error = None

    def get(self):
        root = SETTINGS.models_root
        mid = recognizer.active_model_id(root)
        if not mid:
            return None, None
        meta = Path(root) / mid / "metadata.json"
        key = (str(root), mid, meta.stat().st_mtime if meta.exists() else None)
        with self._lock:
            if key != self._key:
                self._key = key
                try:
                    self._rec, self._error = recognizer.load(Path(root) / mid), None
                except Exception as e:                       # integrity failure -> refuse to use the model
                    self._rec, self._error = None, f"{type(e).__name__}: {e}"
            return self._rec, self._error


_cache = _ModelCache()


# ---------------------------------------------------------------------- command execution (shared path)
Executor = Callable[[VoiceCommand], Awaitable[dict]]


async def execute_voice_command(cmd: VoiceCommand, sim, results_dir) -> dict:
    """Run a recognised command through the SAME registry as typed commands (assistant/commands.py)."""
    if cmd.text is not None:
        from app.assistant import commands
        return await commands.handle(cmd.text, sim, results_dir)
    # "report": read-only summary from the same build_report() as GET /api/v1/report.
    from app.services.reporting import build_report
    r = await asyncio.to_thread(build_report, sim, results_dir)
    if r.get("available") and r.get("summary"):
        reply = r["summary"]["speech"]
    else:
        reply = "No episode has finished yet, so there is no report to read. Start the simulation first."
    return {"reply": reply, "action": "report", "intent": "report", "ui": {"route": "/report"}}


def get_executor() -> Executor:
    async def run(cmd: VoiceCommand) -> dict:
        from app import main            # lazy: app.main includes this router
        return await execute_voice_command(cmd, main.sim, main.RESULTS)
    return run


# ---------------------------------------------------------------------- training jobs (separate process)
_jobs: dict[str, dict] = {}
_jobs_lock = threading.Lock()


def _job_view(job: dict) -> dict:
    out = {k: v for k, v in job.items() if not k.startswith("_")}
    sf = job.get("_status_file")
    if sf and Path(sf).exists():
        try:
            out.update({k: v for k, v in json.loads(Path(sf).read_text(encoding="utf-8")).items()
                        if k in ("stage", "progress", "model_id", "eval_summary", "error") or
                        (k == "state" and job["state"] == "running")})
        except (OSError, ValueError):
            pass
    return out


def _watch(job_id: str, proc: subprocess.Popen, log_path: Path):
    rc = proc.wait()
    with _jobs_lock:
        job = _jobs[job_id]
        job["returncode"] = rc
        job["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        job["state"] = "succeeded" if rc == 0 else "failed"
        try:
            job["log_tail"] = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-12:]
        except OSError:
            pass
    _cache.invalidate()


def cancel_running_jobs():
    """Terminate any training subprocess this server started (shutdown / tests)."""
    with _jobs_lock:
        procs = [j["_proc"] for j in _jobs.values() if j["state"] == "running" and j.get("_proc")]
    for proc in procs:
        try:
            proc.kill()
        except OSError:
            pass
    for proc in procs:
        try:
            proc.wait(timeout=10)
        except Exception:
            pass


class TrainRequest(BaseModel):
    data: Literal["real", "synthetic"] = "real"
    states: int = Field(default=8, ge=3, le=16)
    mix: int = Field(default=3, ge=1, le=8)
    iters: int = Field(default=20, ge=1, le=60)


# ---------------------------------------------------------------------- routes
@router.get("/status")
def status():
    rec, err = _cache.get()
    meta = rec.metadata if rec else {}
    with _jobs_lock:
        latest = _job_view(max(_jobs.values(), key=lambda j: j["started_at"])) if _jobs else None
    return {
        "recognizer": "MFCC (39-d) + left-to-right diagonal GMM-HMM per command, background-GMM rejection",
        "model_loaded": rec is not None, "model_id": meta.get("model_id"), "model_error": err,
        "dataset_kind": meta.get("dataset_kind"), "disclaimer": meta.get("disclaimer"),
        "eval_summary": meta.get("eval_summary"), "thresholds": meta.get("thresholds"),
        "commands": catalog(), "recordings": dataset.summary(SETTINGS.recordings_root),
        "training_job": latest, "audio_policy": AUDIO_POLICY,
    }


@router.get("/commands")
def commands_list():
    return {"commands": catalog()}


async def _read_upload(wav: UploadFile) -> bytes:
    raw = await wav.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, {"code": "AUDIO_TOO_LARGE", "message": "Upload one short WAV command (max 2 MB)."})
    return raw


@router.post("/samples")
async def add_sample(label: str = Form(...), speaker: str = Form(...), wav: UploadFile = File(...)):
    if label not in BY_LABEL and label != OOV_LABEL:      # _oov = any non-command phrase (rejection tests)
        raise HTTPException(422, {"code": "UNKNOWN_LABEL", "message": f"Unknown command label '{label}'."})
    raw = await _read_upload(wav)
    try:
        entry = await asyncio.to_thread(dataset.add_sample, SETTINGS.recordings_root, label, speaker, raw)
    except audio.AudioError as e:
        raise HTTPException(422, {"code": "BAD_AUDIO", "message": str(e)})
    except ValueError as e:
        raise HTTPException(422, {"code": "INVALID_SAMPLE", "message": str(e)})
    return {"sample": entry, "recordings": dataset.summary(SETTINGS.recordings_root)}


@router.post("/train", status_code=202)
def start_training(req: TrainRequest = TrainRequest()):
    with _jobs_lock:
        if any(j["state"] == "running" for j in _jobs.values()):
            raise HTTPException(409, {"code": "TRAINING_RUNNING", "message": "A voice training job is already running."})
        root = SETTINGS.synthetic_root if req.data == "synthetic" else SETTINGS.recordings_root
        if not (Path(root) / "manifest.json").exists():
            raise HTTPException(409, {"code": "NO_DATA", "message": f"No {req.data} recordings found. Record samples first."})
        job_id = f"voicetrain-{uuid.uuid4().hex[:10]}"
        jobs_root = Path(SETTINGS.jobs_root); jobs_root.mkdir(parents=True, exist_ok=True)
        status_file, log_path = jobs_root / f"{job_id}.json", jobs_root / f"{job_id}.log"
        cmd = [sys.executable, "-m", "app.voice.cli", "--models", str(SETTINGS.models_root), "train",
               "--data", str(root), "--status-file", str(status_file), "--workers", str(SETTINGS.train_workers),
               "--states", str(req.states), "--mix", str(req.mix), "--iters", str(req.iters)]
        log = open(log_path, "w", encoding="utf-8")
        proc = subprocess.Popen(cmd, cwd=str(paths.BACKEND), stdin=subprocess.DEVNULL, stdout=log,
                                stderr=subprocess.STDOUT)
        log.close()
        _jobs[job_id] = {"job_id": job_id, "state": "running", "data": req.data, "started_at": time.time(),
                         "pid": proc.pid, "_status_file": str(status_file), "_proc": proc}
    threading.Thread(target=_watch, args=(job_id, proc, log_path), daemon=True).start()
    return {"job_id": job_id, "state": "running"}


@router.get("/train/{job_id}")
def training_status(job_id: str):
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is None:
            raise HTTPException(404, {"code": "JOB_NOT_FOUND", "message": "Unknown training job."})
        return _job_view(job)


@router.post("/recognize")
async def recognize(wav: UploadFile = File(...), execute: bool = Form(True), run: Executor = Depends(get_executor)):
    rec, err = _cache.get()
    if rec is None:
        raise HTTPException(409, {"code": "MODEL_NOT_AVAILABLE",
                                  "message": err or "No GMM-HMM voice model is trained yet. Record samples and train first."})
    raw = await _read_upload(wav)
    try:
        res = await asyncio.to_thread(rec.recognize_wav, raw)
    except audio.AudioError as e:
        raise HTTPException(422, {"code": "BAD_AUDIO", "message": str(e)})
    res.update({"model_id": rec.metadata.get("model_id"), "dataset_kind": rec.metadata.get("dataset_kind"),
                "executed": False, "command": None})
    if res["accepted"] and execute:
        res["command"] = await run(BY_LABEL[res["label"]])
        res["executed"] = True
        res["reply"] = res["command"].get("reply")
    elif not res["accepted"]:
        res["reply"] = res["clarification"]
    else:
        res["reply"] = f"Recognised '{res['phrase']}' (not executed)."
    return res
