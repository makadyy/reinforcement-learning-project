"""Background training / evaluation jobs for the Training page.

Each job runs in its own OS process (multiprocessing "spawn"), so CPU-bound
training never blocks the FastAPI event loop. Communication is file based:

  <jobs>/<job_id>/job.json        request + lifecycle status (written by parent and child)
  <jobs>/<job_id>/progress.jsonl  one line per finished training episode (real measurements)
  <jobs>/<job_id>/log.txt         stdout/stderr of the worker
  <jobs>/<job_id>/PAUSE, CANCEL   control flags polled by the worker between episodes

Candidates are written to NEW directories under experiments/omnistock_rl/checkpoints
(never over an active checkpoint). Promotion is a separate explicit action.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import re
import sys
import time
import traceback
import uuid
from datetime import datetime, timezone

from app.services.guided_registry import EXPERIMENTS_DIR

JOBS_DIR = os.path.join(EXPERIMENTS_DIR, "jobs")
MAX_RUNNING = 2
ALGORITHMS = ("q_learning", "sarsa", "expected_sarsa")
SPLITS = ("development", "promotion_gate", "final_holdout_v2")
FINAL_LEDGER = os.path.join(EXPERIMENTS_DIR, "eval", "final_holdout_ledger.json")


def _now():
    return datetime.now(timezone.utc).isoformat()


def _write_json(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def _read_json(path, default=None):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def _update(job_dir, **fields):
    data = _read_json(os.path.join(job_dir, "job.json"), {}) or {}
    data.update(fields)
    _write_json(os.path.join(job_dir, "job.json"), data)


# ----------------------------------------------------------------------------- worker side
def _worker(job_dir):
    sys.stdout = sys.stderr = open(os.path.join(job_dir, "log.txt"), "a", encoding="utf-8", buffering=1)
    job = _read_json(os.path.join(job_dir, "job.json"))
    req = job["request"]
    _update(job_dir, status="running", started_at=_now(), pid=os.getpid())
    try:
        if req["kind"] == "train":
            result = _run_train(job_dir, req)
        else:
            result = _run_eval(job_dir, req)
        cancelled = os.path.exists(os.path.join(job_dir, "CANCEL"))
        _update(job_dir, status="cancelled" if cancelled else "succeeded", finished_at=_now(), result=result)
    except Exception as exc:
        traceback.print_exc()
        _update(job_dir, status="failed", finished_at=_now(), error=f"{type(exc).__name__}: {exc}")


def _run_train(job_dir, req):
    from app.training import compact_rl
    progress_path = os.path.join(job_dir, "progress.jsonl")
    stream = open(progress_path, "a", encoding="utf-8", buffering=1)
    t0 = time.time()

    def progress(done, total, rec, policies):
        while os.path.exists(os.path.join(job_dir, "PAUSE")) and not os.path.exists(os.path.join(job_dir, "CANCEL")):
            time.sleep(0.5)
        stream.write(json.dumps({**rec, "done": done, "total": total, "q_rows": policies.q_table_size,
                                 "elapsed_s": round(time.time() - t0, 1)}) + "\n")

    def should_stop():
        return os.path.exists(os.path.join(job_dir, "CANCEL"))

    base = req["experiments_dir"]
    out = os.path.join(base, "checkpoints", req["output_name"])
    if req.get("family") == "hrl":
        from app.hrl import train as hrl_train
        # The HRL trainer logs episodes to its own log file (shown as the job's log tail);
        # it has no per-episode callback, so cancel terminates the worker process.
        meta = hrl_train.train(int(req["num_robots"]), int(req["episodes"]), int(req["seed"]), out,
                               schedule=req.get("schedule", "easy,medium,hard"), log_every=25,
                               log_file=os.path.join(job_dir, "hrl_train.log"))
    else:
        meta = compact_rl.train(req["algorithm"], int(req["num_robots"]), int(req["episodes"]), int(req["seed"]), out,
                                alpha=float(req.get("alpha", 0.1)), gamma=float(req.get("gamma", 0.99)),
                                schedule=req.get("schedule", "easy,medium,hard,hard"),
                                progress=progress, should_stop=should_stop, log_every=10 ** 9)
    stream.write(json.dumps({"event": "checkpoint_saved", "path": out, "elapsed_s": round(time.time() - t0, 1)}) + "\n")
    return {"checkpoint_dir": os.path.relpath(out, base).replace(os.sep, "/"), "meta": meta}


def _run_eval(job_dir, req):
    from app.training import compact_rl
    base = req["experiments_dir"]
    if req.get("ensemble"):
        spec = {"kind": "ensemble", "strategy": req["ensemble"],
                "members": [os.path.join(base, m) for m in req["members"]]}
        tag = f"{req['ensemble']}_{len(req['members'])}m"
    else:
        spec = {"kind": "checkpoint", "ckpt": os.path.join(base, req["checkpoint"])}
        tag = os.path.basename(req["checkpoint"].rstrip("/"))
    if req.get("family") == "hrl":
        from app.hrl import train as hrl_train
        start, per_level = compact_rl.split_range(req["split"])
        report = hrl_train.evaluate(os.path.join(base, req["checkpoint"]), start, per_level, workers=3)
        report["seed_split"] = req["split"]
    else:
        report = compact_rl.evaluate(spec, split_id=req["split"], workers=int(req.get("workers", 4)))
    path = os.path.join(base, "eval", f"{req['split']}__{tag}__{uuid.uuid4().hex[:6]}.json")
    _write_json(path, report)
    if req["split"] == "final_holdout_v2":
        ledger_path = os.path.join(base, "eval", "final_holdout_ledger.json")
        ledger = _read_json(ledger_path, {}) or {}
        ledger[_identity_key(report["checkpoint_identity"])] = {"report": os.path.relpath(path, base), "at": _now()}
        _write_json(ledger_path, ledger)
    return {"report": os.path.relpath(path, base).replace(os.sep, "/"),
            "summary": {d: {"team_count": v["team_count"], "n": v["n"], "team_ci95": v["team_ci95"]}
                        for d, v in report["levels"].items()}}


def _identity_key(identity):
    return json.dumps(identity, sort_keys=True)


# ----------------------------------------------------------------------------- parent side
class TrainingJobs:
    def __init__(self, jobs_dir=JOBS_DIR):
        self.jobs_dir = jobs_dir
        self.procs = {}
        os.makedirs(jobs_dir, exist_ok=True)

    def _dir(self, job_id):
        if not re.fullmatch(r"[0-9a-f]{12}", job_id or ""):
            raise KeyError("Unknown job")
        d = os.path.join(self.jobs_dir, job_id)
        if not os.path.isdir(d):
            raise KeyError("Unknown job")
        return d

    def _running(self):
        return [j for j in self.list() if j.get("status") in ("queued", "running", "paused")]

    def validate(self, req):
        kind = req.get("kind")
        if kind == "train":
            fam = req.get("family", "compact")
            if fam not in ("compact", "hrl"):
                raise ValueError("family must be compact or hrl")
            if fam == "compact" and req.get("algorithm") not in ALGORITHMS:
                raise ValueError(f"algorithm must be one of {ALGORITHMS}")
            if int(req.get("num_robots", 0)) not in (1, 2):
                raise ValueError("num_robots must be 1 or 2")
            if not 1 <= int(req.get("episodes", 0)) <= 20000:
                raise ValueError("episodes must be 1..20000")
            if not 1 <= int(req.get("seed", 0)) <= 99999:
                raise ValueError("seed must be 1..99999")
            if not 0 < float(req.get("alpha", 0.1)) <= 1 or not 0 < float(req.get("gamma", 0.99)) <= 1:
                raise ValueError("alpha and gamma must be in (0, 1]")
            sched = req.get("schedule", "easy,medium,hard,hard")
            if not all(x in ("easy", "medium", "hard") for x in sched.split(",")):
                raise ValueError("schedule must list easy/medium/hard")
        elif kind == "evaluate":
            if req.get("split") not in SPLITS:
                raise ValueError(f"split must be one of {SPLITS}")
            paths = req.get("members") if req.get("ensemble") else [req.get("checkpoint")]
            if req.get("ensemble") and req["ensemble"] not in ("q_average", "majority_vote"):
                raise ValueError("ensemble must be q_average or majority_vote")
            for p in paths or [None]:
                if not isinstance(p, str) or not p.startswith("checkpoints/") or ".." in p or ":" in p:
                    raise ValueError("checkpoint paths must be relative paths under checkpoints/")
                if not os.path.isdir(os.path.join(EXPERIMENTS_DIR, p)):
                    raise ValueError(f"checkpoint directory not found: {p}")
            if req["split"] == "final_holdout_v2" and not req.get("ensemble"):
                from app.services.guided_registry import checkpoint_identity
                ledger = _read_json(os.path.join(EXPERIMENTS_DIR, "eval", "final_holdout_ledger.json"), {}) or {}
                try:
                    key = _identity_key(checkpoint_identity(os.path.join(EXPERIMENTS_DIR, req["checkpoint"])))
                except Exception:
                    key = None
                if key in ledger:
                    raise ValueError(f"final holdout already evaluated for this checkpoint: {ledger[key]['report']}")
        else:
            raise ValueError("kind must be train or evaluate")

    def submit(self, req):
        self.validate(req)
        if len(self._running()) >= MAX_RUNNING:
            raise RuntimeError(f"At most {MAX_RUNNING} jobs may run at once")
        job_id = uuid.uuid4().hex[:12]
        req = {**req, "experiments_dir": EXPERIMENTS_DIR}       # fixed by the parent; workers re-import modules
        if req["kind"] == "train":
            variant = "solo" if int(req["num_robots"]) == 1 else "paired"
            name = req.get("algorithm", "hrl") if req.get("family", "compact") == "compact" else "hrl"
            req = {**req, "output_name": f"ui_{name}_{variant}_s{int(req['seed'])}_{job_id}"}
        d = os.path.join(self.jobs_dir, job_id)
        os.makedirs(d)
        _write_json(os.path.join(d, "job.json"), {"id": job_id, "request": req, "status": "queued", "created_at": _now()})
        ctx = mp.get_context("spawn")
        proc = ctx.Process(target=_worker, args=(d,), daemon=False)
        proc.start()
        self.procs[job_id] = proc
        return self.get(job_id)

    def list(self):
        out = []
        for job_id in sorted(os.listdir(self.jobs_dir), reverse=True):
            job = _read_json(os.path.join(self.jobs_dir, job_id, "job.json"))
            if isinstance(job, dict):
                out.append(self._reconcile(job_id, job))
        out.sort(key=lambda j: j.get("created_at", ""), reverse=True)
        return out

    def _reconcile(self, job_id, job):
        proc = self.procs.get(job_id)
        if job.get("status") in ("queued", "running") and proc is not None and not proc.is_alive() and proc.exitcode not in (0, None):
            job = {**job, "status": "failed", "error": job.get("error") or f"worker exited with code {proc.exitcode}"}
        if job.get("status") == "running" and os.path.exists(os.path.join(self.jobs_dir, job_id, "PAUSE")):
            job = {**job, "status": "paused"}
        return job

    def get(self, job_id, tail=400):
        d = self._dir(job_id)
        job = self._reconcile(job_id, _read_json(os.path.join(d, "job.json"), {}))
        rows = []
        p = os.path.join(d, "progress.jsonl")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                rows = [json.loads(line) for line in f if line.strip()]
        episodes = [r for r in rows if "episode" in r]
        events = [r for r in rows if "event" in r]
        curve, window = [], []
        for r in episodes:
            window.append(r)
            window = window[-50:]
            if r["done"] % max(1, len(episodes) // 200 or 1) == 0 or r is episodes[-1]:
                curve.append({"episode": r["done"], "success_rate": sum(x["success"] for x in window) / len(window),
                              "avg_return": sum(x["return"] for x in window) / len(window)})
        log = ""
        for name in ("log.txt", "hrl_train.log"):
            lp = os.path.join(d, name)
            if os.path.exists(lp):
                with open(lp, encoding="utf-8", errors="replace") as f:
                    log += f.read()[-4000:]
        last = episodes[-1] if episodes else None
        return {**job, "progress": {"done": last["done"] if last else 0,
                                    "total": last["total"] if last else job.get("request", {}).get("episodes"),
                                    "last": last, "curve": curve, "recent": episodes[-tail:][-20:]},
                "events": events, "log_tail": log}

    def control(self, job_id, action):
        d = self._dir(job_id)
        job = _read_json(os.path.join(d, "job.json"), {})
        if job.get("status") not in ("queued", "running"):
            raise ValueError(f"Job is {job.get('status')}; cannot {action}")
        flag = {"pause": "PAUSE", "cancel": "CANCEL"}.get(action)
        if action == "resume":
            try:
                os.remove(os.path.join(d, "PAUSE"))
            except FileNotFoundError:
                pass
        elif flag:
            open(os.path.join(d, flag), "w").close()
            fam = (job.get("request") or {}).get("family")
            proc = self.procs.get(job_id)
            if action == "cancel" and fam == "hrl" and proc is not None and proc.is_alive():
                proc.terminate()                    # HRL trainer has no cooperative stop hook
                _update(d, status="cancelled", finished_at=_now())
            elif action == "pause" and fam == "hrl":
                os.remove(os.path.join(d, flag))
                raise ValueError("HRL jobs cannot be paused; cancel instead")
        else:
            raise ValueError("action must be pause, resume or cancel")
        return self.get(job_id)

    def candidates(self):
        base = os.path.join(EXPERIMENTS_DIR, "checkpoints")
        out = []
        for name in sorted(os.listdir(base)):
            d = os.path.join(base, name)
            metas = [f for f in os.listdir(d) if f.endswith("_robot_1.json")] if os.path.isdir(d) else []
            meta = _read_json(os.path.join(d, metas[0])) if metas else _read_json(os.path.join(d, "hrl_meta.json"))
            if not isinstance(meta, dict):
                continue
            reports = []
            for f in sorted(os.listdir(os.path.join(EXPERIMENTS_DIR, "eval"))):
                if f.endswith(".json") and f"__{name}__" in f:
                    reports.append(f"eval/{f}")
            out.append({"name": name, "path": f"checkpoints/{name}", "algorithm": meta.get("algorithm"),
                        "encoder": meta.get("encoder"), "num_robots": meta.get("num_robots", 2 if "robot_2" in str(os.listdir(d)) else 1),
                        "training_episodes": meta.get("training_episodes"), "training_seed": meta.get("training_seed"),
                        "reports": reports})
        return out
