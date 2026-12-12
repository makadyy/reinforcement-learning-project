"""Voice recognizer CLI (run from backend/):

  python -m app.voice.cli synth-smoke [--out DIR]                 generate the SYNTHETIC TTS smoke-test set
  python -m app.voice.cli train [--data DIR] [--states 8 --mix 3 --iters 20 --workers 3] [--no-activate]
  python -m app.voice.cli eval [--model ID] [--data DIR]          re-run held-out test evaluation
  python -m app.voice.cli recognize FILE.wav [--model ID]
  python -m app.voice.cli status

--data defaults to the real-recording store backend/data/voice/recordings.
Use --data synthetic for backend/results/voice_synthetic_smoke_test/recordings.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # keep CPU use bounded
    os.environ.setdefault(_v, "1")

import argparse
import json
import sys
import time
from pathlib import Path

from . import dataset, paths, recognizer


def _data_root(arg):
    if arg in (None, "real"):
        return paths.RECORDINGS
    if arg == "synthetic":
        return paths.SYNTHETIC_SMOKE
    return Path(arg)


def _write_status(path, **kw):
    if not path:
        return
    """Best effort: the API may be reading the file (Windows refuses replace while it is open) -> retry."""
    p = Path(path)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(recognizer.dumps({"updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"), **kw}), encoding="utf-8")
    for _ in range(40):
        try:
            tmp.replace(p)
            return
        except PermissionError:
            time.sleep(0.05)


def cmd_train(a):
    root = _data_root(a.data)
    cfg = recognizer.TrainConfig(n_states=a.states, n_mix=a.mix, n_iter=a.iters, ubm_mix=a.ubm_mix,
                                 seed=a.seed, workers=a.workers)
    prog = lambda stage, frac: (_write_status(a.status_file, state="running", stage=stage, progress=round(frac, 3)),
                                print(f"[{frac:5.0%}] {stage}", flush=True))
    try:
        rec, report, log = recognizer.train(root, cfg, prog)
        out = recognizer.save(rec, report, log, Path(a.models), a.model_id, activate=not a.no_activate)
    except Exception as e:
        _write_status(a.status_file, state="failed", error=f"{type(e).__name__}: {e}")
        print(f"TRAINING FAILED: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    summary = recognizer.summarize(report)
    _write_status(a.status_file, state="succeeded", model_id=out.name, eval_summary=summary, progress=1.0)
    print(recognizer.dumps({"model_dir": str(out), "model_id": out.name, "eval_summary": summary,
                      "thresholds": rec.thresholds, **({"disclaimer": report["disclaimer"]} if "disclaimer" in report else {})}))
    return 0


def _model_dir(a):
    mid = a.model or recognizer.active_model_id(a.models)
    if not mid:
        raise SystemExit("No model: train one first or pass --model.")
    return Path(a.models) / mid


def cmd_eval(a):
    print(recognizer.dumps(recognizer.evaluate_saved(_model_dir(a), _data_root(a.data))))
    return 0


def cmd_recognize(a):
    rec = recognizer.load(_model_dir(a))
    res = rec.recognize_wav(Path(a.file).read_bytes())
    res["model_id"] = rec.metadata.get("model_id")
    res["dataset_kind"] = rec.metadata.get("dataset_kind")
    print(recognizer.dumps(res))
    return 0


def cmd_synth(a):
    from . import synthetic
    out = Path(a.out) if a.out else paths.SYNTHETIC_SMOKE
    print(f"Generating SYNTHETIC TTS smoke-test set in {out} (not real speech) ...")
    print(recognizer.dumps(synthetic.generate(out, seed=a.seed)))
    return 0


def cmd_status(a):
    mid = recognizer.active_model_id(a.models)
    st = {"active_model": mid, "real_recordings": dataset.summary(paths.RECORDINGS),
          "synthetic_smoke_test": dataset.summary(paths.SYNTHETIC_SMOKE) if paths.SYNTHETIC_SMOKE.exists() else None}
    if mid:
        meta = recognizer.verify_artifacts(Path(a.models) / mid)
        st["active_model_eval_summary"] = meta["eval_summary"]
        st["active_model_dataset_kind"] = meta["dataset_kind"]
    print(recognizer.dumps(st))
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m app.voice.cli", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", default=str(paths.MODELS))
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data"); t.add_argument("--states", type=int, default=8); t.add_argument("--mix", type=int, default=3)
    t.add_argument("--iters", type=int, default=20); t.add_argument("--ubm-mix", type=int, default=16)
    t.add_argument("--seed", type=int, default=0); t.add_argument("--workers", type=int, default=3)
    t.add_argument("--model-id"); t.add_argument("--no-activate", action="store_true"); t.add_argument("--status-file")
    e = sub.add_parser("eval"); e.add_argument("--model"); e.add_argument("--data")
    r = sub.add_parser("recognize"); r.add_argument("file"); r.add_argument("--model")
    s = sub.add_parser("synth-smoke"); s.add_argument("--out"); s.add_argument("--seed", type=int, default=7)
    sub.add_parser("status")
    a = p.parse_args(argv)
    return {"train": cmd_train, "eval": cmd_eval, "recognize": cmd_recognize, "synth-smoke": cmd_synth,
            "status": cmd_status}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
