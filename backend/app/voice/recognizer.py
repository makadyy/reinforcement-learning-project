"""Isolated-command recognizer: one left-to-right GMM-HMM per class + a background GMM for rejection.

Decision rule for an utterance with T frames and class log-likelihoods L_c = log P(O | lambda_c):
    margin = (L_best - L_second) / T          (per-frame separation from the runner-up)
    llr    = (L_best - L_background) / T      (per-frame log-likelihood ratio vs. a universal background GMM)
    accepted  <=>  margin >= thr_margin  and  llr >= thr_llr
Thresholds are calibrated on the VALIDATION split only; reported metrics come from the TEST split only.
`confidence` = softmax over per-frame average log-likelihoods (informative only; the decision uses the
thresholds above). Rejected input is never executed: the caller gets a clarification request instead.
"""
from __future__ import annotations

import json
import time
import uuid
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from . import audio, features
from .dataset import REAL, SYNTHETIC, load_split, sha256_file
from .hmm import DiagGMMHMM
from .vocabulary import BY_LABEL, LABELS, OOV_LABEL

FORMAT_VERSION = "omni-gmmhmm-1"
MIN_MARGIN = 0.02
DEFAULT_THRESHOLDS = {"margin": 0.15, "llr": 0.0}
REJECTED = "<rejected>"
SYNTHETIC_DISCLAIMER = ("Trained and evaluated ONLY on synthetic text-to-speech audio generated offline with the "
                        "Windows SAPI5 voices (pitch/rate/noise variation). This is a pipeline smoke test; it is "
                        "NOT evidence of recognition accuracy on real human speech.")


class ArtifactIntegrityError(RuntimeError):
    pass


def _np_default(o):
    if hasattr(o, "item"):
        return o.item()
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")


def dumps(obj) -> str:
    return json.dumps(obj, indent=1, default=_np_default)


@dataclass
class TrainConfig:
    n_states: int = 8
    n_mix: int = 3
    n_iter: int = 20
    ubm_mix: int = 16
    ubm_iter: int = 10
    var_floor: float = 1e-2
    seed: int = 0
    workers: int = 1

    def to_dict(self):
        return asdict(self)


@dataclass
class Recognizer:
    models: dict
    ubm: DiagGMMHMM
    feature_cfg: features.FeatureConfig = field(default_factory=features.FeatureConfig)
    thresholds: dict = field(default_factory=lambda: dict(DEFAULT_THRESHOLDS))
    metadata: dict = field(default_factory=dict)

    @property
    def labels(self):
        return list(self.models)

    def featurize(self, x: np.ndarray) -> np.ndarray:
        return features.extract(audio.endpoint(x, self.feature_cfg.sample_rate), self.feature_cfg)

    def score_features(self, F: np.ndarray):
        scores = {lab: m.score(F) for lab, m in self.models.items()}
        return scores, self.ubm.score(F)

    def decide(self, scores: dict, ubm_ll: float, T: int) -> dict:
        order = sorted(scores, key=lambda k: scores[k], reverse=True)
        best = order[0]
        second = order[1] if len(order) > 1 else None
        per_frame = np.array([scores[k] for k in order]) / T
        finite = np.isfinite(per_frame)
        margin = float(per_frame[0] - per_frame[1]) if second is not None and finite[1] else float("inf")
        llr = float((scores[best] - ubm_ll) / T)
        if not finite[0]:
            margin, llr = float("-inf"), float("-inf")
        z = np.where(finite, per_frame, -1e9)
        p = np.exp(z - z.max()); p /= p.sum()
        accepted = bool(margin >= self.thresholds["margin"] and llr >= self.thresholds["llr"])
        top = [{"label": k, "phrase": BY_LABEL[k].phrase if k in BY_LABEL else k,
                "avg_loglik": round(float(scores[k] / T), 4), "posterior": round(float(p[i]), 4)}
               for i, k in enumerate(order[:3])]
        res = {"label": best, "phrase": BY_LABEL[best].phrase if best in BY_LABEL else best,
               "intent": BY_LABEL[best].intent if best in BY_LABEL else None,
               "confidence": round(float(p[0]), 4), "score_margin": round(margin, 4), "llr": round(llr, 4),
               "frames": int(T), "accepted": accepted, "top": top, "thresholds": dict(self.thresholds)}
        if not accepted:
            res["clarification"] = clarification(top)
        return res

    def recognize_signal(self, x: np.ndarray) -> dict:
        try:
            F = self.featurize(x)
        except audio.AudioError as e:
            return {"label": None, "phrase": None, "intent": None, "confidence": 0.0, "score_margin": None,
                    "llr": None, "frames": 0, "accepted": False, "top": [], "thresholds": dict(self.thresholds),
                    "clarification": f"{e} Please hold the button and say one command clearly.", "error": str(e)}
        scores, ubm_ll = self.score_features(F)
        return self.decide(scores, ubm_ll, len(F))

    def recognize_wav(self, raw: bytes) -> dict:
        x, _ = audio.read_wav_bytes(raw)
        return self.recognize_signal(x)


def clarification(top: list) -> str:
    if not top:
        return "I didn't catch a command. Please say it again."
    cands = " or ".join(f"'{t['phrase']}'" for t in top[:2])
    return f"I'm not confident I understood. Did you mean {cands}? Please repeat the command or type it."


# ---------------------------------------------------------------------- training
def _fit_one(args):
    label, seqs, cfg_dict = args
    cfg = TrainConfig(**cfg_dict)
    m = DiagGMMHMM(cfg.n_states, cfg.n_mix, "left_to_right", var_floor=cfg.var_floor, seed=cfg.seed)
    hist = m.fit(seqs, n_iter=cfg.n_iter)
    return label, m.to_arrays(), hist


def _featurize_split(items, fcfg):
    out, skipped = [], []
    for label, speaker, x in items:
        try:
            out.append((label, speaker, features.extract(audio.endpoint(x), fcfg)))
        except audio.AudioError as e:
            skipped.append({"label": label, "speaker": speaker, "reason": str(e)})
    return out, skipped


def train(data_root, cfg: TrainConfig = TrainConfig(), progress: Optional[Callable[[str, float], None]] = None):
    """Train on the train split, calibrate on validation, evaluate on test. Returns (Recognizer, report, log)."""
    say = progress or (lambda stage, frac: None)
    t0 = time.time()
    say("loading data", 0.02)
    data, info = load_split(data_root)
    if info["integrity_failures"]:
        raise ArtifactIntegrityError(f"{len(info['integrity_failures'])} recordings are missing or fail SHA-256.")
    fcfg = features.FeatureConfig()
    say("extracting MFCC features", 0.08)
    feats, skipped = {}, []
    for split in data:
        feats[split], sk = _featurize_split(data[split], fcfg)
        skipped += [{**s, "split": split} for s in sk]
    by_label = {}
    for lab, _, F in feats["train"]:
        if lab in LABELS:
            by_label.setdefault(lab, []).append(F)
    missing = [lab for lab in LABELS if len(by_label.get(lab, [])) < 2]
    if missing:
        raise ValueError(f"Need at least 2 training recordings for every command; missing/short: {missing}")

    say("training GMM-HMMs (Baum-Welch)", 0.15)
    jobs = [(lab, by_label[lab], cfg.to_dict()) for lab in LABELS]
    models, log = {}, {"em_loglik_history": {}}
    workers = max(1, min(3, int(cfg.workers)))
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_fit_one, jobs))
    else:
        results = []
        for i, j in enumerate(jobs):
            results.append(_fit_one(j))
            say(f"trained {j[0]}", 0.15 + 0.6 * (i + 1) / len(jobs))
    for lab, arrays, hist in results:
        models[lab] = DiagGMMHMM.from_arrays(arrays, "left_to_right", cfg.var_floor)
        log["em_loglik_history"][lab] = hist

    say("training background GMM", 0.78)
    ubm = DiagGMMHMM(1, cfg.ubm_mix, "ergodic", var_floor=cfg.var_floor, seed=cfg.seed)
    log["ubm_loglik_history"] = ubm.fit([F for lab, _, F in feats["train"] if lab in LABELS], n_iter=cfg.ubm_iter)

    rec = Recognizer(models, ubm, fcfg)
    say("calibrating rejection on validation split", 0.85)
    val = _score_items(rec, feats["validation"])
    rec.thresholds, calib = calibrate(val)
    say("evaluating on held-out test split", 0.92)
    test = _score_items(rec, feats["test"])
    report = evaluate(rec, test)
    report.update({"dataset_kind": info["dataset_kind"], "evaluated_on": "test split only (never used for training "
                   "or threshold calibration)", "split_strategy": info["split_strategy"],
                   "calibration": calib, "skipped_unusable_recordings": skipped,
                   "data": {k: info[k] for k in ("counts", "speakers", "per_label", "manifest_sha256", "root")}})
    if info["dataset_kind"] == SYNTHETIC:
        report["disclaimer"] = SYNTHETIC_DISCLAIMER
    log["train_seconds"] = round(time.time() - t0, 1)
    rec.metadata = {"dataset_kind": info["dataset_kind"], "data_info": info, "train_config": cfg.to_dict()}
    return rec, report, log


def _score_items(rec: Recognizer, items):
    out = []
    for lab, speaker, F in items:
        scores, ubm_ll = rec.score_features(F)
        order = sorted(scores, key=lambda k: scores[k], reverse=True)
        T = len(F)
        out.append({"true": lab, "speaker": speaker, "scores": scores, "ubm": ubm_ll, "T": T,
                    "pred": order[0], "margin": (scores[order[0]] - scores[order[1]]) / T,
                    "llr": (scores[order[0]] - ubm_ll) / T})
    return out


def calibrate(val: list):
    """Grid search (margin, llr) thresholds on validation:
       maximise  (correct accepted - wrong accepted) / n_in  -  oov accepted / n_oov ; ties -> stricter."""
    ins = [v for v in val if v["true"] != OOV_LABEL]
    oov = [v for v in val if v["true"] == OOV_LABEL]
    if not ins:
        return dict(DEFAULT_THRESHOLDS), {"status": "uncalibrated_defaults (no validation data)",
                                          "thresholds": dict(DEFAULT_THRESHOLDS)}
    allm = np.array([v["margin"] for v in val]); alll = np.array([v["llr"] for v in val])
    cand_m = np.unique(np.concatenate([[MIN_MARGIN], np.quantile(allm, np.linspace(0, 0.95, 40))]))
    cand_m = cand_m[cand_m >= MIN_MARGIN]
    cand_l = np.unique(np.concatenate([[-np.inf], np.quantile(alll, np.linspace(0, 0.95, 40))]))
    best = None
    for m in cand_m:
        for l in cand_l:
            acc = [(v["margin"] >= m and v["llr"] >= l) for v in ins]
            ca = sum(a and v["pred"] == v["true"] for a, v in zip(acc, ins))
            wa = sum(a and v["pred"] != v["true"] for a, v in zip(acc, ins))
            fa = sum(v["margin"] >= m and v["llr"] >= l for v in oov)
            J = (ca - wa) / len(ins) - (fa / len(oov) if oov else 0.0)
            key = (round(J, 9), m, l if np.isfinite(l) else -1e9)
            if best is None or key > best[0]:
                best = (key, float(m), float(l), ca, wa, fa)
    _, m, l, ca, wa, fa = best
    thr = {"margin": float(max(MIN_MARGIN, m)), "llr": float(l) if np.isfinite(l) else -1e9}
    return thr, {"status": "calibrated_on_validation", "thresholds": thr, "validation_in_vocab": len(ins),
                 "validation_oov": len(oov), "validation_correct_accepted": ca, "validation_wrong_accepted": wa,
                 "validation_oov_accepted": fa,
                 "objective": "(correct_accepted - wrong_accepted)/n_in - oov_accepted/n_oov, ties -> stricter"}


def evaluate(rec: Recognizer, scored: list) -> dict:
    labels = list(rec.models)
    ins = [v for v in scored if v["true"] != OOV_LABEL]
    oov = [v for v in scored if v["true"] == OOV_LABEL]
    thr = rec.thresholds
    cols = labels + [REJECTED]
    decision = {t: {c: 0 for c in cols} for t in labels}
    argmax_cm = {t: {c: 0 for c in labels} for t in labels}
    per = {t: {"n": 0, "argmax_correct": 0, "accepted_correct": 0, "accepted_wrong": 0, "rejected": 0} for t in labels}
    for v in ins:
        acc = v["margin"] >= thr["margin"] and v["llr"] >= thr["llr"]
        t, p = v["true"], v["pred"]
        argmax_cm[t][p] += 1
        decision[t][p if acc else REJECTED] += 1
        d = per[t]
        d["n"] += 1
        d["argmax_correct"] += int(p == t)
        d["accepted_correct"] += int(acc and p == t)
        d["accepted_wrong"] += int(acc and p != t)
        d["rejected"] += int(not acc)
    n = len(ins)
    tot = lambda k: sum(d[k] for d in per.values())
    accepted = tot("accepted_correct") + tot("accepted_wrong")
    oov_fa = sum(v["margin"] >= thr["margin"] and v["llr"] >= thr["llr"] for v in oov)
    return {
        "thresholds": dict(thr),
        "test_in_vocab_utterances": n,
        "test_speakers": sorted({v["speaker"] for v in scored}),
        "accuracy_argmax": round(tot("argmax_correct") / n, 4) if n else None,
        "accuracy_accepted_correct_over_all": round(tot("accepted_correct") / n, 4) if n else None,
        "precision_among_accepted": round(tot("accepted_correct") / accepted, 4) if accepted else None,
        "rejection_rate_in_vocab": round(tot("rejected") / n, 4) if n else None,
        "wrong_accept_rate_in_vocab": round(tot("accepted_wrong") / n, 4) if n else None,
        "test_oov_utterances": len(oov),
        "false_accept_rate_oov": round(oov_fa / len(oov), 4) if oov else None,
        "per_class": per,
        "confusion_matrix_decision": decision,
        "confusion_matrix_argmax": argmax_cm,
    }


# ---------------------------------------------------------------------- artifacts
def new_model_id(dataset_kind: str) -> str:
    tag = {SYNTHETIC: "synthetic", REAL: "real"}.get(dataset_kind, "".join(ch for ch in dataset_kind.split("_")[-1] if ch.isalnum())[:12] or "unknown")
    return f"gmmhmm-{time.strftime('%Y%m%d-%H%M%S')}-{tag}-{uuid.uuid4().hex[:6]}"


def save(rec: Recognizer, report: dict, log: dict, models_root, model_id: Optional[str] = None,
         activate: bool = True) -> Path:
    model_id = model_id or new_model_id(rec.metadata.get("dataset_kind", "unknown"))
    out = Path(models_root) / model_id
    out.mkdir(parents=True, exist_ok=False)
    arrays = {}
    for lab, m in rec.models.items():
        for k, v in m.to_arrays().items():
            arrays[f"{lab}.{k}"] = v
    for k, v in rec.ubm.to_arrays().items():
        arrays[f"__ubm__.{k}"] = v
    np.savez(out / "models.npz", **arrays)
    (out / "eval_report.json").write_text(dumps({"model_id": model_id, **report}), encoding="utf-8")
    (out / "training_log.json").write_text(dumps(log), encoding="utf-8")
    artifacts = {name: sha256_file(out / name) for name in ("models.npz", "eval_report.json", "training_log.json")}
    kind = rec.metadata.get("dataset_kind")
    meta = {
        "format_version": FORMAT_VERSION, "model_id": model_id, "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "dataset_kind": kind, "labels": rec.labels,
        "vocabulary": [{"label": lab, "phrase": BY_LABEL[lab].phrase, "intent": BY_LABEL[lab].intent} for lab in rec.labels],
        "feature_config": rec.feature_cfg.to_dict(), "train_config": rec.metadata.get("train_config"),
        "topology": "left_to_right (self-loop + next), must end in last state; diagonal-covariance GMM emissions",
        "background_model": "1-state GMM (UBM) trained on all training frames, used for the LLR rejection test",
        "thresholds": rec.thresholds, "artifacts_sha256": artifacts,
        "eval_summary": summarize(report),
        **({"disclaimer": SYNTHETIC_DISCLAIMER} if kind == SYNTHETIC else {}),
    }
    (out / "metadata.json").write_text(dumps(meta), encoding="utf-8")
    if activate:
        set_active(models_root, model_id)
    return out


def summarize(report: dict) -> dict:
    keys = ("dataset_kind", "evaluated_on", "split_strategy", "test_in_vocab_utterances", "test_speakers",
            "accuracy_argmax", "accuracy_accepted_correct_over_all", "precision_among_accepted",
            "rejection_rate_in_vocab", "wrong_accept_rate_in_vocab", "test_oov_utterances", "false_accept_rate_oov")
    return {k: report.get(k) for k in keys}


def set_active(models_root, model_id: str):
    p = Path(models_root) / "active.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"model_id": model_id, "activated_at": time.strftime("%Y-%m-%dT%H:%M:%S")}), encoding="utf-8")


def active_model_id(models_root) -> Optional[str]:
    p = Path(models_root) / "active.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8")).get("model_id")


def verify_artifacts(model_dir) -> dict:
    model_dir = Path(model_dir)
    meta = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
    if meta.get("format_version") != FORMAT_VERSION:
        raise ArtifactIntegrityError(f"Unsupported model format {meta.get('format_version')}")
    for name, digest in meta["artifacts_sha256"].items():
        p = model_dir / name
        if not p.exists():
            raise ArtifactIntegrityError(f"Missing artifact {name}")
        if sha256_file(p) != digest:
            raise ArtifactIntegrityError(f"SHA-256 mismatch for {name}")
    return meta


def load(model_dir) -> Recognizer:
    model_dir = Path(model_dir)
    meta = verify_artifacts(model_dir)
    vf = (meta.get("train_config") or {}).get("var_floor", 1e-2)
    with np.load(model_dir / "models.npz", allow_pickle=False) as z:
        arr = {k: z[k] for k in z.files}
    group = lambda prefix: {k.split(".", 1)[1]: v for k, v in arr.items() if k.split(".", 1)[0] == prefix}
    models = {lab: DiagGMMHMM.from_arrays(group(lab), "left_to_right", vf) for lab in meta["labels"]}
    ubm = DiagGMMHMM.from_arrays(group("__ubm__"), "ergodic", vf)
    fcfg = features.FeatureConfig(**meta["feature_config"])
    return Recognizer(models, ubm, fcfg, dict(meta["thresholds"]), meta)


def load_active(models_root) -> Optional[Recognizer]:
    mid = active_model_id(models_root)
    return load(Path(models_root) / mid) if mid else None


def evaluate_saved(model_dir, data_root) -> dict:
    """Re-run the held-out test evaluation of a saved model on a data store."""
    rec = load(model_dir)
    data, info = load_split(data_root)
    items, skipped = _featurize_split(data["test"], rec.feature_cfg)
    rep = evaluate(rec, _score_items(rec, items))
    rep.update({"model_id": rec.metadata.get("model_id"), "dataset_kind": info["dataset_kind"],
                "split_strategy": info["split_strategy"], "evaluated_on": "test split only",
                "skipped_unusable_recordings": skipped})
    if info["dataset_kind"] == SYNTHETIC:
        rep["disclaimer"] = SYNTHETIC_DISCLAIMER
    return rep
