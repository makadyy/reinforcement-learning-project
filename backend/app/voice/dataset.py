"""Labelled voice-sample store: <root>/<label>/*.wav + <root>/manifest.json.

manifest.json = {"dataset_kind": ..., "format": {...}, "samples": [
    {"id", "path" (relative, posix), "label", "speaker", "split" (train|validation|test|null), "sha256",
     "duration_s", "source", "created_at", ...}]}

Splits are deterministic. An explicit per-sample split is kept; otherwise samples are split BY SPEAKER
(speakers ordered by SHA-256 of their id: ~20 % test, ~20 % validation, rest train) when there are at least
three speakers, so test speakers are never heard during training. With fewer speakers the split falls back
to a per-utterance hash and the evaluation report states that it is speaker-dependent.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
import uuid
from pathlib import Path

from . import audio
from .vocabulary import LABELS, OOV_LABEL

REAL = "real_recordings"
SYNTHETIC = "synthetic_tts_smoke_test"
SPLITS = ("train", "validation", "test")
SPEAKER_RE = re.compile(r"^[A-Za-z0-9_-]{1,40}$")
_lock = threading.Lock()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(root) -> dict:
    p = Path(root) / "manifest.json"
    if not p.exists():
        return {"dataset_kind": REAL, "format": {"sample_rate": 16000, "channels": 1, "sample_width_bits": 16},
                "samples": []}
    return json.loads(p.read_text(encoding="utf-8"))


def save_manifest(root, manifest: dict) -> None:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    tmp = root / f"manifest.{uuid.uuid4().hex}.tmp"
    tmp.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    tmp.replace(root / "manifest.json")


def add_sample(root, label: str, speaker: str, wav: bytes, *, split: str | None = None,
               source: str = "api_upload", dataset_kind: str = REAL, extra: dict | None = None) -> dict:
    """Validate, convert to 16 kHz mono 16-bit, store and register one labelled recording."""
    if label not in LABELS and label != OOV_LABEL:
        raise ValueError(f"Unknown label '{label}'.")
    if not SPEAKER_RE.match(speaker or ""):
        raise ValueError("Speaker id must be 1-40 characters: letters, digits, '_' or '-'.")
    if split is not None and split not in SPLITS:
        raise ValueError("split must be train, validation or test")
    x, sr_in = audio.read_wav_bytes(wav)
    audio.endpoint(x)                                     # reject silent / unusable takes up front
    data = audio.wav_bytes(x)
    root = Path(root)
    with _lock:
        manifest = load_manifest(root)
        kinds = {manifest.get("dataset_kind"), dataset_kind}
        if manifest["samples"] and len(kinds) > 1:
            raise ValueError(f"This store holds '{manifest.get('dataset_kind')}' data; refusing to mix in "
                             f"'{dataset_kind}' samples.")
        manifest["dataset_kind"] = dataset_kind
        sid = uuid.uuid4().hex[:12]
        rel = f"{label}/{speaker}_{sid}.wav"
        (root / label).mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(data)
        entry = {"id": sid, "path": rel, "label": label, "speaker": speaker, "split": split,
                 "sha256": sha256_bytes(data), "duration_s": round(x.size / audio.SAMPLE_RATE, 3),
                 "original_sample_rate": sr_in, "source": source,
                 "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"), **(extra or {})}
        manifest["samples"].append(entry)
        save_manifest(root, manifest)
    return entry


def _h(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def assign_splits(samples: list[dict]) -> tuple[list[dict], str]:
    """Return (samples with a concrete split, strategy)."""
    speakers = sorted({s["speaker"] for s in samples if not s.get("split")}, key=_h)
    out = []
    if all(s.get("split") for s in samples):
        strategy = "explicit_manifest_split"
    elif len(speakers) >= 3:
        n = len(speakers)
        n_test = max(1, round(0.2 * n)); n_val = max(1, round(0.2 * n))
        role = {sp: ("test" if i < n_test else "validation" if i < n_test + n_val else "train")
                for i, sp in enumerate(speakers)}
        strategy = "by_speaker_sha256"
    else:
        role = None
        strategy = "per_utterance_sha256 (speaker-dependent: fewer than 3 speakers)"
    for s in samples:
        split = s.get("split")
        if not split:
            if role is not None:
                split = role[s["speaker"]]
            else:
                b = int(_h(s["id"]), 16) % 10
                split = "test" if b < 2 else "validation" if b < 4 else "train"
        out.append({**s, "split": split})
    return out, strategy


def load_split(root, verify: bool = True):
    """Read every registered sample. Returns (dict split -> list[(label, speaker, signal)], info)."""
    root = Path(root)
    manifest = load_manifest(root)
    samples, strategy = assign_splits(manifest["samples"])
    data = {k: [] for k in SPLITS}
    bad = []
    for s in samples:
        p = root / s["path"]
        if not p.exists() or (verify and sha256_file(p) != s["sha256"]):
            bad.append(s["path"])
            continue
        data[s["split"]].append((s["label"], s["speaker"], audio.read_wav(p)))
    info = {"root": str(root), "dataset_kind": manifest.get("dataset_kind", REAL), "split_strategy": strategy,
            "integrity_failures": bad,
            "counts": {k: len(v) for k, v in data.items()},
            "speakers": {k: sorted({sp for _, sp, _ in v}) for k, v in data.items()},
            "per_label": {k: {lab: sum(1 for l, _, _ in v if l == lab) for lab in sorted({l for l, _, _ in v})}
                          for k, v in data.items()},
            "manifest_sha256": sha256_bytes(json.dumps(manifest["samples"], sort_keys=True).encode())}
    return data, info


def summary(root) -> dict:
    manifest = load_manifest(root)
    per = {}
    for s in manifest["samples"]:
        per.setdefault(s["label"], 0)
        per[s["label"]] += 1
    return {"dataset_kind": manifest.get("dataset_kind", REAL), "samples": len(manifest["samples"]),
            "speakers": sorted({s["speaker"] for s in manifest["samples"]}), "per_label": per}
