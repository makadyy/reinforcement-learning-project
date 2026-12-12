"""MFCC + GMM-HMM voice recognizer: math, training round trip, rejection, artifacts, API."""
import io
import itertools
import json
import re
import time
import wave

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from scipy.stats import norm

from app.api import voice_routes
from app.voice import audio, dataset, features, recognizer
from app.voice.hmm import DiagGMMHMM
from app.voice.vocabulary import BY_LABEL, COMMANDS, LABELS

SR = 16000


# ---------------------------------------------------------------------- helpers
def tone_pattern(i: int, speaker: int, take: int) -> np.ndarray:
    """Class i = two-step tone (f1 -> f2) with harmonics; speakers shift pitch/tempo, takes add noise."""
    rng = np.random.default_rng(1000 * i + 10 * speaker + take)
    shift = 1.0 + 0.015 * (speaker - 2)
    f1, f2 = 300 * 1.18 ** i * shift, 300 * 1.18 ** ((7 * i + 3) % 17) * shift
    parts = []
    for f, dur in ((f1, 0.25 * (1 + 0.05 * speaker)), (f2, 0.25)):
        t = np.arange(int(dur * SR)) / SR
        parts.append(sum(np.sin(2 * np.pi * k * f * t) / k for k in (1, 2, 3)) * np.hanning(t.size) ** 0.3)
    sig = np.concatenate([np.zeros(2400), *parts, np.zeros(2400)])
    sig = 0.4 * sig / np.abs(sig).max()
    return sig + 0.01 * rng.standard_normal(sig.size)


def make_store(root, speakers_by_split=None):
    """Tone stand-ins for every command label (pipeline test only - not speech)."""
    speakers_by_split = speakers_by_split or {"train": [0, 1, 2], "validation": [3], "test": [4]}
    for split, spk in speakers_by_split.items():
        for s in spk:
            for i, lab in enumerate(LABELS):
                dataset.add_sample(root, lab, f"tone{s}", audio.wav_bytes(tone_pattern(i, s, 0)), split=split,
                                   source="unit_test_tones", dataset_kind="unit_test_tones")
    return root


def wav_of(x, sr=SR):
    return audio.wav_bytes(x, sr)


@pytest.fixture(scope="module")
def tone_root(tmp_path_factory):
    return make_store(tmp_path_factory.mktemp("tones") / "recordings")


@pytest.fixture(scope="module")
def trained(tone_root, tmp_path_factory):
    cfg = recognizer.TrainConfig(n_states=4, n_mix=1, n_iter=6, ubm_mix=4, ubm_iter=4, workers=1)
    rec, report, log = recognizer.train(tone_root, cfg)
    models_root = tmp_path_factory.mktemp("models")
    out = recognizer.save(rec, report, log, models_root)
    return rec, report, models_root, out


# ---------------------------------------------------------------------- front end
def test_mfcc_shape_and_finite():
    rng = np.random.default_rng(0)
    x = 0.3 * np.sin(2 * np.pi * 440 * np.arange(SR) / SR) + 0.01 * rng.standard_normal(SR)
    F = features.extract(x)
    assert F.shape == (1 + (SR - 400) // 160, 39)
    assert np.all(np.isfinite(F))
    assert np.allclose(F.mean(axis=0), 0, atol=1e-8)            # CMVN
    fb = features.mel_filterbank(26, 512, SR, 20, 7600)
    assert fb.shape == (26, 257) and np.all(fb.sum(axis=1) > 0)
    ramp = np.arange(20, dtype=float)[:, None] * np.array([[1.0, -2.0]])
    d = features.deltas(ramp, 2)
    assert np.allclose(d[2:-2], [[1.0, -2.0]])                    # slope recovered away from the edges


def test_wav_resample_to_16k_mono():
    sr = 44100
    t = np.arange(sr // 2) / sr
    stereo = np.stack([np.sin(2 * np.pi * 300 * t), np.sin(2 * np.pi * 300 * t)], axis=1)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((stereo * 20000).astype(np.int16).tobytes())
    x, sr_in = audio.read_wav_bytes(buf.getvalue())
    assert sr_in == sr and x.ndim == 1 and abs(x.size - SR // 2) <= 1
    with pytest.raises(audio.AudioError):
        audio.read_wav_bytes(b"not a wav file at all, definitely not RIFF....")
    with pytest.raises(audio.AudioError):
        audio.endpoint(np.zeros(SR))


# ---------------------------------------------------------------------- HMM math
def _toy():
    return DiagGMMHMM(2, 2, "ergodic").set_params(
        [0.6, 0.4], [[0.7, 0.3], [0.4, 0.6]], [[0.5, 0.5], [0.9, 0.1]],
        [[[0.0], [1.0]], [[3.0], [4.0]]], [[[1.0], [0.5]], [[1.0], [2.0]]])


def _brute(m, X, end=None):
    def b(j, x):
        return sum(m.weights[j, k] * norm.pdf(x, m.means[j, k, 0], np.sqrt(m.covars[j, k, 0])) for k in range(m.M))
    total, best = 0.0, (-1.0, None)
    for p in itertools.product(range(m.N), repeat=len(X)):
        pr = m.startprob[p[0]] * b(p[0], X[0, 0])
        for t in range(1, len(X)):
            pr *= m.transmat[p[t - 1], p[t]] * b(p[t], X[t, 0])
        if end is not None:
            pr *= end[p[-1]]
        total += pr
        best = max(best, (pr, p))
    return total, best


def test_forward_and_viterbi_match_brute_force():
    m = _toy()
    X = np.array([[0.2], [3.1], [2.5], [0.0]])
    total, (best_p, best_path) = _brute(m, X)
    assert np.isclose(m.score(X), np.log(total), atol=1e-10)
    path, lp = m.viterbi(X)
    assert tuple(path) == best_path == (0, 1, 1, 0)
    assert np.isclose(lp, np.log(best_p), atol=1e-10)
    # forward-backward consistency: sum_j alpha_t(j) beta_t(j) = P(X) for every t
    logB = m.log_emission(X)
    a, b = m.forward(logB), m.backward(logB)
    from app.voice.hmm import logsumexp
    assert np.allclose(logsumexp(a + b, axis=1), np.log(total))


def test_left_to_right_end_constraint():
    m = DiagGMMHMM(3, 1).set_params([1, 0, 0], [[0.5, 0.5, 0], [0, 0.5, 0.5], [0, 0, 1]], np.ones((3, 1)),
                                    [[[0.0]], [[2.0]], [[4.0]]], np.ones((3, 1, 1)), endprob=[0, 0, 1])
    X = np.array([[0.1], [1.9], [2.2], [4.1], [3.8]])
    total, (best_p, best_path) = _brute(m, X, end=m.endprob)
    assert np.isclose(m.score(X), np.log(total))
    path, lp = m.viterbi(X)
    assert tuple(path) == best_path and path[0] == 0 and path[-1] == 2 and np.all(np.diff(path) >= 0)
    assert np.isclose(lp, np.log(best_p))


def test_em_log_likelihood_non_decreasing():
    rng = np.random.default_rng(3)
    seqs = [np.concatenate([rng.normal(0, 1, (rng.integers(12, 25), 3)), rng.normal(4, 1, (rng.integers(12, 25), 3)),
                            rng.normal(-3, 0.5, (rng.integers(12, 25), 3))]) for _ in range(8)]
    m = DiagGMMHMM(3, 2, seed=1)
    hist = m.fit(seqs, n_iter=15, tol=0)
    assert len(hist) >= 3
    assert np.all(np.diff(hist) >= -1e-6 * np.abs(hist[:-1])), hist
    assert hist[-1] > hist[0]
    A = m.transmat                                                 # topology preserved
    assert np.allclose(np.tril(A, -1), 0) and np.allclose(np.triu(A, 2), 0)


# ---------------------------------------------------------------------- training / recognition
def test_train_recognize_round_trip(trained):
    rec, report, _, _ = trained
    assert report["dataset_kind"] == "unit_test_tones"
    assert report["test_speakers"] == ["tone4"]                    # held-out speaker only
    assert report["accuracy_argmax"] >= 0.9
    i = LABELS.index("robot_status")
    res = rec.recognize_wav(wav_of(tone_pattern(i, 4, 7)))         # unseen take of the held-out speaker
    assert res["label"] == "robot_status" and res["intent"] == "status"
    assert sum(sum(row.values()) for row in report["confusion_matrix_decision"].values()) == len(LABELS)
    assert "-tones-" in recognizer.new_model_id("unit_test_tones")          # never tagged "real"


def test_low_confidence_is_rejected(trained):
    rec = trained[0]
    silent = rec.recognize_wav(wav_of(np.zeros(SR)))
    assert silent["accepted"] is False and silent["clarification"]
    strict = recognizer.Recognizer(rec.models, rec.ubm, rec.feature_cfg, {"margin": 1e9, "llr": -1e9})
    r = strict.recognize_wav(wav_of(tone_pattern(LABELS.index("start"), 4, 3)))
    assert r["accepted"] is False and "Did you mean" in r["clarification"]
    # an exact tie between the two best classes can never be accepted (margin 0 < MIN_MARGIN)
    tie = rec.decide({"start": -100.0, "pause": -100.0}, -500.0, 50)
    assert tie["accepted"] is False and tie["score_margin"] == 0
    assert rec.thresholds["margin"] >= recognizer.MIN_MARGIN


def test_artifacts_sha256_verified(trained, tmp_path):
    _, _, models_root, out = trained
    meta = json.loads((out / "metadata.json").read_text())
    assert set(meta["artifacts_sha256"]) == {"models.npz", "eval_report.json", "training_log.json"}
    assert meta["dataset_kind"] == "unit_test_tones" and recognizer.active_model_id(models_root) == out.name
    assert recognizer.load(out).labels == list(LABELS)
    import shutil
    bad = tmp_path / out.name
    shutil.copytree(out, bad)
    raw = bytearray((bad / "models.npz").read_bytes()); raw[-10] ^= 0xFF
    (bad / "models.npz").write_bytes(bytes(raw))
    with pytest.raises(recognizer.ArtifactIntegrityError):
        recognizer.load(bad)


def test_speaker_split_is_deterministic():
    samples = [{"id": f"{s}{k}", "speaker": s, "label": "start"} for s in "abcdefghij" for k in range(3)]
    a, strat = dataset.assign_splits(samples)
    b, _ = dataset.assign_splits(list(reversed(samples)))
    role = lambda rows: {r["speaker"]: r["split"] for r in rows}
    assert strat == "by_speaker_sha256" and role(a) == role(b)
    for sp in "abcdefghij":                                        # one speaker never spans two splits
        assert len({r["split"] for r in a if r["speaker"] == sp}) == 1
    assert {r["split"] for r in a} == {"train", "validation", "test"}


# ---------------------------------------------------------------------- shared command path
def _first_intent(text):
    from app.assistant import commands
    t = re.sub(r"\s+", " ", re.sub(r"[^\w#' ]+", " ", text.lower()).strip())
    return next((it.name for it in commands.INTENTS if re.search(it.pattern, t)), None)


def test_vocabulary_maps_to_existing_command_intents():
    for c in COMMANDS:
        if c.text is not None:
            assert _first_intent(c.text) == c.intent, c


class FakeSim:
    def __init__(self):
        self.status, self.env, self.started = "idle", None, False
        self.config = {"speed": 4.0, "difficulty": "easy", "agent": "q_learning", "online_learning": False,
                       "adaptive_difficulty": False}

    async def start(self):
        self.started, self.status = True, "running"


def test_execute_goes_through_assistant_commands(tmp_path):
    import asyncio
    sim = FakeSim()
    out = asyncio.run(voice_routes.execute_voice_command(BY_LABEL["start"], sim, str(tmp_path)))
    assert sim.started and out["intent"] == "start" and out["reply"].startswith("Simulation started")


# ---------------------------------------------------------------------- API
@pytest.fixture
def client(trained, tone_root, tmp_path):
    _, _, models_root, _ = trained
    calls = []

    async def fake_exec(cmd):
        calls.append(cmd.label)
        return {"reply": f"did {cmd.text}", "action": cmd.intent, "intent": cmd.intent, "ui": None}

    voice_routes.configure(recordings_root=tmp_path / "rec", models_root=models_root, jobs_root=tmp_path / "jobs",
                           synthetic_root=tone_root, train_workers=1)
    app = FastAPI()
    app.include_router(voice_routes.router)
    app.dependency_overrides[voice_routes.get_executor] = lambda: fake_exec
    yield TestClient(app), calls, tmp_path
    voice_routes.cancel_running_jobs()
    voice_routes.configure(**{k: getattr(voice_routes.Settings(), k) for k in
                              ("recordings_root", "models_root", "jobs_root", "synthetic_root", "train_workers")})


def test_api_status_and_samples(client):
    c, _, tmp = client
    st = c.get("/api/v1/voice/status").json()
    assert st["model_loaded"] and st["dataset_kind"] == "unit_test_tones" and len(st["commands"]) == len(LABELS)
    ok = c.post("/api/v1/voice/samples", data={"label": "pause", "speaker": "alice"},
                files={"wav": ("a.wav", wav_of(tone_pattern(1, 0, 9)), "audio/wav")})
    assert ok.status_code == 200, ok.text
    entry = ok.json()["sample"]
    assert (tmp / "rec" / entry["path"]).exists() and entry["label"] == "pause" and entry["speaker"] == "alice"
    assert dataset.load_manifest(tmp / "rec")["samples"][0]["sha256"] == entry["sha256"]
    bad_label = c.post("/api/v1/voice/samples", data={"label": "self_destruct", "speaker": "alice"},
                       files={"wav": ("a.wav", wav_of(tone_pattern(1, 0, 9)), "audio/wav")})
    assert bad_label.status_code == 422
    silent = c.post("/api/v1/voice/samples", data={"label": "pause", "speaker": "alice"},
                    files={"wav": ("a.wav", wav_of(np.zeros(SR)), "audio/wav")})
    assert silent.status_code == 422
    bad_speaker = c.post("/api/v1/voice/samples", data={"label": "pause", "speaker": "../etc"},
                         files={"wav": ("a.wav", wav_of(tone_pattern(1, 0, 9)), "audio/wav")})
    assert bad_speaker.status_code == 422


def test_api_recognize_accepts_and_executes(client):
    c, calls, _ = client
    r = c.post("/api/v1/voice/recognize", files={"wav": ("x.wav", wav_of(tone_pattern(LABELS.index("pause"), 4, 5)), "audio/wav")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["label"] == "pause" and body["intent"] == "pause"
    assert body["accepted"] and body["executed"] and calls == ["pause"]
    assert body["command"]["reply"] == "did pause" and body["score_margin"] >= body["thresholds"]["margin"]


def test_api_recognize_rejects_without_executing(client):
    c, calls, _ = client
    r = c.post("/api/v1/voice/recognize", files={"wav": ("x.wav", wav_of(np.zeros(SR)), "audio/wav")}).json()
    assert r["accepted"] is False and r["executed"] is False and r["command"] is None and r["clarification"]
    assert calls == []
    garbage = c.post("/api/v1/voice/recognize", files={"wav": ("x.wav", b"RIFFnonsense" * 10, "audio/wav")})
    assert garbage.status_code == 422


def test_api_train_job_runs_in_background(client):
    c, _, tmp = client
    r = c.post("/api/v1/voice/train", json={"data": "synthetic", "states": 3, "mix": 1, "iters": 3})
    assert r.status_code == 202, r.text
    job = r.json()["job_id"]
    deadline = time.time() + 240
    while time.time() < deadline:
        st = c.get(f"/api/v1/voice/train/{job}").json()
        if st["state"] != "running":
            break
        time.sleep(1.0)
    assert st["state"] == "succeeded", (st, list((tmp / "jobs").glob("*.log"))[0].read_text())
    assert c.get("/api/v1/voice/status").json()["model_id"] == st["model_id"]
