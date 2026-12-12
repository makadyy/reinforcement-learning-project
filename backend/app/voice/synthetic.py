"""Synthetic TTS smoke-test set (dataset_kind = "synthetic_tts_smoke_test").

Generated fully offline with the same engine the project uses for spoken feedback (Windows SAPI5 over COM).
Variation: both installed SAPI voices x 5 pitch offsets ("pseudo-speakers") x 3 speaking rates x noise
(clean / white 20 dB / pink 12 dB SNR) x random gain and leading/trailing silence.

Purpose: exercise MFCC -> GMM-HMM -> rejection -> API end to end. It is NOT real speech and NOT evidence that
the recognizer works for people; every model/report built from it carries dataset_kind + a disclaimer.
Split is explicit and by pseudo-speaker; note that test pseudo-speakers share the two underlying SAPI voices
with training (only pitch differs), so held-out numbers here are optimistic even as a synthetic benchmark.
"""
from __future__ import annotations

import os
import tempfile
import time
import uuid
from pathlib import Path

import numpy as np

from . import audio
from .dataset import SYNTHETIC, save_manifest, sha256_bytes
from .vocabulary import COMMANDS, OOV_LABEL, OOV_PHRASES

PITCH_SPLITS = {  # pitch offset (SAPI absmiddle, -10..10) -> split
    -6: "train", 0: "train", 6: "train", -3: "validation", 3: "test",
}
VOICE_SPLIT_OVERRIDE = {("zira", -3): "test", ("zira", 3): "validation"}   # each split gets both voices
CMD_VARIANTS = ((-2, "clean", None), (0, "white", 20.0), (3, "pink", 12.0))
OOV_VARIANTS = ((-1, "clean", None), (2, "white", 15.0))


def _noise(kind: str, n: int, rng) -> np.ndarray:
    w = rng.standard_normal(n)
    if kind == "pink":                                   # 1/f via spectral shaping
        f = np.fft.rfft(w)
        scale = 1 / np.sqrt(np.maximum(np.arange(f.size), 1))
        w = np.fft.irfft(f * scale, n)
    return w / (np.std(w) + 1e-12)


def _degrade(x, kind, snr, rng):
    x = x / (np.max(np.abs(x)) + 1e-9) * rng.uniform(0.3, 0.8)
    pre, post = (np.zeros(int(rng.uniform(0.05, 0.35) * audio.SAMPLE_RATE)) for _ in range(2))
    x = np.concatenate([pre, x, post])
    if kind != "clean":
        p_sig = np.mean(x[x != 0] ** 2) if np.any(x != 0) else 1e-6
        x = x + _noise(kind, x.size, rng) * np.sqrt(p_sig / 10 ** (snr / 10))
    else:
        x = x + 1e-4 * rng.standard_normal(x.size)       # tiny dither so silence is not digital zero
    return np.clip(x, -1, 1)


class _Sapi:
    def __init__(self):
        import pythoncom
        import win32com.client
        pythoncom.CoInitialize()
        self.w = win32com.client
        self.v = win32com.client.Dispatch("SAPI.SpVoice")
        toks = self.v.GetVoices()
        self.voices = {toks.Item(i).GetDescription().split()[1].lower(): toks.Item(i) for i in range(toks.Count)}

    def speak(self, voice: str, text: str, rate: int, pitch: int) -> np.ndarray:
        path = os.path.join(tempfile.gettempdir(), f"omni_voice_synth_{uuid.uuid4().hex}.wav")
        stream = self.w.Dispatch("SAPI.SpFileStream")
        fmt = self.w.Dispatch("SAPI.SpAudioFormat")
        fmt.Type = 18                                   # SAFT16kHz16BitMono
        stream.Format = fmt
        stream.Open(path, 3)
        self.v.AudioOutputStream = stream
        self.v.Voice = self.voices[voice]
        self.v.Rate = rate
        self.v.Speak(f'<pitch absmiddle="{pitch}">{text}</pitch>', 8)   # SVSFIsXML
        stream.Close()
        self.v.AudioOutputStream = None
        try:
            return audio.read_wav(path)
        finally:
            os.remove(path)


def generate(out_root, seed: int = 7, progress=print) -> dict:
    out_root = Path(out_root)
    if (out_root / "manifest.json").exists():
        raise FileExistsError(f"{out_root} already has a manifest; delete the folder or choose another --out.")
    sapi = _Sapi()
    voices = [v for v in ("david", "zira") if v in sapi.voices] or list(sapi.voices)[:2]
    rng = np.random.default_rng(seed)
    samples = []

    def put(label, phrase, voice, pitch, rate, kind, snr, split):
        x = _degrade(sapi.speak(voice, phrase, rate, pitch), kind, snr, rng)
        data = audio.wav_bytes(x)
        sid = uuid.uuid4().hex[:12]
        speaker = f"sapi_{voice}_p{pitch:+d}"
        rel = f"{label}/{speaker}_{sid}.wav"
        (out_root / label).mkdir(parents=True, exist_ok=True)
        (out_root / rel).write_bytes(data)
        samples.append({"id": sid, "path": rel, "label": label, "speaker": speaker, "split": split,
                        "sha256": sha256_bytes(data), "duration_s": round(x.size / audio.SAMPLE_RATE, 3),
                        "source": "synthetic_sapi5_tts", "tts_voice": voice, "tts_rate": rate, "tts_pitch": pitch,
                        "noise": kind, "snr_db": snr, "phrase": phrase,
                        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S")})

    total = len(voices) * len(PITCH_SPLITS) * (len(COMMANDS) * len(CMD_VARIANTS))
    done = 0
    for voice in voices:
        for pitch, split in PITCH_SPLITS.items():
            split = VOICE_SPLIT_OVERRIDE.get((voice, pitch), split)
            for cmd in COMMANDS:
                for rate, kind, snr in CMD_VARIANTS:
                    put(cmd.label, cmd.phrase, voice, pitch, rate, kind, snr, split)
                    done += 1
            if split != "train":
                for phrase in OOV_PHRASES:
                    for rate, kind, snr in OOV_VARIANTS:
                        put(OOV_LABEL, phrase, voice, pitch, rate, kind, snr, split)
            progress(f"  {voice} pitch {pitch:+d} ({split}): {done}/{total} command clips")
    manifest = {"dataset_kind": SYNTHETIC,
                "note": "SYNTHETIC TTS SMOKE TEST - not real human speech; never cite as recognition accuracy.",
                "generator": {"engine": "Windows SAPI5 (offline)", "voices": voices, "pitch_splits": PITCH_SPLITS,
                              "voice_split_override": {f"{k[0]}:{k[1]}": v for k, v in VOICE_SPLIT_OVERRIDE.items()},
                              "command_variants": CMD_VARIANTS, "oov_variants": OOV_VARIANTS, "seed": seed},
                "format": {"sample_rate": 16000, "channels": 1, "sample_width_bits": 16},
                "samples": samples}
    save_manifest(out_root, manifest)
    return {"root": str(out_root), "samples": len(samples)}
