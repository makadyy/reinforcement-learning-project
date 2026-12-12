"""WAV loading / writing, resampling to 16 kHz mono, and energy-based endpointing."""
from __future__ import annotations

import io
import wave
from math import gcd

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

SAMPLE_RATE = 16000
MAX_SECONDS = 8.0
MIN_SPEECH_SECONDS = 0.15


class AudioError(ValueError):
    """Input audio is unusable (bad format, empty, silent, too long)."""


def _to_float(data: np.ndarray) -> np.ndarray:
    if data.dtype == np.uint8:
        return (data.astype(np.float32) - 128.0) / 128.0
    if data.dtype == np.int16:
        return data.astype(np.float32) / 32768.0
    if data.dtype == np.int32:
        return data.astype(np.float32) / 2147483648.0
    if np.issubdtype(data.dtype, np.floating):
        return data.astype(np.float32)
    raise AudioError(f"Unsupported WAV sample type {data.dtype}.")


def resample(x: np.ndarray, sr_in: int, sr_out: int = SAMPLE_RATE) -> np.ndarray:
    if sr_in == sr_out:
        return x.astype(np.float32)
    g = gcd(int(sr_in), int(sr_out))
    return resample_poly(x, sr_out // g, sr_in // g).astype(np.float32)


def read_wav_bytes(raw: bytes) -> tuple[np.ndarray, int]:
    """Decode WAV bytes -> (float32 mono signal at 16 kHz, original sample rate)."""
    if not raw or len(raw) < 44:
        raise AudioError("Empty or truncated WAV file.")
    try:
        sr, data = wavfile.read(io.BytesIO(raw))
    except Exception as e:  # scipy raises ValueError / struct.error on garbage
        raise AudioError(f"Not a readable PCM WAV file: {e}") from None
    x = _to_float(np.asarray(data))
    if x.ndim == 2:
        x = x.mean(axis=1)
    if x.size == 0:
        raise AudioError("WAV file contains no samples.")
    if x.size / sr > MAX_SECONDS:
        raise AudioError(f"Recording is longer than {MAX_SECONDS:g} s; record one short command.")
    if not np.all(np.isfinite(x)):
        raise AudioError("WAV contains non-finite samples.")
    return resample(x, int(sr)), int(sr)


def read_wav(path) -> np.ndarray:
    with open(path, "rb") as f:
        return read_wav_bytes(f.read())[0]


def wav_bytes(x: np.ndarray, sr: int = SAMPLE_RATE) -> bytes:
    """float signal -> 16-bit PCM mono WAV bytes."""
    pcm = np.clip(np.asarray(x, dtype=np.float64), -1.0, 1.0)
    pcm = (pcm * 32767.0).astype(np.int16)
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return out.getvalue()


def write_wav(path, x: np.ndarray, sr: int = SAMPLE_RATE) -> None:
    with open(path, "wb") as f:
        f.write(wav_bytes(x, sr))


def endpoint(x: np.ndarray, sr: int = SAMPLE_RATE, pad: float = 0.1) -> np.ndarray:
    """Trim leading/trailing silence with a frame-energy detector.

    Threshold = max(noise floor (10th percentile) + 9 dB, loudest frame - 38 dB). Raises AudioError when
    no frame is above both the threshold and an absolute floor (~ -55 dBFS), i.e. the input is silence.
    """
    n, h = int(0.025 * sr), int(0.010 * sr)
    if x.size < n:
        raise AudioError("Recording is too short.")
    count = 1 + (x.size - n) // h
    idx = np.arange(n)[None, :] + h * np.arange(count)[:, None]
    rms = np.sqrt(np.mean(x[idx] ** 2, axis=1) + 1e-12)
    db = 20 * np.log10(rms)
    thr = max(np.percentile(db, 10) + 9.0, db.max() - 38.0, -55.0)
    active = np.nonzero(db > thr)[0]
    if active.size == 0:
        raise AudioError("No speech detected (the recording is silent).")
    start = max(0, active[0] * h - int(pad * sr))
    end = min(x.size, active[-1] * h + n + int(pad * sr))
    seg = x[start:end]
    if (active[-1] - active[0] + 1) * h / sr < MIN_SPEECH_SECONDS:
        raise AudioError("Speech segment is too short; say the full command.")
    return seg
