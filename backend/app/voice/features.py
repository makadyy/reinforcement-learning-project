"""MFCC front end implemented with numpy/scipy only.

pre-emphasis (0.97) -> 25 ms Hamming frames, 10 ms hop -> |FFT|^2 (512) -> 26 triangular mel filters
-> log -> DCT-II (orthonormal) -> 13 coefficients, c0 replaced by log frame energy -> sinusoidal lifter (22)
-> deltas + delta-deltas (regression window 2) -> 39-d -> per-utterance mean/variance normalisation (CMVN).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.fft import dct

EPS = 1e-10


@dataclass(frozen=True)
class FeatureConfig:
    sample_rate: int = 16000
    pre_emphasis: float = 0.97
    win_s: float = 0.025
    hop_s: float = 0.010
    n_fft: int = 512
    n_filters: int = 26
    n_mfcc: int = 13
    lifter: int = 22
    fmin: float = 20.0
    fmax: float = 7600.0
    delta_window: int = 2
    cmvn: bool = True

    def to_dict(self):
        return asdict(self)


def pre_emphasis(x: np.ndarray, a: float = 0.97) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return x
    return np.append(x[0], x[1:] - a * x[:-1])


def frame_signal(x: np.ndarray, frame_len: int, hop: int) -> np.ndarray:
    if x.size < frame_len:
        x = np.pad(x, (0, frame_len - x.size))
    count = 1 + (x.size - frame_len) // hop
    idx = np.arange(frame_len)[None, :] + hop * np.arange(count)[:, None]
    return x[idx]


def hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=np.float64) / 700.0)


def mel_to_hz(m):
    return 700.0 * (10 ** (np.asarray(m, dtype=np.float64) / 2595.0) - 1.0)


def mel_filterbank(n_filters: int, n_fft: int, sr: int, fmin: float = 0.0, fmax: float | None = None) -> np.ndarray:
    fmax = fmax or sr / 2
    mels = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_filters + 2)
    bins = np.floor((n_fft + 1) * mel_to_hz(mels) / sr).astype(int)
    fb = np.zeros((n_filters, n_fft // 2 + 1))
    for i in range(1, n_filters + 1):
        lo, c, hi = bins[i - 1], bins[i], bins[i + 1]
        c = max(c, lo + 1)
        hi = max(hi, c + 1)
        fb[i - 1, lo:c] = (np.arange(lo, c) - lo) / (c - lo)
        fb[i - 1, c:hi] = (hi - np.arange(c, hi)) / (hi - c)
    return fb


def deltas(feat: np.ndarray, N: int = 2) -> np.ndarray:
    """Regression deltas d_t = sum_n n (c_{t+n} - c_{t-n}) / (2 sum_n n^2), edges replicated."""
    T = feat.shape[0]
    denom = 2 * sum(n * n for n in range(1, N + 1))
    padded = np.pad(feat, ((N, N), (0, 0)), mode="edge")
    out = np.zeros_like(feat, dtype=np.float64)
    for n in range(1, N + 1):
        out += n * (padded[N + n:N + n + T] - padded[N - n:N - n + T])
    return out / denom


def mfcc(x: np.ndarray, cfg: FeatureConfig = FeatureConfig()) -> np.ndarray:
    """Static MFCCs (T, n_mfcc)."""
    sr = cfg.sample_rate
    frame_len, hop = int(round(cfg.win_s * sr)), int(round(cfg.hop_s * sr))
    frames = frame_signal(pre_emphasis(x, cfg.pre_emphasis), frame_len, hop)
    log_energy = np.log(np.sum(frames ** 2, axis=1) + EPS)
    frames = frames * np.hamming(frame_len)[None, :]
    power = (np.abs(np.fft.rfft(frames, n=cfg.n_fft, axis=1)) ** 2) / cfg.n_fft
    fb = mel_filterbank(cfg.n_filters, cfg.n_fft, sr, cfg.fmin, min(cfg.fmax, sr / 2))
    log_mel = np.log(power @ fb.T + EPS)
    cep = dct(log_mel, type=2, axis=1, norm="ortho")[:, :cfg.n_mfcc]
    if cfg.lifter > 0:
        n = np.arange(cfg.n_mfcc)
        cep = cep * (1 + (cfg.lifter / 2.0) * np.sin(np.pi * n / cfg.lifter))[None, :]
    cep[:, 0] = log_energy
    return cep


def extract(x: np.ndarray, cfg: FeatureConfig = FeatureConfig()) -> np.ndarray:
    """39-d observation vectors (T, 3*n_mfcc): MFCC + delta + delta-delta, CMVN-normalised."""
    static = mfcc(x, cfg)
    d1 = deltas(static, cfg.delta_window)
    d2 = deltas(d1, cfg.delta_window)
    feat = np.hstack([static, d1, d2])
    if cfg.cmvn:
        feat = (feat - feat.mean(axis=0)) / np.maximum(feat.std(axis=0), 1e-3)
    return feat
