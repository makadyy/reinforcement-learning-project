"""OMNI voice-command recognition with traditional ML (no neural networks, no cloud).

Pipeline:  16 kHz mono WAV -> energy endpointing -> pre-emphasis -> 25 ms Hamming frames (10 ms hop)
           -> 26-band mel filterbank -> log -> DCT -> 13 MFCC (c0 = log energy) + deltas + delta-deltas (39-d)
           -> per-utterance CMVN -> one left-to-right diagonal-covariance GMM-HMM per command class
           (Baum-Welch / EM, log-space forward-backward, Viterbi) + a background GMM for rejection.

Modules:
  audio.py     WAV I/O, resampling, endpointing
  features.py  MFCC + deltas
  hmm.py       DiagGMMHMM (forward / backward / Viterbi / Baum-Welch), k-means init
  vocabulary.py  command classes -> canonical text for app/assistant/commands.py
  dataset.py   labelled sample store + manifest + deterministic speaker split
  recognizer.py  per-class models, rejection, calibration, evaluation, versioned artifacts
  synthetic.py   clearly-labelled synthetic TTS smoke-test set (SAPI5, offline)
  cli.py       python -m app.voice.cli train|eval|recognize|synth-smoke|status
"""
