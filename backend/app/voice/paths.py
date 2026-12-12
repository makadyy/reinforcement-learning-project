"""Default on-disk locations for the voice recognizer.

* Real (human) recordings live in backend/data/voice/recordings/<label>/*.wav (+ manifest.json).
* Trained, versioned models live in backend/data/voice/models/<model_id>/ (no audio inside).
* The synthetic TTS smoke-test set is kept OUT of backend/data on purpose:
    - it must never be mixed with real recordings, and
    - tools/protection_manifest.py treats every audio file under backend/data as a protected asset,
      so generated WAVs there would make `protection_manifest.py verify` fail.
"""
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[2]
VOICE_DATA = BACKEND / "data" / "voice"
RECORDINGS = VOICE_DATA / "recordings"
MODELS = VOICE_DATA / "models"
SYNTHETIC_SMOKE = BACKEND / "results" / "voice_synthetic_smoke_test" / "recordings"
