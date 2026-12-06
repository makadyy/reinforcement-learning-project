"""Offline server-side TTS (API_CONTRACT: POST /api/v1/ext/voice_interaction/speak).

Uses pyttsx3 (Windows SAPI5 / espeak elsewhere) - no cloud service. Returns real WAV bytes as Base64.
Only the TTS half of the voice extension is implemented; MFCC + GMM-HMM recognition is not.
"""
import base64, os, tempfile, threading, uuid, wave

_lock = threading.Lock()


def available():
    try:
        import pyttsx3  # noqa: F401
        return True
    except Exception:
        return False


def synthesize(text: str, rate: int = 178):
    import pyttsx3
    with _lock:
        try:
            import pythoncom
            pythoncom.CoInitialize()
        except Exception:
            pass
        path = os.path.join(tempfile.gettempdir(), f"omni_{uuid.uuid4().hex}.wav")
        eng = pyttsx3.init()
        eng.setProperty("rate", rate)
        for v in eng.getProperty("voices"):
            if "zira" in v.name.lower():
                eng.setProperty("voice", v.id)
        eng.save_to_file(text, path)
        eng.runAndWait()
        eng.stop()
    try:
        with wave.open(path) as w:
            sr, dur = w.getframerate(), w.getnframes() / w.getframerate()
        with open(path, "rb") as f:
            data = f.read()
    finally:
        try: os.remove(path)
        except OSError: pass
    return {"speech_id": f"speech_{uuid.uuid4().hex[:10]}", "text": text, "audio_base64": base64.b64encode(data).decode(),
            "media_type": "audio/wav", "sample_rate_hz": sr, "duration_seconds": round(dur, 2)}
