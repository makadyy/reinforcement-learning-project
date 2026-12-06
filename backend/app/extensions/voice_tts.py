"""Offline server-side TTS (API_CONTRACT: POST /api/v1/ext/voice_interaction/speak).

Uses Windows SAPI5 directly over COM (pyttsx3/espeak fallback elsewhere) - no cloud service. Returns real WAV bytes as Base64.
Only the TTS half of the voice extension is implemented; MFCC + GMM-HMM recognition is not.

Quality steps (all local, no new dependencies besides numpy):
  * one fixed voice (OMNI's identity): first installed match of PREFERRED_VOICES;
  * text normalisation so codes like "P2", "Robot #1", "RL", "OMNISTOCK" are pronounced naturally;
  * leading/trailing silence trimmed (lower latency) and loudness normalised (no volume jumps between lines);
  * LRU cache: repeated phrases are returned instantly and never re-synthesised.
"""
import base64, io, math, os, re, tempfile, threading, uuid, wave
from collections import OrderedDict

import numpy as np

PREFERRED_VOICES = ("aria", "jenny", "zira", "hazel", "susan")
DEFAULT_RATE = 172
_lock = threading.Lock()
_cache: "OrderedDict[tuple, dict]" = OrderedDict()
_CACHE_MAX = 96

_RULES = [
    (r"\bOMNISTOCK\b", "Omni-stock"), (r"\bOMNI\b", "Omni"),
    (r"\bRobot\s*#\s*(\d)", r"Robot \1"), (r"\brobot_(\d)", r"Robot \1"), (r"\bR([12])\b", r"Robot \1"),
    (r"\b([PDC])(\d)\b", r"\1 \2"),
    (r"\bRL\b", "R L"), (r"\bBFS\b", "B F S"), (r"\bAMR\b", "A M R"), (r"\bTTS\b", "T T S"),
    (r"\bQ-?\s?[Ll]earning\b", "Q learning"), (r"\bSARSA\b", "Sarsa"), (r"\bKPI\b", "K P I"),
    (r"(\d+(?:\.\d+)?)\s*%", r"\1 percent"), (r"\s+[—–]\s+", ", "), (r"…", "."), (r"[“”\"]", ""),
    (r"\+(\d)", r"plus \1"), (r"(?<![\w.])-(\d)", r"minus \1"),
]


def normalize(text: str) -> str:
    t = " ".join(text.split())
    for pat, rep in _RULES:
        t = re.sub(pat, rep, t)
    return t


def available():
    for mod in ("win32com.client", "pyttsx3"):
        try:
            __import__(mod)
            return True
        except Exception:
            pass
    return False


def _pick_voice(eng):
    voices = eng.getProperty("voices")
    for pref in PREFERRED_VOICES:
        for v in voices:
            if pref in v.name.lower():
                return v
    return voices[0] if voices else None


def _polish(raw: bytes):
    """Trim silence and normalise loudness of a 16-bit WAV."""
    with wave.open(io.BytesIO(raw)) as w:
        sr, ch, sw, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        frames = w.readframes(n)
    if sw != 2:
        return raw, sr, n / sr
    a = np.frombuffer(frames, dtype=np.int16).astype(np.float32)
    mono = a.reshape(-1, ch).mean(axis=1) if ch > 1 else a
    if mono.size:
        thr = max(250.0, 0.02 * float(np.abs(mono).max()))
        idx = np.nonzero(np.abs(mono) > thr)[0]
        if idx.size:
            s, e = max(0, idx[0] - int(0.05 * sr)), min(mono.size, idx[-1] + int(0.12 * sr))
            a = a[s * ch:e * ch]
    rms = float(np.sqrt(np.mean(a ** 2))) if a.size else 0.0
    if rms > 0:
        gain = min(4.0, (0.12 * 32767) / rms)                       # target RMS ≈ -18 dBFS
        peak = float(np.abs(a).max()) * gain
        if peak > 0.95 * 32767:
            gain *= (0.95 * 32767) / peak                           # never clip
        a = a * gain
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(ch); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes(np.clip(a, -32768, 32767).astype(np.int16).tobytes())
    return out.getvalue(), sr, (a.size / ch) / sr


class _Worker:
    """pyttsx3/SAPI5 is COM-based: an engine must be created and used on ONE thread. Calling it from the
    asyncio thread pool (a different thread each time) eventually deadlocks runAndWait. So every synthesis
    runs on a single dedicated thread; if a job ever hangs, that thread is abandoned and a fresh one starts."""

    TIMEOUT = 15.0

    def __init__(self):
        self._q = None
        self._gen = 0
        self._spawn()

    def _spawn(self):
        import queue
        self._gen += 1
        self._q = queue.Queue()
        threading.Thread(target=self._loop, args=(self._q,), name=f"omni-tts-{self._gen}", daemon=True).start()

    @staticmethod
    def _loop(q):
        """Windows: drive SAPI5 directly over COM (SpVoice -> SpFileStream). pyttsx3's runAndWait deadlocks on
        its second save_to_file call, so it is only used as a fallback on other platforms (fresh engine per job)."""
        sapi = None
        try:
            import pythoncom, win32com.client
            pythoncom.CoInitialize()
            sapi = win32com.client.Dispatch("SAPI.SpVoice")
            tokens = sapi.GetVoices()
            names = [tokens.Item(i).GetDescription() for i in range(tokens.Count)]
            for pref in PREFERRED_VOICES:
                hit = next((i for i, n in enumerate(names) if pref in n.lower()), None)
                if hit is not None:
                    sapi.Voice = tokens.Item(hit)
                    break
            voice_name = sapi.Voice.GetDescription()
        except Exception:
            sapi = None
        while True:
            job = q.get()
            if job is None:
                return
            spoken, rate, path, done = job
            try:
                if sapi is not None:
                    import win32com.client
                    stream = win32com.client.Dispatch("SAPI.SpFileStream")
                    stream.Open(path, 3)                                   # SSFMCreateForWrite
                    sapi.AudioOutputStream = stream
                    sapi.Rate = max(-10, min(10, int(math.log(rate / 156.63, 1.11))))   # wpm -> SAPI rate (pyttsx3 formula)
                    sapi.Volume = 100
                    sapi.Speak(spoken, 0)                                  # synchronous
                    stream.Close()
                    sapi.AudioOutputStream = None
                    done["voice"] = voice_name
                else:
                    import pyttsx3
                    eng = pyttsx3.init()
                    v = _pick_voice(eng)
                    if v is not None:
                        eng.setProperty("voice", v.id)
                    eng.setProperty("rate", int(rate)); eng.setProperty("volume", 1.0)
                    eng.save_to_file(spoken, path); eng.runAndWait(); eng.stop()
                    done["voice"] = getattr(v, "name", None)
            except Exception as e:
                done["error"] = e
            finally:
                done["event"].set()

    def run(self, spoken: str, rate: int):
        path = os.path.join(tempfile.gettempdir(), f"omni_{uuid.uuid4().hex}.wav")
        done = {"event": threading.Event()}
        with _worker_lock:
            q = self._q
        q.put((spoken, rate, path, done))
        if not done["event"].wait(self.TIMEOUT):
            with _worker_lock:
                if self._q is q:            # the engine is stuck: abandon that thread, start a new one
                    self._spawn()
            raise TimeoutError("speech engine did not respond")
        if "error" in done:
            raise done["error"]
        try:
            with open(path, "rb") as f:
                return f.read(), done.get("voice")
        finally:
            try: os.remove(path)
            except OSError: pass


_worker_lock = threading.Lock()
_worker = None


def synthesize(text: str, rate: int = DEFAULT_RATE):
    global _worker
    spoken = normalize(text)
    key = (spoken, int(rate))
    with _lock:
        hit = _cache.get(key)
        if hit is not None:
            _cache.move_to_end(key)
            return {**hit, "text": text, "cached": True}
    with _worker_lock:
        if _worker is None:
            _worker = _Worker()
        w = _worker
    raw, voice = w.run(spoken, int(rate))
    data, sr, dur = _polish(raw)
    res = {"speech_id": f"speech_{uuid.uuid4().hex[:10]}", "text": text, "spoken_text": spoken,
           "voice": voice, "audio_base64": base64.b64encode(data).decode(),
           "media_type": "audio/wav", "sample_rate_hz": sr, "duration_seconds": round(dur, 2)}
    with _lock:
        _cache[key] = res
        while len(_cache) > _CACHE_MAX:
            _cache.popitem(last=False)
    return {**res, "cached": False}
