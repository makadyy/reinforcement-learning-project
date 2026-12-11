"""Create or verify the OMNISTOCK protected-component manifest.

Protected components (MASTER DIRECTIVE §1):
  * audio / voice subsystem files: byte-identical SHA-256
  * warehouse geometry: layout.py byte-identical SHA-256 plus a value-level dump of
    every protected coordinate, and the difficulty / battery constants that must
    not be silently changed.

Usage (from backend/):
    python tools/protection_manifest.py create   # writes docs/engineering/protected_manifest.json
    python tools/protection_manifest.py verify   # exits 1 on any difference
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
ROOT = BACKEND.parent
sys.path.insert(0, str(BACKEND))

MANIFEST = ROOT / "docs" / "engineering" / "protected_manifest.json"

AUDIO_FILES = [
    "backend/app/assistant/__init__.py",
    "backend/app/assistant/commands.py",
    "backend/app/extensions/voice_tts.py",
    "frontend/src/components/sound.tsx",
    "frontend/src/pages/Voice.tsx",
    "frontend/src/voice/commentary.ts",
    "frontend/src/voice/prefs.ts",
    "frontend/src/voice/scheduler.ts",
    "frontend/src/voice/tts.ts",
]
AUDIO_EXTENSIONS = {".mp3", ".wav", ".ogg", ".m4a", ".webm", ".flac", ".aac"}
GEOMETRY_FILES = ["backend/app/environment/layout.py"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audio_assets():
    found = []
    for folder in ("frontend/src", "frontend/public", "backend/app", "backend/data"):
        base = ROOT / folder
        if base.exists():
            found += [p for p in base.rglob("*") if p.suffix.lower() in AUDIO_EXTENSIONS]
    return sorted(str(p.relative_to(ROOT)).replace("\\", "/") for p in found)


def geometry_values():
    from app.environment import layout
    from app.environment.env import BATTERY, DIFFICULTY, BASE_DEADLINE_SLACK, MAX_CONCURRENT_EVENTS
    return {
        "layout_id": layout.LAYOUT_ID,
        "width": layout.W,
        "height": layout.H,
        "grid": list(layout.GRID),
        "shelves": sorted([list(c) for c in layout.SHELVES]),
        "pickups": [list(c) for c in layout.PICKUPS],
        "deliveries": [list(c) for c in layout.DELIVERIES],
        "chargers": [list(c) for c in layout.CHARGERS],
        "robot_starts": {k: list(v) for k, v in layout.ROBOT_STARTS.items()},
        "forklift_patrols": {k: [list(c) for c in v] for k, v in layout.PATROLS.items()},
        "moves": {str(k): list(v) for k, v in layout.MOVES.items()},
        # Not geometry, but directive §7: battery/difficulty must not change silently.
        "difficulty": DIFFICULTY,
        "battery": BATTERY,
        "base_deadline_slack": BASE_DEADLINE_SLACK,
        "max_concurrent_events": MAX_CONCURRENT_EVENTS,
    }


def build():
    files = {}
    for rel in AUDIO_FILES + audio_assets():
        files[rel] = sha256(ROOT / rel)
    geometry = {rel: sha256(ROOT / rel) for rel in GEOMETRY_FILES}
    return {"audio_voice_sha256": files, "geometry_file_sha256": geometry,
            "geometry_values": geometry_values()}


def main(argv):
    mode = argv[1] if len(argv) > 1 else "verify"
    current = build()
    if mode == "create":
        if MANIFEST.exists() and "--force" not in argv:
            print(f"Refusing to overwrite existing baseline {MANIFEST}; pass --force.")
            return 2
        MANIFEST.parent.mkdir(parents=True, exist_ok=True)
        MANIFEST.write_text(json.dumps(current, indent=2, sort_keys=True), encoding="utf-8")
        print(f"Wrote baseline: {len(current['audio_voice_sha256'])} audio/voice files, "
              f"{len(current['geometry_file_sha256'])} geometry files -> {MANIFEST}")
        return 0
    baseline = json.loads(MANIFEST.read_text(encoding="utf-8"))
    problems = []
    for section in ("audio_voice_sha256", "geometry_file_sha256"):
        for rel, digest in baseline[section].items():
            now = current[section].get(rel)
            if now != digest:
                problems.append(f"{section}: {rel} baseline={digest} now={now}")
        for rel in set(current[section]) - set(baseline[section]):
            problems.append(f"{section}: new protected file appeared: {rel}")
    if current["geometry_values"] != baseline["geometry_values"]:
        for key in baseline["geometry_values"]:
            if current["geometry_values"].get(key) != baseline["geometry_values"][key]:
                problems.append(f"geometry_values: {key} changed")
    if problems:
        print("PROTECTION CHECK FAILED")
        print("\n".join(problems))
        return 1
    print(f"PROTECTION CHECK PASSED: {len(baseline['audio_voice_sha256'])} audio/voice files identical, "
          f"layout.py identical, 16x16 geometry + battery/difficulty values identical.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
