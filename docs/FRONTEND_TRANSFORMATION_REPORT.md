> Historical visual audit: this report describes the pre-16x16 frontend snapshot. Capture fresh screenshots after migration before treating its build or visual claims as current.

# Frontend Transformation Report

Spec: `design/OMNISTOCK_VISUAL_REFERENCES/FRONTEND_VISUAL_EXECUTION_PROMPT.md` + images 00–09.
Screenshots (1600×900, live backend, captured from the running app): `docs/screenshots/`.

## Files

**Created**
- `frontend/src/three/RobotModel.tsx` — shared AMR model (shell, light strip, wheels, LiDAR, beacon, package lift, charging rings, crash tilt).
- `frontend/src/three/OmniModel.tsx` — articulated OMNI + `OmniCanvas` (full / bust framing, Bloom).
- `frontend/src/stores/omni.tsx` — OMNI state machine, offline TTS playback, event reactions.
- `frontend/src/components/ui.tsx`, `hud.tsx`, `charts.tsx` — panels, chips, animated numbers, tabs, KPI cards, speech bubble, SVG `GridMap`, event list, bonus tiles, charts.
- `frontend/src/pages/Simulation3D.tsx`, `Simulation2D.tsx`, `Voice.tsx`, `Analytics.tsx`.
- `backend/app/extensions/voice_tts.py` — offline TTS (pyttsx3 / SAPI5 → base64 WAV).
- `docs/FRONTEND_VISUAL_AUDIT.md`, this report, `docs/screenshots/*`.

**Modified**
- `frontend/src/scenes/warehouse/Warehouse3D.tsx` (rewritten: instanced racks, building, reflective floor, hex stations, charger towers, forklifts, blocked cells, interpolated robots, confirmed trails, camera rig).
- `frontend/src/App.tsx`, `main.tsx`, `index.css`, `stores/sim.tsx`, `pages/Dashboard.tsx`, `Training.tsx`, `Other.tsx`.
- `backend/app/main.py` (speak endpoint), `backend/requirements.txt` (+pyttsx3), `frontend/package.json` (+@react-three/postprocessing).

**Removed**: `frontend/src/components/widgets.tsx`, `frontend/src/pages/Simulation.tsx` (superseded).

## Per-page comparison

| Route | Reference | Result | Remaining deviation |
|---|---|---|---|
| `/simulation/3d` | 02 | Title bar + chips, full warehouse twin, tool rail, playback bar w/ deadline dots, mini-map, robot inspector (turntable thumb), events, legend | Real env is 16×16 with the canonical rack manifest → scene reads denser than the reference render |
| `/` | 01 | OMNI + bubble left, KPI cards, 3D hero, training/events/CTA row, fleet cards, algorithm bars | Hero camera angle differs slightly |
| `/simulation/2d` | 03 | Metrics column, controls, SVG grid with shelves/hex badges/robots/trails, event log + legend; works without WebGL | — |
| `/voice` | 04 | 3D OMNI bust, state chips, mic, text command, Enable Audio, bonus tiles | Recognition is the browser recognizer, not GMM-HMM |
| `/analytics` | 05 | Tabs, glowing trend charts with badges, algorithm selector, eval difficulty, colored bars | — |
| (robot model) | 06 | `RobotModel` used in 3D scene + inspector thumb | Simplified geometry vs. render |

## Animation states

- **Robots**: idle breathing beacon, moving (wheel spin, smoothstep interpolation between confirmed snapshots; jumps >2.5 cells snap), carrying (package lift/drop), charging (rings), dead (red flashing beacon), collision (tilt), delivery/finish burst.
- **OMNI**: IDLE, GREETING, LISTENING, THINKING, SPEAKING (mouth driven by real audio RMS, only while audio plays), EXPLAINING, WARNING, CELEBRATING. Reactions come only from real, deduplicated backend events (throttled 4 s; history present at mount ignored).

## Endpoints / events used

- REST `/api/v1/*` (config, layout, state, agents, results, control, command, configure).
- WebSocket `/api/v1/ws`, with REST polling fallback when the socket is rejected.
- New `POST /api/v1/ext/voice_interaction/speak` `{text}` → `{speech_id, text, audio_base64, media_type, sample_rate_hz, duration_seconds}`; 422 empty, 503 TTS unavailable.
- Events: package_picked_up, package_delivered, collision, battery_warning, battery_depleted, deadline_missed, aisle_blocked, charger_outage, event_cleared, episode_start/end, difficulty_changed, reset.

## Build / test results (actual)

- `npx tsc -b` — pass.
- `npx vite build` — pass (large-chunk warning on the 3D bundle).
- No `typecheck` / `check:api` npm scripts exist, no frontend tests, no Playwright — not run.
- Speak endpoint checked with FastAPI TestClient: 200, ~1.3 s WAV.
- Manual run at 1600×900: all routes render with live data (screenshots above).

## Known gaps

- MFCC + GMM-HMM speech recognizer not built (browser recognizer used as text input only).
- Hierarchical RL not built.
- No training-completion events from the backend.
- No `session_id` / `state_version` in the backend contract.
- 3D scene denser than the reference (real layout).
- Bundle size large (three + postprocessing); not code-split further.
- TTS uses Windows SAPI5 via pyttsx3; other OSes need espeak.
