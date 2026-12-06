# OMNISTOCK — Multi-Robot Warehouse RL (branch `omnistock`)

Built from the OMNISTOCK spec (PROJECT_SPEC, ARCHITECTURE, API_CONTRACT, DATA_MODELS, EXPERIMENT_PROTOCOL).
Two AMR robots learn with tabular RL to pick, deliver before deadlines, recharge, and avoid forklifts,
blockages and charger outages. A FastAPI backend runs the env + policies; a React/Three.js dashboard
renders the live 3D digital twin over a WebSocket.

## Run

```bash
# 1) train (≈8 min, 3 algorithms in parallel; checkpoints already committed)
cd backend
pip install -r requirements.txt
python -m app.training.train --episodes 30000

# 2) build the UI once
cd ../frontend && npm install && npm run build

# 3) serve API + UI on http://localhost:8000
cd ../backend && python -m uvicorn app.main:app --port 8000
```

Dev mode: run uvicorn on 8000 and `npm run dev` in `frontend` (Vite on 5173 proxies `/api`).

## What's inside

| Part | Where |
|---|---|
| 12×12 layout `default_12x12_v1`, forklifts, blockages, charger outages, battery, deadlines | `backend/app/environment/` |
| se-1.1 state encoder (7,558,272 states, sparse Q dict), 8 actions with masking | `environment/env.py` |
| Q-Learning, SARSA, Expected SARSA, Ensemble (Q-average + majority vote) | `backend/app/algorithms/agents.py` |
| Training + fixed-seed evaluation (200 seeds × easy/medium/hard) | `backend/app/training/train.py` |
| REST `/api/v1/*` + WebSocket `/api/v1/ws` | `backend/app/main.py`, `services/simulation.py` |
| Dashboard `/`, 3D twin `/simulation/3d`, 2D `/simulation/2d`, `/training`, `/analytics`, OMNI `/voice` | `frontend/src/` |
| Offline TTS for OMNI (SAPI5 over COM, one fixed voice, cached) `POST /api/v1/ext/voice_interaction/speak` | `backend/app/extensions/voice_tts.py` |
| Event-driven commentary + speech scheduler (priorities, cooldowns, dedupe, queue, mute/verbosity) | `frontend/src/voice/`, `stores/omni.tsx` |
| Intelligent episode report `GET /api/v1/report` → `/report` page, spoken end-of-episode summary | `services/reporting.py`, `pages/Report.tsx` |
| Visual audit, transformation report, voice & reporting design (`docs/VOICE_AND_REPORTING.md`), screenshots | `docs/` |

## Results (30k episodes, easy, 2 robots, greedy eval on 200 fixed seeds)

| Agent | Team success | Per-robot success | Avg team reward |
|---|---|---|---|
| Q-Learning | 5% | 28% | 161.8 |
| SARSA | 5% | 26% | 153.1 |
| **Expected SARSA** | **28%** | **47%** | **259.0** |
| Ensemble (Q-avg) | 13% | 28% | 164.4 |
| Ensemble (vote) | 23% | 46% | 259.1 |

Team success needs **both** robots to finish all packages. Medium/hard numbers are in `backend/results/evaluation.json`.

## Bonus / extension status (honest)

- Multi-agent — **partial**: 2 robots, shared policy (independent learners, parameter sharing).
- Online RL — **implemented**: toggle in Simulation Controls; forks the Q-table and keeps updating live.
- Adaptive environment — **implemented**: difficulty moves up/down from the last 5 episodes.
- Hierarchical RL — **not implemented**.
- Voice (MFCC + GMM-HMM) — **not implemented**. The mic button uses the browser speech recognizer only as an input method for the same text commands. OMNI's replies and live commentary use real offline TTS; the browser needs one click before audio can play.

Deviation: frontend API types are hand-written in `src/api/client.ts` instead of generated from OpenAPI.
