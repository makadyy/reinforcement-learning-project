# OMNISTOCK — Multi-Robot Warehouse RL (branch `omnistock`)

Built from the OMNISTOCK spec (PROJECT_SPEC, ARCHITECTURE, API_CONTRACT, DATA_MODELS, EXPERIMENT_PROTOCOL).
Two AMR robots learn with tabular RL to pick, deliver before deadlines, recharge, and avoid forklifts,
blockages and charger outages. A FastAPI backend runs the env + policies; a React/Three.js dashboard
renders the live 3D digital twin over a WebSocket.

## Run

```bash
# 1) train independent robot policies (candidates are evaluated before promotion)
cd backend
pip install -r requirements.txt
python -m app.training.train --episodes 30000 --seed 7 --eval-seeds 200

# 2) build the UI once
cd ../frontend && npm install && npm run build

# 3) serve API + UI on http://localhost:8000
cd ../backend && python -m uvicorn app.main:app --port 8000
```

Dev mode: run uvicorn on 8000 and `npm run dev` in `frontend` (Vite on 5173 proxies `/api`).

## What's inside

| Part | Where |
|---|---|
| 16×16 layout `default_16x16_v1`, forklifts, blockages, charger outages, battery, deadlines | `backend/app/environment/` |
| se-1.3 cooperative state encoder (19 features; theoretical 16.3 trillion sparse state IDs), 8 masked actions | `environment/env.py` |
| Q-Learning, SARSA, Expected SARSA, Ensemble (Q-average + majority vote) | `backend/app/algorithms/agents.py` |
| Training + fixed-seed evaluation (200 seeds × easy/medium/hard) | `backend/app/training/train.py` |
| REST `/api/v1/*` + WebSocket `/api/v1/ws` | `backend/app/main.py`, `services/simulation.py` |
| Dashboard `/`, 3D twin `/simulation/3d`, 2D `/simulation/2d`, `/training`, `/analytics`, OMNI `/voice` | `frontend/src/` |
| Offline TTS for OMNI (SAPI5 over COM, one fixed voice, cached) `POST /api/v1/ext/voice_interaction/speak` | `backend/app/extensions/voice_tts.py` |
| Event-driven commentary + speech scheduler (priorities, cooldowns, dedupe, queue, mute/verbosity) | `frontend/src/voice/`, `stores/omni.tsx` |
| Intelligent episode report `GET /api/v1/report` → `/report` page, spoken end-of-episode summary | `services/reporting.py`, `pages/Report.tsx` |
| Visual audit, transformation report, voice & reporting design (`docs/VOICE_AND_REPORTING.md`), screenshots | `docs/` |

## Results (16x16 / se-1.3)

The prior run with a shared Q-table produced 0% team success and no deliveries from Robot 2 in the held-out evaluation. Those checkpoints use the older se-1.2 encoder and are not loaded by the se-1.3 paired-policy registry. Retrain both robot-specific policies and use the fixed 200-seed evaluation before reporting success. Candidate checkpoints that fail the promotion thresholds remain outside the live registry.

## Bonus / extension status (honest)

- Multi-agent — **partial**: independent per-robot sparse Q-tables, local reward plus shared team signal, teammate-aware state and active target-conflict resolution are implemented. Robust dynamic task allocation and successful multi-seed policy validation remain open.
- Online RL — **partial**: live updates operate on a forked paired Q-Learning / SARSA / Expected-SARSA policy set and save each child's parent lineage. Ensemble online updates are intentionally unsupported. Paired fixed-vs-online empirical evidence is still required.
- Adaptive environment — **partial**: live episode-boundary difficulty adjustment and an adaptive-vs-fixed experiment are implemented; empirical benefit must be established from raw paired multi-seed results.
- Hierarchical RL — **not implemented**.
- Voice (MFCC + GMM-HMM) — **not implemented**. The mic button uses the browser speech recognizer only as an input method for the same text commands. OMNI's replies and live commentary use real offline TTS; the browser needs one click before audio can play.

- Per-episode reports persist as atomic JSON files under `backend/data/reports/`, survive reset/restart, and include per-robot failure cause, step, position, battery and trajectory. The UI exposes report history.
- Old shared se-1.2 checkpoints are deliberately rejected; retraining is mandatory before the online-learning selector becomes available.

Deviation: frontend API types are hand-written in `src/api/client.ts` instead of generated from OpenAPI.
