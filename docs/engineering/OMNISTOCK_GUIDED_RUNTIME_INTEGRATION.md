# OMNISTOCK — Guided Checkpoint Runtime / API / Frontend Integration

Date: 2026-12-11 · Branch: `omnistock-guided-runtime-integration` (from `omnistock-engineering` @ `ec96bcf`)

## What changed and why

| File | Change |
|---|---|
| `backend/app/services/guided_registry.py` (new) | Strict loader for the active se-2.1-guided pair. It resolves manifest paths inside `experiments/omnistock_rl` and blocks path traversal. It checks per-robot SHA-256 (against the metadata and the manifest), the encoder/feature/radix/state-space contract, actions, layout, task allocation and robot id. It checks that the pair agrees on seed, episodes, α, γ and encoder. Pair IDs are enforced, with an exemption only for the hash-pinned pre-pairing `ft51b` pair. The cache is keyed on manifest and file mtimes. Includes `guided_artifacts()` and an explicit `activate_checkpoint` promotion command that accepts dev seeds only. |
| `experiments/omnistock_rl/active_checkpoint.json` (new) | Names `ft51b` as the active checkpoint, using project-relative paths and pinned SHA-256 values. |
| `backend/app/services/simulation.py` | Adds the new agent ID `expected_sarsa_guided`. It is the default only when it validates. The live runtime keeps one `RouteAdvisor` per environment and resets it each episode. Initial and next states come from `ge.observe(...)` (se-2.1 IDs); the legacy se-1.3 path is unchanged. Online learning works for the guided pair using guided next states on an isolated child. Fixed a stale `terminal` variable in the bootstrap loop. `agents_view()` now exposes the encoder, online eligibility and checkpoint metadata. Ensembles still use only the three legacy agents. |
| `backend/app/main.py` | Accepts the new agent ID. `/config` separates the env-native encoder (se-1.3) from the guided policy encoder (se-2.1). `/results` adds `guided_rl` (manifest, training history, evaluation) and keeps the legacy keys. Error messages are now accurate. |
| `backend/app/training/guided_rl.py` | New runs write a shared `policy_pair_id` and `independent_policy: true`. The algorithm, encoder, reward and seeds are unchanged. |
| `backend/tests/test_guided_runtime.py` (new) | 12 tests covering the acceptance gates H1–H7, plus path traversal, promotion and trainer pairing. |
| `backend/tests/test_omnistock_16x16.py` | Two legacy tests now pin `agent` to the legacy policy they test. They had assumed `ensemble` was the default. |
| `frontend/src/api/client.ts`, `stores/sim.tsx` | Types for the guided artifacts and agent metadata. |
| `frontend/src/components/charts.tsx` | Label and colour for the guided policy. `MultiLine` gets optional colours, labels, x-format and domain (backward compatible). |
| `frontend/src/pages/Training.tsx` | New active checkpoint panel: ID, status, encoder, α/γ, Q rows, SHA. Shows the 500-seed held-out results (counts, %, Wilson CIs, agreement) and rolling training success and agreement from `training_history.json`. Legacy charts are labelled "Legacy se-1.3". |
| `frontend/src/pages/Dashboard.tsx` | "Training Progress" is replaced by "Active Policy", which shows the guided checkpoint. The algorithm comparison is labelled legacy. |
| `frontend/src/components/hud.tsx`, `pages/Other.tsx` | Online eligibility now comes from the backend `online_learning_supported` flag, and the text is updated. |

## Verification (all run, exit codes captured)

| Command | Result |
|---|---|
| `cd backend && python -m pytest -q` | **73 passed**, exit 0 |
| `python -m app.training.guided_rl eval --ckpt ../experiments/omnistock_rl/checkpoints/ft51b --start 990000 --n 500 --report ../experiments/omnistock_rl/eval/verification_after_runtime.json` | exit 0. Identical to `final_ft51b.json`: Easy 496/499/496 · Medium 458/482/475 · Hard 404/451/438 (team/R1/R2), with the same failing seeds |
| `cd frontend && npx tsc -b` (the `typecheck` script does not exist; `build` runs `tsc -b`) | exit 0 |
| `cd frontend && npm run build` | exit 0 (chunk-size warning only) |
| `python tools/protection_manifest.py verify` | PASSED |
| Live app (uvicorn + vite) | The default agent is `expected_sarsa_guided`. Three live Easy episodes ran, and all three succeeded with both robots finished. The Training and Dashboard pages render the guided checkpoint. |

`ft51b` SHA-256 values are unchanged: R1 `7ea550f2…e0665`, R2 `73b344b3…eaee25`.

## Remaining limitations

- Online guided RL is **implemented and tested**: updates use se-2.1 states and go to an isolated child, and the frozen `ft51b` hashes do not change. It has only been exercised in tests and short runs, not in long live sessions.
- Legacy se-1.3 checkpoints are not present in `backend/data/checkpoints` in this checkout, so the legacy agents and ensembles show as unavailable, with the reason given.
- The Analytics and Report pages still show legacy se-1.3 evaluation data only.
