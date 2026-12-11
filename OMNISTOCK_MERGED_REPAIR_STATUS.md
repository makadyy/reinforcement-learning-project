# OMNISTOCK — V6 Cooperative RL Repair Status

## Scope

This update addresses the failed cooperative 16×16 training run, Robot 2's charger oscillation and zero-delivery behavior, unsafe robot-to-robot occupancy, report loss on reset, and the experiment runner's stale single-Q-table assumptions. It builds on the installed V5 simulation restore; V5 forklift presentation, camera and light restoration are left intact.

## P0 — implemented in the V6 source overlay

- Per-robot failure diagnostics: terminal status, exact failure reason, step, position, energy consumed/charged, start/minimum/end battery, action counts, stalls, coordination yields and a per-tick trajectory.
- Atomic JSON report persistence in `backend/data/reports/`; completed reports survive simulation reset and server restart. `/api/v1/reports` lists recent saved reports; `/api/v1/report?report_id=...` loads a selected historical report. Retention is bounded to 1,000 reports by default.
- Active pickup/delivery target deconfliction whenever both robots enter the same task stage and would pursue the same station. Reassignment emits an event and extends the affected deadline conservatively.
- State encoder upgraded to `se-1.3`: explicit task station and navigation station, battery bands, charging state, previous action, stagnation, teammate sector/stage/battery/status and shared target-conflict signal.
- Battery planning now prices the next station leg plus a safe route to a charger after that station. It no longer demands one full pickup-and-delivery tour on the same battery, which caused Robot 2 to shuttle between the charger and its task.
- Active teammate cells are removed from movement action masks. Defensive same-destination arbitration serializes competing moves, and head-on swaps are cancelled instead of producing robot-robot terminal crashes. Real forklift collisions remain terminal.
- Regression tests cover Pickup/Delivery transitions, charging reserve, duplicate task targets, independent policy updates, report restart persistence, action masks, same-cell arbitration and preservation of forklift collision semantics.

## P1 — implemented in the V6 source overlay, empirical result still pending

- Independent sparse Q-tables for Robot 1 and Robot 2; both receive local reward plus a weighted shared team signal.
- Per-robot epsilon-greedy exploration schedule with a floor and recovery reset on curriculum rollback. Adaptive curriculum promotes only after stable team success and demotes on regression.
- Candidate checkpoints are isolated from production. Promotion requires, on the default 200 fixed held-out Easy seeds, at least 5% team success and at least 10% success for each robot. Thresholds are configurable; rejected candidates are not exposed as trained policies.
- Evaluation artifacts include per-robot success rates and failure outcome counts. Legacy shared se-1.2 checkpoints are rejected; no implicit shared-table fallback is permitted.
- `experiments.py` now trains/loads paired robot policies, keeps online-vs-fixed parent hashes per robot, writes per-robot summaries and saves paired child checkpoints. Adaptive-vs-fixed and multi-seed experiment outputs are preserved as CSV + JSON.

## P2 — status

- Online vs Fixed and Adaptive vs Fixed experiment workflows are implemented for paired policies. Their results must be run and reported; implementation availability is not proof of benefit.
- Learned hierarchical Options / SMDP manager-worker policies are **not implemented**.

## Validation run in the build environment

- Backend pytest suite: **44 passed**.
- `compileall` for backend application and tests: passed.
- Isolated coordination stress: 100 fixed Easy seeds with a deterministic shortest-route test controller and forklifts/events disabled produced zero robot-to-robot terminal collisions and 62% team completion. This is an environment regression test, not an RL policy benchmark; 38% still failed from battery depletion or timeout.
- Full 30,000-episode RL training and 200-seed policy promotion have **not** been run for V6. No success-rate improvement is claimed.
- Full frontend production build and native Windows PowerShell installer execution must be verified on the user's machine; the package installer will run backend tests and `npm run build` with automatic rollback on failure.

## Migration and safety

- `RobotModel.tsx` and `OmniModel.tsx` are excluded from the overlay and must remain unchanged.
- The V5 `Warehouse3D.tsx` visual update is not modified by this RL repair.
- V6 installer verifies source hashes before writing, makes a project-local backup, and restores files if checks fail. An independent rollback script is also included.
