# OMNISTOCK — Initial Diagnosis

Date: 2026-12-11 · Branch: `omnistock-engineering` · Base: Mohamed's handoff of 2026-12-08 (commit `b722c0d`)

## 1. Starting point (measured, not quoted)

| Item | Value |
|---|---|
| Test suite | 58 passed |
| Reference controller (hand-written, NOT RL), team success | Easy 81 % · Medium 51 % · Hard 13 % |
| Mohamed's 500-episode Q-learning pilot (se-1.3) | 0 % on all levels |
| se-1.3 state space | ~1.6 × 10¹³ theoretical states; a 9 000-episode run visited ~0.3 M rows |
| Historical se-1.5 encoder | Not present in the repo or handoff (doc 07) — not reconstructed |

Protected assets (audio/voice, 16×16 layout, battery & difficulty values) were hashed before any change:
`backend/tools/protection_manifest.py create` → `docs/engineering/protected_manifest.json`.

## 2. Failure classes found (by tracing failing seeds tick by tick)

| # | Symptom | Root cause |
|---|---|---|
| 1 | Robot dies next to a charger after walking back and forth | Charger choice recomputed every tick → flip-flop between C1/C2 |
| 2 | Robot dies while route exists | Static distance tables ignored blockages, dead robots and frozen forklifts |
| 3 | Robot stuck face-to-face with a forklift in a 1-wide aisle | Forklift yields forever when a robot occupies its next cell; robot also waits |
| 4 | Robot trapped near charger with enough battery | "Must strictly approach the charger" mask left no legal move when the shortest step was blocked |
| 5 | Two robots back off alternately forever | Priority order rotated every tick (livelock) |
| 6 | Robot oscillates between online/offline charger | Charger outage handled as a wall, re-decided every tick |
| 7 | Both robots queue at one charger and starve | No contention handling; second robot waits to full charge |
| 8 | Planner "dances" instead of waiting | Wait cost (1.18) above move cost encouraged detours |
| 9 | Robot leaves charger with a thin margin and depletes | Reserve did not include wait time or teammate interaction |
| 10 | Package left on a station occupied by a dead robot | No task reassignment for stations held by inactive robots |
| 11 | RL cannot learn | se-1.3 state space far too large for tabular coverage; evaluate() used `random` allocation while training used `cost_balanced` |

## 3. Constraints honoured

- No change to `layout.py`, grid, shelves, chargers, starts, patrols, `BATTERY`, `DIFFICULTY`, rewards.
- Audio/voice files untouched (SHA-256 verified after every stage).
- The hand-written controller is reported only as a *reference*, never as the RL result.
