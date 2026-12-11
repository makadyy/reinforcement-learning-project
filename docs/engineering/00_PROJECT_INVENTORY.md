# OMNISTOCK project inventory

Audit date: 2026-12-08. The local folder is the source of truth for this audit.

## Recovery point and version reconciliation

- A verified pre-edit copy was created at `.omnistock_backups/pre_audit_complete_20261208_161218` (136 files; backend sources, checkpoints, results, frontend source, and docs copied). The copy excluded dependency caches, inaccessible pytest caches, and older backup directories, which remain in place.
- The project folder has no `.git` directory. `git status`, local HEAD/branch, local remotes, and a local file diff are therefore unavailable. No Git command changed the tree.
- GitHub's connected read-only repository tools confirm an `omnistock` branch and that its head matches the supplied reference commit `9b400ec8527a0309b65752d947c733ac88645309`. The upstream `layout.py` is 12×12 / `default_12x12_v1` / `se-1.1`. The local project is a distinct 16×16 implementation, `default_16x16_v1` / `se-1.3`; upstream is not a replacement baseline.
- No installer ZIP or Stage 1 backup was used as a source of code. Existing backups and experiment files were retained.

## Local implementation

- Backend: `backend/app/environment/{env.py,layout.py}`, `backend/app/algorithms/agents.py`, `backend/app/training/{train.py,experiments.py}`, `backend/app/services/{simulation.py,reporting.py}`.
- Frontend: React/Vite app under `frontend/src`; existing built assets are present. No frontend changes were made.
- Tests: 4 backend test modules before this audit; 52 tests after regression coverage was added.
- Layout identifier: `default_16x16_v1`; dimensions 16×16; row strings are preserved exactly in `backend/app/environment/layout.py`:

```text
......C.........
..###.###.###...
P.###.###.###...
...............D
..###.###.###...
P.###.###.###...
................
................
..###.###.###..D
P.###.###.###...
................
..###.###.###...
................
...............D
..###.###.###...
.........C......
```

- Pickups: P1 (0,2), P2 (0,5), P3 (0,9). Deliveries: D1 (15,3), D2 (15,8), D3 (15,13). Chargers: C1 (6,0), C2 (9,15).
- Starts: Robot 1 (1,0), Robot 2 (14,15). Forklift routes: M1 = `(x,7)` for x=1…14; M2 = `(5,y)` for y=1…14; M3 = `(9,y)` for y=1…14.
- Local state encoder: `se-1.3`, 19 features, 19 radices, product `16,325,867,520,000`. It is not the historical se-1.5 tuple. Existing features include position, task/navigation targets, battery/deadline buckets, four local hazard categories, charger state, last move, stagnation, and coarse teammate context.
- Actual station distances from starts show a material Robot 2 imbalance:

| Robot | Pickup P1 | P2 | P3 | C1 | C2 |
|---|---:|---:|---:|---:|---:|
| Robot 1 | 3 | 6 | 10 | 5 | 23 |
| Robot 2 | 27 | 24 | 20 | 23 | 5 |

Checkpoint inventory:

| Location | Format / metadata | Training | Rows R1 / R2 | Status |
|---|---|---:|---:|---|
| `backend/data/checkpoints/{q_learning,sarsa,expected_sarsa}.{npz,json}` | schema 2, `se-1.2`, local layout id | seed 7, 30,000 episodes | shared tables | Incompatible with current `se-1.3`; live registry rejects them |
| `backend/data/checkpoints/candidates/*_robot_{1,2}.{npz,json}` | schema 2, `se-1.3`, pair ids present | seed 9, 9,000 episodes | Q: 213,283 / 229,845; SARSA: 210,105 / 238,721; Expected SARSA: 214,160 / 241,679 | Historical candidates; current results reject all; now rejected by schema-3 loader pending retraining |

The existing `evaluation.json` contains aggregate counts, not per-episode rows. It records 400 fixed seeds, all three learned algorithms and two ensembles, and 0% Team / Robot 1 / Robot 2 success on every difficulty. `training_curves.json` records the 9,000-episode run and its Q-row growth. These are historical observed results, not results reproduced by this audit.

## Protected components audit

The discovered voice/audio set includes source, API/config integration, reports that expose speech output, docs, and current built bundles. There are 31 protected audio/voice files plus one protected layout file. The SHA-256 baseline and final comparison are in [00_PROTECTED_SHA256.txt](00_PROTECTED_SHA256.txt). All 32 matched the pre-edit snapshot. `backend/app/environment/layout.py` still has the same hash and exact grid rows.

## Test environment

Windows Python 3.13 was used. The previous pytest temp/cache paths are permission denied, so tests ran with a new project-local `--basetemp` and pytest cache plugin disabled. No tests were skipped.
