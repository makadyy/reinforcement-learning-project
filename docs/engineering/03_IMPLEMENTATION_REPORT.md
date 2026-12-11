# Implementation report

## Changes

- `backend/app/algorithms/agents.py`: made task-terminal semantics explicit; wrote checkpoint schema 3 with encoder version, ordered feature names/radices, action-space signature, timestamp, training lineage, hyperparameters, evaluation summary, and a verified SHA-256; rejects legacy metadata without matching signatures.
- `backend/app/environment/env.py`: added mixed-radix encode/decode validation; masks movement into resolved forklift destinations and edge swaps; makes forklifts yield when their planned cell is occupied by a robot; when energy planning selects a charger, masks out moves that increase distance from it.
- `backend/app/services/simulation.py`: applies the same task-terminal learning target in live online updates and rejects unsigned/schema-2 policy pairs.
- `backend/app/training/train.py`: checks training seeds against the complete evaluation suite; raises the default evaluation size to 500; requires team and both robots to exceed the configured floor on Easy, Medium, and Hard; stores candidate pairs and reports under unique run directories; stages all pair artifacts and rolls back replaced files on failure.
- `backend/tests/test_checkpoint_registry.py`, `test_cooperative_repair_v6.py`, `test_omnistock_16x16.py`, and new `test_training_safety_recovery.py`: cover checkpoint signatures, encoder round trips, forklift masking/yield, charger-directed masking, truncation semantics, full evaluation-seed separation, and injected mid-pair rollback.

No dependencies were added. No frontend files, protected audio files, voice APIs, or layout geometry were modified. Candidate training and evaluation were not promoted. Existing production checkpoints and historical result files were left untouched.

## Why the policy target was not met

The learned pilot after these changes remains at 0/100 on all difficulties. The safety restrictions stop some unsafe actions, but the current independent tabular policies still time out or deplete their batteries. This is evidence against claiming the requested 87% threshold; it is not a successful release candidate. The reference controller results are kept separate from RL.

## Verification

Final backend command and result:

```powershell
cd backend
$env:PYTEST_ADDOPTS = "--basetemp=.pytest-tmp-final3 -p no:cacheprovider"
python -m pytest -q tests
# 52 passed
```

The Windows rollback injection compares `Path(destination).name`, fails on the intended second replacement, checks the exact bytes of all four old checkpoint artifacts, checks for temporary promotion files, and loads the restored pair through `PolicyRegistry`.

The frontend was not touched; no frontend build was run. `python -m app.training.train --help` also completed successfully. There is no Git metadata, so Git diff verification was unavailable. Snapshot comparison found changes in eight backend code/test files (four source files and four test files) plus these new engineering reports; protected hashes and the layout hash all matched.
