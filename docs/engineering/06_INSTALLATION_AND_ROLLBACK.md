# Installation and rollback

No release is installable from this audit: no learned candidate passes the nine-metric gate, and no checkpoint was promoted. The active production checkpoint files remain as they were; they carry `se-1.2` metadata and are rejected by the current registry as incompatible with the local `se-1.3` encoder. Retrain before starting a policy that requires schema 3.

## Run tests on Windows

```powershell
cd C:\Users\moham\Downloads\reinforcement-learning-project-omnistock\reinforcement-learning-project-omnistock\backend
$env:PYTEST_ADDOPTS = "--basetemp=.pytest-tmp -p no:cacheprovider"
python -m pytest -q tests
```

## Start the backend

```powershell
cd C:\Users\moham\Downloads\reinforcement-learning-project-omnistock\reinforcement-learning-project-omnistock\backend
python -m uvicorn app.main:app --port 8000
```

## Train a candidate

```powershell
cd C:\Users\moham\Downloads\reinforcement-learning-project-omnistock\reinforcement-learning-project-omnistock\backend
python -m app.training.train --episodes 9000 --seed 9 --eval-seeds 500
```

Candidates and results are stored under a unique run id, preserving older candidates and reports. Candidates remain unpromoted unless every algorithm’s Team, Robot 1, and Robot 2 rates exceed the configured minimum on Easy, Medium, and Hard. Promotion stages the four pair artifacts, preserves exact backups, and restores all previously replaced files if a replacement fails. The rollback regression test covers the second replacement failure on Windows-style paths.

The verified pre-edit snapshot is `.omnistock_backups/pre_audit_complete_20261208_161218`. Keep it and the pre-existing backup directories until a separately validated release is available. No rollback command is provided because no release was installed.
