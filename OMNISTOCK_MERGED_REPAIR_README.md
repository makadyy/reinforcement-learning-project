# OMNISTOCK — merged repair overlay

This repair targets the `omnistock` multi-robot application under `backend/` and `frontend/`. It does not install the legacy root-level 9×7 simulator as the active application.

## Install

Download both files to `Downloads`:

- `OMNISTOCK_MERGED_REPAIR_BUNDLE.zip`
- `INSTALL_OMNISTOCK_FROM_DOWNLOADS.ps1`

Open PowerShell in the project root (the directory containing `backend` and `frontend`) and run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
& "$HOME\Downloads\INSTALL_OMNISTOCK_FROM_DOWNLOADS.ps1" -ProjectRoot (Get-Location).Path
```

The installer extracts the bundle to a temporary directory, validates the project, snapshots the files it replaces, archives incompatible 12×12 checkpoints/results and the inactive 9×7 prototype, then copies the prepared source overlay. It prints a backup path and rollback command. Nothing in `frontend/src/three/RobotModel.tsx` or `frontend/src/three/OmniModel.tsx` is copied or patched; their hashes are checked before and after installation.

For the full verification pass, first install the dependencies:

```powershell
python -m pip install -r .\backend\requirements.txt
python -m pip install pytest
cd .\frontend
npm install
cd ..
```

Then run:

```powershell
& "$HOME\Downloads\INSTALL_OMNISTOCK_FROM_DOWNLOADS.ps1" -ProjectRoot (Get-Location).Path -RunChecks
```

Rollback:

```powershell
.\ROLLBACK_OMNISTOCK_MERGED.ps1 -ProjectRoot (Get-Location).Path -BackupPath "<backup path printed by installer>"
```

## What is included

- One canonical `default_16x16_v1` warehouse; encoder `se-1.2` (13,436,928 theoretical states).
- Versioned, checksummed, atomic Q-table checkpoints and a registry that validates metadata before serving an agent.
- Runtime-safe configuration changes, serialized simulation lifecycle controls, inactive-robot occupancy handling and event-spawn occupancy checks.
- Algorithm-preserving online Q-Learning / SARSA / Expected SARSA updates, plus child-checkpoint lineage that records the source checkpoint digest without modifying the frozen parent.
- Five-episode adaptive-difficulty window with a neutral band: step up at 80% success or higher and step down at 30% or lower.
- Correct gross battery-consumption/charging accounting and removal of BFS/planner-comparison metrics from active reporting and UI.
- OMNI serialized playback, interruptible TTS, half-duplex push-to-talk and functional All / Key / Critical / Off verbosity policy.
- 16×16 2D/3D map scale, scene framing and floor-geometry updates. Reference designs are copied for visual review.
- Reproducible experiment commands for curriculum training, multi-seed train/evaluation, fixed-vs-online and fixed-vs-adaptive comparisons. Raw CSV and JSON results are written under `backend/results/experiments/`.

## Important research boundary

This overlay does **not** claim all five academic bonuses are complete:

- Bonus 1: MFCC + GMM-HMM training/recognition is not integrated. The active voice command path still uses browser speech recognition. Real labeled WAV recordings are needed to train and validate an acoustic model.
- Bonus 2: the current training path still uses parameter sharing across both robots. Fully independent per-robot policies plus cooperative task allocation and a measured experiment are not complete.
- Bonus 3: the live online update semantics and parent-child checkpoint lineage are implemented. The paired experiment runner is included, but actual evidence must be generated from a newly trained 16×16 checkpoint.
- Bonus 4: the live difficulty controller now uses a five-episode evidence window and hysteresis thresholds. The paired experiment runner is included, but results must still be generated and analyzed.
- Bonus 5: learned hierarchical options/SMDP training and flat-vs-hierarchical evaluation are not implemented.

The installer does not invent training results. The old 12×12 and root-level 9×7 checkpoints/results are archived; retrain the 16×16 project before comparing difficulty levels or reporting new metrics. The image pack is a set of implementation references, not proof of pixel-identical browser rendering. Review real screenshots at the target viewport after installation.
