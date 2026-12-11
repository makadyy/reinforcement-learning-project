# OMNISTOCK engineering handoff bundle

Created: 2026-12-08 17:56:02 +02:00
Project root: C:\Users\moham\Downloads\reinforcement-learning-project-omnistock\reinforcement-learning-project-omnistock
Project folder: reinforcement-learning-project-omnistock

## Contents
- All discoverable project source, tests, Markdown documentation, configuration, experiment outputs and eligible model/checkpoint artifacts.
- A file inventory with included/skipped status, sizes, category and SHA-256 where available.
- A SHA-256 manifest for files in audio/voice/STT/TTS/microphone paths and audio assets. These components are protected and must remain read-only.
- A SHA-256 manifest for likely warehouse/layout/geometry/environment configuration files. Geometry must remain unchanged.
- Existing .omnistock_backups and project-local experiment/results folders are included unless a file is excluded by the rules below.

## Exclusions
- Dependency/build/cache directories: .git, node_modules, Python virtual environments, site-packages, caches, dist/build outputs, coverage and IDE cache directories.
- Secret-like files such as .env, credentials/secrets, private keys and certificates.
- Binary audio assets are omitted by default, but their hashes and paths are recorded. Add -IncludeAudioAssets only if the reviewer explicitly needs the media files.
- Files larger than 250 MB are omitted by default. Add -IncludeLargeArtifacts to include them.

## Runtime environment
Python: Python 3.13.3
Node: v24.12.0

## Git status
No .git directory detected in the project root.

## Counts
Scanned files: 3423
Included files: 3423
Skipped files: 43
Included bytes: 140743011
Protected audio/voice entries: 36
Geometry candidate entries: 44

## Integrity notes
This script only reads the project and copies files into a temporary staging directory. It does not edit source files, checkpoints, audio assets, or warehouse geometry.
The SHA-256 manifests are reference fingerprints for subsequent integrity checks; they do not establish that a file is correct, only its exact content at bundle time.
