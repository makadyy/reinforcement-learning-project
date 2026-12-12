# OMNISTOCK — Complete Feature Traceability

Each requirement of the master directive is mapped to its implementation, its tests and its evidence.
"Evidence" means a file that a reviewer can re-run or re-hash. Numbers live only in generated reports
(`OMNISTOCK_MODEL_COMPATIBILITY_MATRIX.md`, `OMNISTOCK_FULL_CONFIGURATION_TEST_REPORT.md`, `experiments/omnistock_rl/eval/*.json`).

Status vocabulary: **implemented** (code + tests + evidence), **partial** (code + tests, evidence limited — reason given),
**not available** (explicitly refused at runtime with a reason).

## 1. Policies and variants

| Requirement | Implementation | Tests | Evidence | Status |
|---|---|---|---|---|
| Q-Learning / SARSA / Expected SARSA, correct targets | `backend/app/algorithms/agents.py` | `test_model_registry.py::test_tabular_targets` | — | implemented |
| SARSA on-policy (bootstrapped action is the executed action) | `backend/app/training/compact_rl.py::run_episode` (pending next action), `simulation.py::_tick_locked` | `test_sarsa_training_executes_the_action_it_bootstrapped` | — | implemented |
| Solo (1-robot) and paired (2-robot) variants per policy | `backend/app/services/model_registry.py` (`variants/{policy}__{solo,paired}.json`) | `test_registry_variant_lifecycle_promote_load_and_reject` | `experiments/omnistock_rl/variants/` | implemented (per-variant availability in the matrix) |
| Versioned solo encoder (no teammate feature) | `backend/app/environment/guided_encoder.py` `se-2.1-guided-solo`, 2880 states | `test_solo_encoder_is_versioned_and_has_no_teammate_feature` | — | implemented |
| ft51b unchanged; paired guided variant = ft51b | `guided_registry.py`, `model_registry.py` (certified, not promotable) | `test_paired_guided_variant_is_ft51b_and_cannot_be_replaced`, `test_guided_runtime.py` | `scripts/hash_audit.py`, `docs/engineering/ft51b_baseline_audit.json` | implemented |
| Guided Expected SARSA solo | low-alpha fine-tune lineage `compact_rl finetune` → `expected_sarsa_guided_solo_s207` | registry tests | dev/gate reports | see matrix |
| Ensemble Q-averaging / majority vote, deterministic ties | `agents.py::EnsembleAgent` | `test_q_average_and_majority_vote_are_deterministic_and_distinct` | — | implemented |
| Composite ensemble manifest pinning member SHAs | `model_registry.py::write_ensemble_manifests`, `_validate_ensemble` | `test_ensemble_manifest_pins_members_and_detects_member_change` | `variants/ensemble*__*.json` | implemented |
| Incompatible members rejected | `compact_rl.make_ensemble` | `test_incompatible_ensemble_members_are_rejected` | — | implemented |
| Hierarchical RL (learned Options/SMDP manager + worker) | `backend/app/hrl/` | `tests/test_hrl.py` | `checkpoints/hrl_*`, `eval/hrl_*.json` | see matrix |
| Central registry exposed to the frontend | `GET /api/v1/policies`, `GET /api/v1/agents` | `test_frontend_api_contract`, registry tests | — | implemented |
| No hidden fallback / silent robot-count switch | `simulation.configure` → `VARIANT_UNAVAILABLE` | `test_guided_policy_requires_two_robots`, config matrix | `OMNISTOCK_FULL_CONFIGURATION_TEST_REPORT.md` | implemented |

## 2. Integrity

| Requirement | Implementation | Tests | Status |
|---|---|---|---|
| SHA-256 identity of every checkpoint; reports bound to files | `guided_registry.checkpoint_identity`, `verify_report_binding`, `model_registry._check_report` | `test_promotion_rejects_report_of_other_checkpoint_and_wrong_split`, `test_guided_hardening.py` | implemented |
| Split ranges enforced (report seeds must lie in their split) | `model_registry._check_report` + `experiments/omnistock_rl/seed_splits.json` | same | implemented |
| Final holdout run once | `attach_report` refuses a second final; training-jobs ledger refuses re-running a checkpoint | `test_training_job_validation_rejects_bad_requests` | implemented |
| Malformed JSON → controlled rejection, never HTTP 500 | `_read_json` / `_require` in registries | `test_malformed_variant_manifest_is_a_controlled_rejection`, `test_guided_hardening.py` | implemented |
| Atomic promotion (probe-validate temp manifest, `os.replace`) | `model_registry.promote` | registry tests | implemented |
| Explicit user promotion only; online children never auto-promoted | `POST /api/v1/training/promote` (`confirm` required), children persisted under `online_sessions/` only | `test_checkpoint_registry.py` | implemented |

## 3. Bonuses

| Bonus | Implementation | Tests | Evidence | Status |
|---|---|---|---|---|
| Multi-agent metrics (per-robot, fairness, collisions, deadlocks, energy, throughput, yields) | `compact_rl.summarize` | registry tests | eval reports, matrix | implemented |
| Online learning for every family, isolated child, lineage | `simulation._policy` (deepcopy / HRL `clone()`), `_save_online_child` | `test_online_child_identity_never_claims_parent_file_match`, `test_ensemble_online_update_changes_children_only` | `bonus/online__*.json` | implemented |
| `liveMatch` never claims a file match for changed weights | `simulation._live_identity` (`weights_identical_to_parent` measured by Q fingerprint), `frontend/src/api/client.ts` | same | — | implemented |
| Online vs fixed comparison | `app/training/bonus_experiments.py online` | smoke | `experiments/omnistock_rl/bonus/` | implemented |
| Adaptive difficulty: hysteresis, cooldown, min observations, next-episode only | `app/services/adaptive.py`, `simulation._end_episode` | `test_adaptive_controller_hysteresis_cooldown_and_bounds`, `test_adaptive_changes_only_apply_to_next_episode` | `bonus/adaptive__*.json` | implemented |
| Voice: MFCC + GMM-HMM, rejection, offline TTS | `backend/app/voice/`, `/api/v1/voice` | `tests/test_voice_hmm.py` | `backend/data/voice/models/*/eval_report.json` | **partial** — only a synthetic TTS smoke dataset exists; no held-out human recordings |

## 4. Training management

| Requirement | Implementation | Tests | Status |
|---|---|---|---|
| Non-blocking jobs (separate process), pause/resume/cancel | `app/services/training_jobs.py`, `/api/v1/training/jobs*` | `test_training_job_runs_in_a_separate_process_and_reports_real_progress` | implemented |
| Real progress (per-episode records, curves) | `progress.jsonl` per job | same | implemented |
| Evaluation workflow on dev / gate / final splits | `kind: evaluate` jobs | validation test | implemented |
| Candidates written to new directories only | `compact_rl.train` refuses non-empty `out`; job names are unique | — | implemented |
| Bounded parallelism (laptop) | `MAX_RUNNING = 2` jobs, eval workers ≤ 6 | — | implemented |

## 5. Frontend

| Requirement | Location | Status |
|---|---|---|
| Registry-driven selector with solo/paired availability and reasons | `frontend/src/pages/Other.tsx` and `client.ts` | implemented |
| HUD: policy, robots, checkpoint / online-child identity, adaptive state, HRL option and ensemble vote telemetry | `frontend/src/components/hud.tsx` (2D and 3D read the same store) | implemented |
| Training management UI (jobs, progress, evaluate, promote with explicit confirm, model inventory) | `frontend/src/pages/Training.tsx` | implemented |
| Separated Analytics / Report sections (certified baseline, compact, ensembles, HRL, solo vs paired, legacy) | `Analytics.tsx`, `Report.tsx` | implemented |
| Voice GMM-HMM panel | `frontend/src/components/GmmHmmVoice.tsx`, `pages/VoiceWithHmm.tsx` | partial (browser capture not exercised in automation) |

## 6. Reproducibility and CI

| Item | Location |
|---|---|
| CI (tests, ft51b hash audit, protected assets, tsc, build) | `.github/workflows/omnistock-ci.yml` |
| Train / evaluate / matrix / bonus / audit script | `scripts/reproduce.sh` |
| ft51b audit | `scripts/hash_audit.py` |
| Full configuration matrix | `backend/tools/config_matrix.py` |
| Compatibility matrix generator | `backend/tools/model_matrix_doc.py` |
