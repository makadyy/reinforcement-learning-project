# OMNISTOCK — Bonus Implementation Report

All numbers below come from JSON reports in `experiments/omnistock_rl/` and were produced in this round.
Team success = every robot finished; n = episodes; Wilson 95% CIs are in the reports and in
`OMNISTOCK_MODEL_COMPATIBILITY_MATRIX.md`.

## Bonus 1 — Multi-agent (implemented)

- Independent per-robot Q-tables (flat) or per-robot manager + option workers (HRL), shared team-reward component,
  the environment's reservation/yield protocol, and a teammate feature in the paired encoder.
- Metrics in every evaluation report: per-robot success, fairness gap, robot–robot and robot–forklift collisions,
  deadlock episodes, energy failures, idle ticks, resolved reservation conflicts, throughput, mean steps.
- Final holdout v2 (991000+, 500/level) for the paired variants:

| Paired policy | Easy | Medium | Hard |
|---|---|---|---|
| ft51b — certified Guided Expected SARSA (final 990000+, earlier round) | 99.2% | 91.6% | 80.8% |
| Hierarchical SMDP `hrl_paired_s23` | 491/500 | 473/500 | 395/500 |
| Ensemble Q-average | 491/500 | 457/500 | 409/500 |
| Ensemble majority vote | 490/500 | 446/500 | 397/500 |
| SARSA `sarsa_paired_s204` | 491/500 | 460/500 | 382/500 |
| Expected SARSA `expected_sarsa_paired_s206` | 477/500 | 446/500 | 383/500 |
| Q-Learning `q_learning_paired_s202` | 467/500 | 430/500 | 369/500 |

The single-stage 2400-episode flat runs stay below ft51b (which had a second low-alpha fine-tune stage). The paired
ensembles beat each of their members on hard.

## Bonus 2 — Online learning (implemented)

- Every family forks an **isolated child** (deepcopy for tabular and ensembles — each member updated — and
  `clone()` for HRL). The frozen parent object and files are never written; children persist only under
  `backend/data/checkpoints/online_sessions/` and are never promoted automatically.
- Identity: the runtime reports parent SHAs, child id, update count and a **measured** Q-table fingerprint;
  `weights_identical_to_parent` is true only when the fingerprints are equal. The frontend `liveMatch` shows
  "online child … weights differ (measured)" instead of an exact checkpoint match.
- Controlled comparison (`bonus/online__*.json`, development seeds 960000–960149, hard, ε=0.02, sequential):

| Policy | Fixed | Online while learning | Child, greedy after learning | Weights changed | Parent files unchanged |
|---|---|---|---|---|---|
| Expected SARSA solo s205 | 142/150 | 140/150 | 142/150 | yes | yes |
| ft51b (paired) | 123/150 | 115/150 | 123/150 | yes | yes |

Interpretation: with converged parents, 150 episodes of online learning do not improve greedy performance, and
exploration (ε=0.02) costs a few episodes while learning. This is reported as measured, not as an improvement.

## Bonus 3 — Hierarchical RL (implemented)

Learned options/SMDP manager–worker (`backend/app/hrl/`): options GO_TO_TASK_STATION, GO_CHARGE and YIELD with
initiation sets, subgoals and termination conditions; a per-robot SMDP manager with Q(s,o) and γ^τ bootstrapping;
per-option worker Q-tables choosing every primitive action under the environment mask.

| Variant | Development (200/level) | Promotion gate (300/level) | Final holdout v2 (500/level) |
|---|---|---|---|
| Solo `hrl_solo_s21` | 198 / 200 / 197 | 300 / 299 / 298 | 499 / 495 / 495 |
| Paired `hrl_paired_s23` | 200 / 186 / 157 | 298 / 284 / 242 | 491 / 473 / 395 |

Disclosed: the HRL final holdout was run before its promotion-gate evaluation (ordering error by the HRL
sub-task). No tuning was done after it; candidate selection used development seeds only. Engineered inputs (route
advice, the env's charge-advised flag) are documented in the code.

## Bonus 4 — Adaptive environment (implemented)

`AdaptiveDifficultyController`: rolling window 5, minimum 5 observations, cooldown 2 episodes, promote at success
≥ 80% and completion ≥ 90%, demote at success ≤ 30% or completion ≤ 50% (hysteresis band in between), one level
per step, applied **only to the next episode**. The UI shows "Difficulty adjustment detected. It will take effect
in the next episode." and the reason.

Controlled comparison (`bonus/adaptive__*.json`, same policy, same 150 development seeds):

| Policy | Fixed medium | Adaptive (start easy) | Adaptive level mix (easy/medium/hard) |
|---|---|---|---|
| Expected SARSA solo s205 | 144/150 | 142/150 | 5 / 5 / 140 |
| ft51b (paired) | 137/150 | 124/150 | 5 / 10 / 135 |

The controller escalates quickly to hard for strong policies, so adaptive runs face harder episodes; lower
success there is expected and is not a regression.

## Bonus 5 — Voice (partial)

MFCC (39-d, CMVN) + diagonal GMM-HMM per command (8 states × 3 mixtures), 16-mixture background model for
rejection, Viterbi decoding, offline TTS replies, `/api/v1/voice` and a recording/training UI.

**Not validated on human speech.** The only dataset is `synthetic_tts_smoke_test` (590 SAPI5 clips, 2 voices ×
pitch shifts). Its held-out numbers (99.0% top-1, 2.5% OOV false accept) only prove the pipeline. Needed: ≥10 real
speakers × 17 commands × 5 takes, speaker-split, plus OOV phrases; browser MediaRecorder capture has not been
exercised in automation.
