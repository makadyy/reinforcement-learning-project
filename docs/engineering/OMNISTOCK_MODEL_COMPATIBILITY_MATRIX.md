# OMNISTOCK — Model Compatibility Matrix

Generated from the live registry by `backend/tools/model_matrix_doc.py` (2026-12-12T03:04:17+00:00, git d8bf223).

A variant is **available** only when its manifest, files, SHA-256 hashes, encoder, robot ids and pair id all validate. Team success = all robots finished; values are successes/episodes with Wilson 95% CI (%). Only reports whose `checkpoint_identity` matches the variant's files are shown.

Seed splits: development 960000+ (200/level), promotion gate 970000+ (300/level), final holdout v2 991000+ (500/level, run once after promotion). 990000–990499 was consumed by ft51b's final evaluation and is never used for tuning.

## Availability

| Policy | Family | Solo (1 robot) | Paired (2 robots) |
|---|---|---|---|
| Q-Learning (`q_learning`) | compact | ✅ `q_learning_solo_s201` (se-2.1-guided-solo) · eval: final_holdout | ✅ `q_learning_paired_s202` (se-2.1-guided) · eval: final_holdout |
| SARSA (`sarsa`) | compact | ✅ `sarsa_solo_s203` (se-2.1-guided-solo) · eval: final_holdout | ✅ `sarsa_paired_s204` (se-2.1-guided) · eval: final_holdout |
| Expected SARSA (`expected_sarsa`) | compact | ✅ `expected_sarsa_solo_s205` (se-2.1-guided-solo) · eval: final_holdout | ✅ `expected_sarsa_paired_s206` (se-2.1-guided) · eval: final_holdout |
| Ensemble (Q-Averaging) (`ensemble`) | ensemble | ✅ `ensemble:q_learning_solo_s201+sarsa_solo_s203+expected_sarsa_solo_s205` (se-2.1-guided-solo) · eval: final_holdout | ✅ `ensemble:q_learning_paired_s202+sarsa_paired_s204+expected_sarsa_paired_s206` (se-2.1-guided) · eval: final_holdout |
| Ensemble (Majority Vote) (`ensemble_vote`) | ensemble | ✅ `ensemble_vote:q_learning_solo_s201+sarsa_solo_s203+expected_sarsa_solo_s205` (se-2.1-guided-solo) · eval: final_holdout | ✅ `ensemble_vote:q_learning_paired_s202+sarsa_paired_s204+expected_sarsa_paired_s206` (se-2.1-guided) · eval: final_holdout |
| Guided Expected SARSA (se-2.1) (`expected_sarsa_guided`) | guided | ✅ `expected_sarsa_guided_solo_s207` (se-2.1-guided-solo) · eval: final_holdout | ✅ `ft51b` (se-2.1-guided) · certified baseline · eval: final_holdout |
| Hierarchical RL (Options/SMDP) (`hierarchical_smdp`) | hrl | ✅ `hrl_solo_s21` (hrl-mgr-v1+hrl-wkr-v1) · eval: final_holdout | ✅ `hrl_paired_s23` (hrl-mgr-v1+hrl-wkr-v1) · eval: final_holdout |

## Development split — team success

| Policy | Robots | Easy | Medium | Hard | Binding |
|---|---|---|---|---|---|
| Q-Learning | 1 | 195/200 [94.3–98.9] | 189/200 [90.4–96.9] | 182/200 [86.2–94.2] | sha256_verified |
| Q-Learning | 2 | 181/200 [85.6–93.8] | 160/200 [73.9–85.0] | 125/200 [55.6–68.9] | sha256_verified |
| SARSA | 1 | 195/200 [94.3–98.9] | 192/200 [92.3–98.0] | 187/200 [89.2–96.2] | sha256_verified |
| SARSA | 2 | 198/200 [96.4–99.7] | 183/200 [86.8–94.6] | 160/200 [73.9–85.0] | sha256_verified |
| Expected SARSA | 1 | 194/200 [93.6–98.6] | 192/200 [92.3–98.0] | 189/200 [90.4–96.9] | sha256_verified |
| Expected SARSA | 2 | 192/200 [92.3–98.0] | 183/200 [86.8–94.6] | 151/200 [69.1–80.9] | sha256_verified |
| Ensemble (Q-Averaging) | 1 | 195/200 [94.3–98.9] | 192/200 [92.3–98.0] | 192/200 [92.3–98.0] | sha256_verified |
| Ensemble (Q-Averaging) | 2 | 198/200 [96.4–99.7] | 183/200 [86.8–94.6] | 161/200 [74.5–85.4] | sha256_verified |
| Ensemble (Majority Vote) | 1 | 195/200 [94.3–98.9] | 192/200 [92.3–98.0] | 190/200 [91.0–97.3] | sha256_verified |
| Ensemble (Majority Vote) | 2 | 198/200 [96.4–99.7] | 173/200 [81.1–90.5] | 156/200 [71.8–83.2] | sha256_verified |
| Guided Expected SARSA (se-2.1) | 1 | 194/200 [93.6–98.6] | 192/200 [92.3–98.0] | 189/200 [90.4–96.9] | sha256_verified |
| Guided Expected SARSA (se-2.1) | 2 | — | — | — | — |
| Hierarchical RL (Options/SMDP) | 1 | 198/200 [96.4–99.7] | 200/200 [98.1–100.0] | 197/200 [95.7–99.5] | sha256_verified |
| Hierarchical RL (Options/SMDP) | 2 | 200/200 [98.1–100.0] | 186/200 [88.6–95.8] | 157/200 [72.3–83.6] | sha256_verified |

## Promotion gate — team success

| Policy | Robots | Easy | Medium | Hard | Binding |
|---|---|---|---|---|---|
| Q-Learning | 1 | 295/300 [96.2–99.3] | 286/300 [92.3–97.2] | 271/300 [86.5–93.2] | sha256_verified |
| Q-Learning | 2 | 273/300 [87.2–93.7] | 251/300 [79.1–87.4] | 213/300 [65.6–75.8] | sha256_verified |
| SARSA | 1 | 295/300 [96.2–99.3] | 286/300 [92.3–97.2] | 275/300 [88.0–94.3] | sha256_verified |
| SARSA | 2 | 294/300 [95.7–99.1] | 276/300 [88.4–94.6] | 217/300 [67.0–77.1] | sha256_verified |
| Expected SARSA | 1 | 295/300 [96.2–99.3] | 285/300 [91.9–97.0] | 279/300 [89.5–95.4] | sha256_verified |
| Expected SARSA | 2 | 289/300 [93.5–97.9] | 271/300 [86.5–93.2] | 222/300 [68.8–78.6] | sha256_verified |
| Ensemble (Q-Averaging) | 1 | 295/300 [96.2–99.3] | 286/300 [92.3–97.2] | 273/300 [87.2–93.7] | sha256_verified |
| Ensemble (Q-Averaging) | 2 | 294/300 [95.7–99.1] | 276/300 [88.4–94.6] | 240/300 [75.1–84.1] | sha256_verified |
| Ensemble (Majority Vote) | 1 | 295/300 [96.2–99.3] | 286/300 [92.3–97.2] | 273/300 [87.2–93.7] | sha256_verified |
| Ensemble (Majority Vote) | 2 | 296/300 [96.6–99.5] | 270/300 [86.1–92.9] | 246/300 [77.3–85.9] | sha256_verified |
| Guided Expected SARSA (se-2.1) | 1 | 295/300 [96.2–99.3] | 285/300 [91.9–97.0] | 279/300 [89.5–95.4] | sha256_verified |
| Guided Expected SARSA (se-2.1) | 2 | — | — | — | — |
| Hierarchical RL (Options/SMDP) | 1 | 300/300 [98.7–100.0] | 299/300 [98.1–99.9] | 298/300 [97.6–99.8] | sha256_verified |
| Hierarchical RL (Options/SMDP) | 2 | 298/300 [97.6–99.8] | 284/300 [91.5–96.7] | 242/300 [75.8–84.7] | sha256_verified |

## Final holdout v2 (991000+, run once) — team success

| Policy | Robots | Easy | Medium | Hard | Binding |
|---|---|---|---|---|---|
| Q-Learning | 1 | 496/500 [98.0–99.7] | 481/500 [94.1–97.5] | 457/500 [88.6–93.5] | sha256_verified |
| Q-Learning | 2 | 467/500 [90.9–95.3] | 430/500 [82.7–88.8] | 369/500 [69.8–77.5] | sha256_verified |
| SARSA | 1 | 496/500 [98.0–99.7] | 485/500 [95.1–98.2] | 466/500 [90.6–95.1] | sha256_verified |
| SARSA | 2 | 491/500 [96.6–99.1] | 460/500 [89.3–94.1] | 382/500 [72.5–79.9] | sha256_verified |
| Expected SARSA | 1 | 496/500 [98.0–99.7] | 486/500 [95.4–98.3] | 475/500 [92.7–96.6] | sha256_verified |
| Expected SARSA | 2 | 477/500 [93.2–96.9] | 446/500 [86.2–91.6] | 383/500 [72.7–80.1] | sha256_verified |
| Ensemble (Q-Averaging) | 1 | 496/500 [98.0–99.7] | 486/500 [95.4–98.3] | 473/500 [92.3–96.3] | sha256_verified |
| Ensemble (Q-Averaging) | 2 | 491/500 [96.6–99.1] | 457/500 [88.6–93.5] | 409/500 [78.2–84.9] | sha256_verified |
| Ensemble (Majority Vote) | 1 | 496/500 [98.0–99.7] | 486/500 [95.4–98.3] | 472/500 [92.0–96.1] | sha256_verified |
| Ensemble (Majority Vote) | 2 | 490/500 [96.4–98.9] | 446/500 [86.2–91.6] | 397/500 [75.6–82.7] | sha256_verified |
| Guided Expected SARSA (se-2.1) | 1 | 496/500 [98.0–99.7] | 486/500 [95.4–98.3] | 475/500 [92.7–96.6] | sha256_verified |
| Guided Expected SARSA (se-2.1) | 2 | 496/500 [98.0–99.7] | 458/500 [88.8–93.7] | 404/500 [77.1–84.0] | pre_binding_report |
| Hierarchical RL (Options/SMDP) | 1 | 499/500 [98.9–100.0] | 495/500 [97.7–99.6] | 495/500 [97.7–99.6] | sha256_verified |
| Hierarchical RL (Options/SMDP) | 2 | 491/500 [96.6–99.1] | 473/500 [92.3–96.3] | 395/500 [75.2–82.3] | sha256_verified |

## Per-robot and multi-agent metrics (promotion gate, hard)

| Policy | Robots | robot_1 | robot_2 | Fairness gap (pp) | Collisions | Deadlock eps | Energy failures | Throughput /100 steps |
|---|---|---|---|---|---|---|---|---|
| Q-Learning | 1 | 271/300 | — | None | 0 | 0 | 29 | 1.53 |
| Q-Learning | 2 | 244/300 | 258/300 | 4.67 | 0 | 4 | 97 | 2.46 |
| SARSA | 1 | 275/300 | — | None | 0 | 2 | 25 | 1.6 |
| SARSA | 2 | 252/300 | 260/300 | 2.67 | 0 | 14 | 88 | 2.57 |
| Expected SARSA | 1 | 279/300 | — | None | 0 | 0 | 21 | 1.58 |
| Expected SARSA | 2 | 261/300 | 252/300 | 3.0 | 0 | 15 | 86 | 2.61 |
| Ensemble (Q-Averaging) | 1 | 273/300 | — | None | 0 | 0 | 27 | 1.61 |
| Ensemble (Q-Averaging) | 2 | 267/300 | 268/300 | 0.33 | 0 | 5 | 65 | 2.71 |
| Ensemble (Majority Vote) | 1 | 273/300 | — | None | 0 | 0 | 27 | 1.61 |
| Ensemble (Majority Vote) | 2 | 269/300 | 272/300 | 1.0 | 0 | 16 | 59 | 2.68 |
| Guided Expected SARSA (se-2.1) | 1 | 279/300 | — | None | 0 | 0 | 21 | 1.58 |
| Hierarchical RL (Options/SMDP) | 1 | 298/300 | — | — | 0 | 0 | 2 | — |
| Hierarchical RL (Options/SMDP) | 2 | 267/300 | 271/300 | — | 0 | 3 | 62 | — |

## Bonus experiments (development seeds)

- `adaptive__expected_sarsa_solo_s205__n1.json` (n=1): fixed medium 144/150 (return 311.9); adaptive 142/150 (return 360.8), levels {'easy': 5, 'medium': 5, 'hard': 140}, 2 transitions; parent files unchanged: True.
- `adaptive__ft51b__n2.json` (n=2): fixed medium 137/150 (return 615.1); adaptive 124/150 (return 671.7), levels {'easy': 5, 'medium': 10, 'hard': 135}, 4 transitions; parent files unchanged: True.
- `online__expected_sarsa_solo_s205__n1.json` (hard, n=1): fixed 142/150, online during learning 140/150, child greedy after learning 142/150; child weights differ: True; parent files unchanged: True.
- `online__ft51b__n2.json` (hard, n=2): fixed 123/150, online during learning 115/150, child greedy after learning 123/150; child weights differ: True; parent files unchanged: True.
