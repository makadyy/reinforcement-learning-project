# Historical recovery and navigation reproduction

## Search scope and recovery result

The current repository, `.omnistock_backups/`, `OMNISTOCK_STAGE1_BACKUPS/`, the extracted Stage 1 repair packages, the dated OMNISTOCK project copy under Downloads, and OMNISTOCK ZIP archives under Downloads were searched for the requested encoder and experiment identifiers. Dependency trees, pytest temporary directories, model caches, and unrelated assets were excluded.

- No complete `se-1.5` encoder implementation, feature-order manifest, or checkpoint was found. The local source and audit evidence use `se-1.3`; its declared radices and feature order remain authoritative.
- The old reference-controller evaluation source was not saved. The audit manifest and raw episode records survive in `backend/results/experiments/audit_pilot_20261208T143035Z/`, but the controller loop was entered as an unsaved PowerShell here-string. The manifest describes a static shortest-path controller with energy routing, the environment action mask, and environment collision arbitration.
- The local source contains a genuine `ExpectedSARSA` update, but the historical mixed-difficulty 500-episode model, run manifest, seed list, and claimed high-success raw evaluation were not found. The local 9,000-episode training result records zero success on all three difficulty levels. Existing production checkpoint metadata is schema 2 / `se-1.2`; existing candidate metadata predates the current checkpoint compatibility signature. Neither is evidence for the historical success claims.
- The `OMNISTOCK_FAILED_TRAINING_CHECKPOINTS.zip` archive contains checkpoint files only. It has no episode records, seed manifest, or controller source.

The missing `se-1.5` and historical performance values were not reconstructed from the radix hint or copied from an upstream repository.

## Reconstructed reference controller

`backend/app/training/navigation_reference.py` is an isolated diagnostic controller, not an RL policy. Its time-aware mode plans in `(cell, tick)` space, checks the sampled next forklift cell, propagates patrol movement and pause probabilities for 12 ticks, handles edge swaps, expires temporary aisle blocks, reserves the higher-priority robot's path, and replans every simulation tick. It requests pickup, delivery, and charging as explicit environment service actions. Its path search is bounded at 48 ticks and uses the same route and battery environment as the learned policy.

`backend/app/environment/task_allocation.py` adds an optional cost-balanced allocator. It keeps the generated package pair multiset and per-robot package count, searches queue assignments and orders, estimates charger visits, and recomputes deadlines with the existing difficulty tightness rule. It does not edit the layout or station coordinates. The environment's default remains `random`; training, checkpoint validation, and the live simulator explicitly use `cost_balanced_v1`.

## Matched 50-seed comparison

Both runs used seeds `930000–930049` for each difficulty, `default_16x16_v1`, encoder `se-1.3`, the current difficulty/battery/event settings, and the same time-aware controller. Only task allocation differed.

| Allocation | Difficulty | Team, Wilson 95% CI | Robot 1, Wilson 95% CI | Robot 2, Wilson 95% CI |
|---|---|---:|---:|---:|
| Cost balanced | Easy | 39/50 (78%; 64.8-87.2%) | 42/50 (84%; 71.5-91.7%) | 42/50 (84%; 71.5-91.7%) |
| Cost balanced | Medium | 21/50 (42%; 29.4-55.8%) | 34/50 (68%; 54.2-79.2%) | 27/50 (54%; 40.4-67.0%) |
| Cost balanced | Hard | 5/50 (10%; 4.3-21.4%) | 20/50 (40%; 27.6-53.8%) | 14/50 (28%; 17.5-41.7%) |
| Random | Easy | 31/50 (62%; 48.2-74.1%) | 35/50 (70%; 56.2-80.9%) | 34/50 (68%; 54.2-79.2%) |
| Random | Medium | 17/50 (34%; 22.4-47.8%) | 28/50 (56%; 42.3-68.8%) | 22/50 (44%; 31.2-57.7%) |
| Random | Hard | 10/50 (20%; 11.2-33.0%) | 23/50 (46%; 33.0-59.6%) | 12/50 (24%; 14.3-37.4%) |

These are reference-controller results and are not RL results. On the same seed sets, cost-balanced allocation changed team success by +16 percentage points on Easy, +8 on Medium, and -10 on Hard. Robot 2 changed by +16, +10, and +4 points respectively; Robot 1 changed by +14, +12, and -6 points. The 50-episode intervals are wide, and the Hard team result regressed, so this pilot does not establish a robust team-level improvement or meet the 87% target.

The cost-balanced allocator's mean estimated route workload (route-time units) per robot was Easy 107.79 / 124.58, Medium 180.65 / 187.98, and Hard 252.02 / 250.64 (Robot 1 / Robot 2). These estimates show that its initial balancing objective narrows the planned-workload gap, especially on Hard. Realized energy use is still high: under cost-balanced allocation the mean Robot 2 energy consumed was 196.1 / 285.38 / 312.54 units in Easy / Medium / Hard, compared with Robot 1's 168.62 / 249.78 / 310.4. Battery depletion away from an online charger occurred for Robot 2 in 8 / 18 / 32 of 50 episodes across those levels. No forklift or robot collision and no invalid action was recorded in either run. The evidence points to energy feasibility and route cost as the principal unresolved failures; collision avoidance alone does not solve them.

The allocator is a behavior change available to training and live integration, but not a geometry or task-count change. Charging stations, battery capacity, package count, and difficulty parameters were preserved. Raw records, exact run configuration, seed manifests, failure classifications, and Wilson 95% intervals are retained under:

- `backend/results/experiments/navigation_reference/time_aware_cost_balanced_20261208T152240Z_c06a87ad/`
- `backend/results/experiments/navigation_reference/time_aware_random_20261208T152240Z_bbc94587/`

## Historical discrepancy

The available audit run used 100 seeds (`930000–930099`), the current layout identifier, `se-1.3`, random task allocation, and the then-current difficulty and battery constants. It reported 81% / 51% / 13% team success. The later claimed 200-seed 93% / 88.5% / 87% result has no local script, raw records, seed list, exact configuration, or code revision. Its layout, package ownership, battery, deadlines, event sampling, collision behavior, and success denominator therefore cannot be compared field by field.

The new controller run differs in two known ways: it uses time-indexed forklift prediction and (in one arm) the cost-balanced allocator. Its 50-seed intervals are wide and overlap the audit run's 100-seed rates for Easy and Medium; the Hard point estimate is lower for cost-balanced and higher for random allocation. The baseline static controller also incurs waits under moving hazards, while the reconstructed controller is time-indexed. Because the old controller source and later 200-seed artifacts are missing, these known differences cannot explain the discrepancy quantitatively. No configuration or causal explanation has been invented.
