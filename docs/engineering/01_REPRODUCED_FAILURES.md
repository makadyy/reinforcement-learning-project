# Reproduced and preserved failures

## Existing 9,000-episode failure evidence

The local stored artifacts match the reported seed-9 / 9,000-episode run. Candidate metadata records 9,000 episodes and the `se-1.3` layout. The stored evaluation has 400 fixed seeds (900000–900399) per difficulty and per policy. Team, Robot 1, and Robot 2 success are all 0/400 for Q-Learning, SARSA, Expected SARSA, and both ensembles.

Across those runs, failures are principally battery depletion and forklift collision. For example, Q-Learning / Easy records 311 and 326 battery-depletion outcomes and 88 and 74 collision outcomes for Robots 1 and 2. Q-Learning / Hard records 259/232 forklift collisions and 141/168 battery failures. Average deliveries are only 0.15–0.50 depending on algorithm and difficulty. Historical files were read, not overwritten.

The current seed-9 generator produced 9,000 unique training seeds and zero overlap with the stored 400-seed evaluation set. The separate reported seed-17/500-seed generator likewise produced 500 unique seeds and zero overlap with 930000–930499. The updated training entry point now checks the actual evaluation set passed to each worker; a 500-seed regression test verifies this.

## Focused implementation reproductions

- `python -m pytest -q tests` initially passed 44 tests with one pytest cache permission warning. The final invocation is recorded in `03_IMPLEMENTATION_REPORT.md`.
- The pre-fix terminal update path passed `terminated` to the learner and only tested that field. A timeout has `truncated=True`, `terminated=False`, and thus bootstrapped through a task failure. New call sites use `task_terminal(terminated, truncated)`.
- Before the predictive mask, a reproduced action could move a robot into a forklift’s next cell; the environment then declared a terminal collision. When a forklift would yield because another robot blocked its planned next cell, the raw planned forklift position also disagreed with its resolved position. Regression tests now cover both paths.
- Historical `evaluation.json` is an existing 400-seed record, not a rerun. A fresh 500-episode Q-Learning pilot was run after the changes and evaluated on 100 fixed seeds per difficulty. It still achieved 0/100 team and per-robot success across all three levels. Raw records are retained in `backend/results/experiments/audit_pilot_20261208T143035Z/`.

## Controlled reference-controller check

A separate deterministic shortest-static-path reference controller was evaluated on the same 100 seeds per difficulty. It is not a learned policy. Team success was 81/100 Easy, 51/100 Medium, and 13/100 Hard. Robot 2 success was 83%, 62%, and 29%. Hard failures were dominated by battery depletion (62 Robot 1 and 64 Robot 2 cases). The complete per-episode records are in `reference_planner_episode_records.json` in the pilot folder.

These numbers show that dynamic obstacles, energy, and long-horizon task completion remain difficult even for a goal-directed reference. They do not establish planner or learned-policy acceptance.
