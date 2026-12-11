# Experiment protocol

## Fixed suites and seed separation

- Historical evaluation suite: 900000–900399 (400 seeds), preserved only as historical evidence.
- New pilot suite: 930000–930099 (100 seeds per difficulty). The 500 actual training episode seeds were unique and had zero overlap with evaluation.
- For candidate validation, the training CLI now defaults to the fixed 900000–900499 suite and refuses promotion below 500 episodes. Training workers receive the full evaluation seed set and deterministically retry any seed collision.
- Keep a separate final holdout suite outside `900000–900499` for eventual release validation. Do not tune against it.

## Candidate comparison

The audit ran one inexpensive Q-Learning pilot: 500 easy training episodes, seed 3417, independent per-robot tables, shared team reward, no curriculum; then 100 fixed seeds for each difficulty. The recorded raw data and manifest are under `backend/results/experiments/audit_pilot_20261208T143035Z/`. No checkpoint was written or promoted.

The reference controller was run on the identical evaluation seeds in a separate record file. It is a static-distance navigation baseline with charging and environment safety rules; its results must not be labeled RL results.

Future ablations should compare, on exactly the same seeds: baseline tabular policies; terminal-target correction; predictive safety masks; charger-directed action masks; cost-aware package ownership; and only then shared vs independent policies or a learned priority manager. Log separate per-robot failures, deliveries, steps, battery consumed/charged, charge stops, invalid actions, yields, collisions, and timeout counts. Save raw episode rows and Wilson intervals for each binomial rate.

The 87% target requires at least 500 independent evaluation episodes per difficulty for each selected candidate and all nine observed rates (team, Robot 1, Robot 2 × three difficulties) strictly above 87%. Report Wilson 95% intervals and separate multi-run training variability. No model currently passes; no policy pair may be promoted.

## Research relevance

RHCR frames lifelong MAPF as repeated bounded-window conflict resolution and replanning; that is a credible future navigation layer for this two-robot environment, but the current repair is only a local safety mask, not RHCR. The 2026 RL-guided prioritized-planning paper uses learning for priority assignment while a planner handles path interactions, a more plausible next architecture than asking a huge sparse table to learn every collision trajectory. The 2026 energy-constrained hybrid-repair article explicitly couples charging, energy, conflicts, and local repair; it also reports simulation-only evidence and limited learning performance. These papers support testing a bounded planner plus learned task/priority decisions, but do not validate OMNISTOCK metrics or the current implementation. Sources: [JAIR 2026 RL-RH-PP](https://doi.org/10.1613/jair.1.20611), [AAAI 2021 RHCR](https://arxiv.org/abs/2005.07371), [Electronics 2026 ECR-HR](https://www.mdpi.com/2079-9292/15/12/2719).
