# Final evaluation

## Learned policies

The new pilot uses 100 evaluation episodes per difficulty, below the required final validation size, and none of its rates passed. The intervals below are Wilson 95% intervals; at 0/100 the lower limit is 0 and the upper limit is 3.70%.

| Difficulty | Team Success | Robot 1 | Robot 2 | Avg Deliveries | Wilson 95% CI (team) |
|---|---:|---:|---:|---:|---|
| Easy | 0/100 (0%) | 0/100 (0%) | 0/100 (0%) | 0.28 / 4 | [0%, 3.70%] |
| Medium | 0/100 (0%) | 0/100 (0%) | 0/100 (0%) | 0.19 / 6 | [0%, 3.70%] |
| Hard | 0/100 (0%) | 0/100 (0%) | 0/100 (0%) | 0.20 / 8 | [0%, 3.70%] |

Per-robot outcomes:

| Difficulty | Robot 1 failures | Robot 2 failures |
|---|---|---|
| Easy | 73 timeout; 27 battery depletion | 80 timeout; 20 battery depletion |
| Medium | 54 battery depletion; 46 timeout | 48 battery depletion; 52 timeout |
| Hard | 84 battery depletion; 16 timeout | 82 battery depletion; 18 timeout |

The previous 9,000-episode candidates also recorded 0/400 Team, Robot 1, and Robot 2 success on all difficulties. That legacy dataset predates the current safety and checkpoint changes and is not pooled with the new pilot.

## Reference controller (not RL)

The separate 100-seed shortest-static-path controller achieved team success of 81% Easy, 51% Medium, and 13% Hard; Robot 2 was 83%, 62%, and 29%. Wilson 95% team intervals were [72.2%, 87.5%], [41.3%, 60.6%], and [7.8%, 21.0%]. This is a diagnostic reference only and fails the target as well.

## Decision

No checkpoint pair was selected or promoted. The 87% release requirement is unmet by a wide margin. The `backend/data/checkpoints/` production pair was not overwritten. Raw pilot rows are retained at `backend/results/experiments/audit_pilot_20261208T143035Z/`.
