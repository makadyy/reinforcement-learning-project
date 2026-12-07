# OMNI Warehouse Robot: Reinforcement Learning Project

OMNI, an autonomous warehouse robot, gets a new order each episode. It has to drive to the pod that holds the item, carry the pod to the packing station, and deliver it before the deadline. Along the way it has to manage its battery and avoid a worker walking through the aisles.

## Run it
```
python train.py      # trains all agents and runs the experiments (~5 min); writes models/ and results/
python server.py     # 3D simulation -> http://localhost:8770
```
Requires `numpy` and `matplotlib`. The 3D view loads Three.js from a CDN, so it needs internet access.

## RL formulation
| Part | Definition |
|---|---|
| Agent | The drive-unit robot |
| Environment | A 9×7 warehouse grid with shelves (blocked), 4 pod pick-up points, a packing station `P` and a charger `C` |
| State | robot (x, y), carrying pod (0/1), battery level (6 levels), ordered pod (1–4), worker position on their patrol (10 phases) = 30,240 states |
| Actions | Up, Down, Left, Right, Wait (Wait on the charger = recharge +6) |
| Reward | −1 per step; −3 for bumping a shelf or wall; +10 for picking the pod; +50 for delivering it; −40 for a collision with the worker; −40 for a dead battery; −10 for missing the deadline |
| Episode ends | delivered (success), collision, battery reaches 0, or step limit (deadline) |

**Challenging features:**
1. **Limited battery.** Every move costs energy. The robot must decide when to detour to the charger.
2. **Moving obstacle.** A worker patrols the middle aisle. Touching them ends the episode.
3. **Random events.** The floor is slippery: the robot may slide sideways instead of moving as asked.
4. **Random orders and a deadline.** The ordered pod changes every episode, and there is a step limit.

**Difficulty levels (L0–L3).** These change the slip chance, the starting battery and the deadline. They are used to test agents under different conditions.

## Algorithms (3 genuinely different ones)
- **Q-Learning.** Off-policy TD: it updates towards the best next action (`max Q`).
- **SARSA.** On-policy TD: it updates towards the action it actually takes next.
- **Monte Carlo.** First-visit; step size = max(1/N, α). There is no bootstrapping: it waits for the episode to end and learns from the real return G.
  Note: potential-based shaping telescopes inside a full return (it only adds −Φ(s), the same for every action), so it cannot help MC. That is one reason MC learns slowest here.

All three are trained with the same seed, episodes, ε-schedule (1.0 → 0.05), α = 0.1 and γ = 0.97.

**Reward shaping during learning.** Learning uses potential-based shaping, F = γΦ(s′) − Φ(s):
- Φ = −(moves still needed to finish the order).
- When the battery can't cover the trip, Φ routes through the charger instead.

By Ng et al. (1999), this kind of shaping does not change the optimal policy; it only speeds up learning. All reported rewards are the real environment rewards.

## Ensemble Agent
- **Majority Vote.** Each of the 3 trained agents votes for its greedy action. Ties are broken by the averaged normalized Q-values.
- **Q-Value Averaging.** Each agent's Q-row is min-max normalized (the algorithms learn different value scales), the rows are averaged, and the agent takes the argmax.

## GUI (3D, browser)
- You choose an agent (Q-Learning, SARSA, Monte Carlo, either ensemble, or online), a difficulty level, and whether the layout has changed.
- The server runs the **real trained Q-tables** in the real environment. The browser only draws the result.
- It shows Total Reward, Steps, Battery, Carrying, the current event, and per-agent Success Rate and average reward.
- The training plots are shown in the right-hand panel.

## Bonus challenges implemented
- **Bonus 3: Online RL.** The layout changes (a pallet blocks the middle aisle). An agent that keeps learning while it works (Q-learning updates every step, ε = 0.03) is compared with the fixed trained policy. See `results/bonus_online.png`.
- **Bonus 4: Adaptive environment.** During training, the difficulty rises when the rolling success rate is above 80% and drops when it is below 40%. The result is compared with training directly on the hardest level. See `results/bonus_adaptive.png`.

## Outputs
- `results/learning_curves.png`: reward and success rate per episode (learning speed and convergence)
- `results/agent_comparison.png`: the 3 agents and the 2 ensembles on 500 test episodes
- `results/conditions.png`: success rate on difficulty levels L0–L3
- `results/summary.json`: all the numbers
