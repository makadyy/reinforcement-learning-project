# OMNISTOCK — Research Review (design choices for the RL fix)

## 1. Why tabular RL on se-1.3 failed

Tabular methods need repeated visits to each state. With absolute position, carrying flag, battery,
forklift and teammate features, se-1.3 spans ~10¹³ states; training reached a few hundred thousand.
Most evaluation states were never seen → greedy action is effectively random → 0 % success.
This is the classic curse of dimensionality for tabular RL (Sutton & Barto, *RL: An Introduction*, ch. 8–9).

## 2. Options considered

| Option | Verdict |
|---|---|
| Train se-1.3 longer | Rejected — coverage grows linearly, state space is astronomically larger |
| Function approximation (DQN) | Out of scope: project is explicitly tabular (Q-Learning / SARSA / Expected SARSA), UI and checkpoint format assume Q-tables |
| Hierarchical RL / options (Sutton, Precup & Singh 1999) | Good fit conceptually; heavier to implement and to explain |
| **Compact engineered observation + tabular Expected SARSA** | **Chosen.** Keep primitive actions and the mask; replace absolute coordinates by a few decision-relevant features, one of which is advice from a time-aware cooperative path planner |

## 3. Chosen design: `se-2.0-guided`

- Features: advisor action (8), advice-is-valid (2), navigating to charger (2), carrying (2), battery band (5),
  teammate distance (3), stagnation (3) → **2 880 states**.
- Algorithm: Expected SARSA (van Seijen et al., 2009) — lower variance than SARSA, on-policy-safe under the
  ε-greedy exploration used in training; bootstrap over the *valid-action mask*.
- Reward: unchanged environment reward + existing potential-based shaping (Ng, Harada & Russell 1999), which
  preserves the optimal policy.
- Independent Q-table per robot (`RobotPolicySet`), shared environment.
- Training seeds `seed·10⁶ + 100 000 + episode` never overlap evaluation seeds (990 000+).

## 4. Honesty constraints on this design

- The advisor is an **input feature**, not an override. The learned policy chooses every action; it may and
  does deviate. Evaluation reports the *agreement rate* with the advisor.
- An **ablation** (`se-2.0-unguided`, advisor feature zeroed) is trained with the same budget and reported, so the
  contribution of the engineered feature is visible.
- The reference controller numbers are listed separately and labelled as hand-written.
