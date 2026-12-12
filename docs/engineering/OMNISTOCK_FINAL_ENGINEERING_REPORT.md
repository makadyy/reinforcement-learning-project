# OMNISTOCK — Final Engineering Report

Date: 2026-12-11 · Branch: `omnistock-engineering` · Raw data: `experiments/omnistock_rl/`

> **Two kinds of result appear below and are kept apart:**
> **(A) Reference controller**: hand-written planner. **Not RL.**
> **(B) Learned RL policy**: Expected SARSA, tabular Q-tables. This is the result the project is judged on.

## 1. Final results: learned RL policy (B)

Checkpoint `experiments/omnistock_rl/checkpoints/ft51b` (encoder `se-2.1-guided`, Expected SARSA, one Q-table per robot).
Holdout seeds **990000–990499** (500 per level), never used for training or selection. Greedy (ε = 0), no learning
(the Q-table hash and update counters were checked and did not change during evaluation).

| Level | Team | Robot 1 | Robot 2 | Primary target | Stretch target |
|---|---|---|---|---|---|
| Easy | **496/500 = 99.2 %** [97.96, 99.69] | 499/500 = 99.8 % [98.88, 99.96] | 496/500 = 99.2 % [97.96, 99.69] | ≥90 ✅ | ≥95 ✅ |
| Medium | **458/500 = 91.6 %** [88.84, 93.73] | 482/500 = 96.4 % [94.38, 97.71] | 475/500 = 95.0 % [92.72, 96.59] | ≥85 ✅ | ≥90 ✅ |
| Hard | **404/500 = 80.8 %** [77.12, 84.01] | 451/500 = 90.2 % [87.28, 92.51] | 438/500 = 87.6 % [84.42, 90.21] | ≥80 ✅ (thin) | ≥85 ❌ team / ✅ robots |

Brackets show Wilson 95 % confidence intervals.
**Caveat:** the Hard team point estimate passes 80 %, but its CI lower bound is 77.1 %. Hard does **not** clear the
primary target with statistical confidence.

### Quality metrics (same 1 500 holdout episodes)

| Metric | Easy | Medium | Hard |
|---|---|---|---|
| Actual robot↔forklift collisions | 0 | 0 | 0 |
| Actual robot↔robot collisions | 0 | 0 | 0 |
| Prevented robot conflicts (env yield, *not* collisions) | 37 | 77 | 160 |
| Deadlock-like episodes (≥25 ticks no progress, or timeout) | 1 | 0 | 12 |
| Battery-depletion failures (R1 / R2) | 1 / 4 | 18 / 25 | 49 / 62 |
| Deliveries completed / packages | 1993/2000 (99.7 %) | 2921/3000 (97.4 %) | 3729/4000 (93.2 %) |
| Deliveries R1 / R2 | 999 / 994 | 1471 / 1450 | 1892 / 1837 |
| Robot fairness gap (R1−R2 success) | 0.6 pp | 1.4 pp | 2.6 pp |
| Mean episode length (ticks) | 123 | 199 | 274 |
| Policy ↔ advisor action agreement | 98.1 % | 96.8 % | 95.9 % |

Every remaining failure is **battery depletion**. There are no crashes or timeouts.

## 2. Reference controller (A): NOT RL, same holdout seeds

| Level | Team | Robot 1 | Robot 2 |
|---|---|---|---|
| Easy | 500/500 | 500 | 500 |
| Medium | 498/500 | 500 | 498 |
| Hard | 493/500 | 496 | 497 |

Starting point before this work: 81 % / 51 % / 13 % team. See `OMNISTOCK_INITIAL_DIAGNOSIS.md` for the 11 root causes fixed.

## 3. Ablation: RL without the advisor feature (`se-2.1-unguided`, same budget)

| Level | Team | R1 | R2 |
|---|---|---|---|
| Easy | 7/500 | 29 | 61 |
| Medium | 0/500 | 14 | 0 |
| Hard | 0/500 | 2 | 0 |

**Interpretation, stated plainly:** most of the learned policy's competence comes from the engineered advisor feature,
which is produced by the time-aware cooperative planner. Without it, a compact tabular state has no route information
and cannot learn the task. The RL contribution is real but narrower. Over 2 880–8 640 compact states, the policy
learns *when to follow, ignore or override* the advice. It starts at 0 % and learns to 99 / 92 / 81 %, and it picks
every action itself (it deviates from the advice on 2–4 % of ticks). It does **not** learn to plan routes from scratch.

## 4. What was built

| Area | Files |
|---|---|
| Energy-aware navigation (sticky charger commitment, dynamic distances, outage/contention, dispatch hysteresis) | `backend/app/environment/energy.py`, `env.py` |
| Time-aware routing fixes (dead robots, holdable waits, outages not walls) | `backend/app/environment/routing.py` |
| Deadlock recovery (pull-over, forklift step-aside, stable interaction leader) | `backend/app/training/navigation_reference.py` |
| Compact guided encoder se-2.1 | `backend/app/environment/guided_encoder.py` |
| Expected SARSA trainer and evaluator (Wilson CIs, quality metrics, fairness) | `backend/app/training/guided_rl.py` |
| Checkpoint encoder signature made overridable (se-1.3 behaviour unchanged) | `backend/app/algorithms/agents.py` |
| Protection manifest (audio/voice + 16×16 geometry) | `backend/tools/protection_manifest.py`, `docs/engineering/protected_manifest.json` |
| Learning-curve plots | `backend/tools/plot_learning_curves.py`, `experiments/omnistock_rl/*.png` |
| Tests | `backend/tests/test_guided_rl.py` (+ 1 updated invariant test) |

## 5. Experiment log (development seeds 960000–960199, 200 per level, team successes)

| Run | Encoder | Setup | Easy | Medium | Hard |
|---|---|---|---|---|---|
| run11/12/13 | se-2.0 | 1 500 ep, γ 0.98 | 196–199 | 176–180 | 148–160 |
| ft11/12/13 | se-2.0 | +1 200 ep fine-tune | 196–198 | 179–184 | 157–160 |
| run51/52/53 | se-2.1 (+energy margin) | 1 800 ep, γ 0.98 | 194–198 | 172–180 | 136–158 |
| ft51 | se-2.1 | +1 500 ep fine-tune, **γ 0.99** | 198 | 179 | 162 |
| run71/72/73 | se-2.1 | 2 400 ep, γ 0.99 | 194–199 | 166–180 | 141–149 |
| ft71 / ft72 | se-2.1 | +1 500 ep fine-tune | 199 / 197 | 180 / 178 | 158 / 153 |
| **ft51b (selected)** | se-2.1 | +1 500 ep, α 0.02 | **198** | **180** | **162** |

Bug found during RL work: the agent's γ (0.98) differed from the shaping γ (0.99). That breaks the policy-invariance of
potential-based shaping (Ng et al. 1999). Fixed by defaulting γ to 0.99.

## 6. Remaining bottleneck (Hard)

The failing robots deviate from the advice in one aliased situation: advice = WAIT on the way to a charger
(waiting in a charger queue or for a forklift). The policy sometimes steps left/right instead, which burns battery and
leads to depletion. The compact state cannot tell a short wait from a long one. Next steps, in order:
1. Add a feature for the wait reason / expected wait length.
2. Train longer on Hard only (fine-tune).
3. Run more seeds and keep the best by dev score.

## 7. Not done / limits

- ~~The live web simulation loads only se-1.3 checkpoints~~: integrated, see `OMNISTOCK_GUIDED_RUNTIME_INTEGRATION.md`. The se-2.1 policy was
  trained and evaluated offline but **not yet wired into the UI**.
- No safety shield is used beyond the environment's own pre-existing valid-action mask. Pure-RL and shielded numbers
  are therefore the same.
- Task counts, deadlines, battery rules, obstacle rates, difficulty values and layout are unchanged (protection check passed).

## 8. Reproduce

```
cd backend
python -m app.training.guided_rl train --episodes 1800 --seed 51 --eps-start 0.5 --schedule easy,medium,hard,hard --gamma 0.98 --out OUT/run51
python -m app.training.guided_rl train --init OUT/run51 --episodes 1500 --seed 81 --eps-start 0.1 --eps-end 0 --alpha 0.05 --schedule easy,medium,hard,hard --out OUT/ft51
python -m app.training.guided_rl train --init OUT/ft51 --episodes 1500 --seed 95 --eps-start 0.05 --eps-end 0 --alpha 0.02 --schedule easy,medium,hard,hard --out OUT/ft51b
python -m app.training.guided_rl eval --ckpt OUT/ft51b --start 990000 --n 500 --report final.json
python tools/protection_manifest.py verify
```

## 9. الملخص بالعربي

- **الـ RL الحقيقي** (Expected SARSA): سهل **99.2%**، متوسط **91.6%**، صعب **80.8%** نجاح للفريق على 500 seed جديدة لكل مستوى.
- الأهداف الأساسية (90/85/80) **اتحققت**، لكن الصعب على الحافة (أقل حد في فترة الثقة 77%).
- أهداف الـ stretch: السهل والمتوسط اتحققوا، والصعب لا (80.8% بدل 85%).
- **صفر تصادمات فعلية.** كل الفشل المتبقي سببه إن البطارية بتخلص.
- الفرق بين روبوت 1 وروبوت 2 صغير (أقل من 3 نقط).
- **المتحكم المكتوب يدوي (مش RL):** 100% / 99.6% / 98.6%.
- **بصراحة:** جزء كبير من أداء الـ RL جاي من feature النصيحة اللي بيطلعها الـ planner. من غيرها الـ RL بيجيب ~0%.
- لسه مش مربوط بواجهة المحاكاة الحية.

---

## 10. Update 2026-12-12 — full policy coverage, bonuses, training management (branch `omnistock-guided-runtime-integration`)

Earlier sections are unchanged. ft51b files, metadata, training history and `eval/final_ft51b.json` are byte-identical
(`scripts/hash_audit.py`: 6/6 OK before and after this round).

- **Every policy has solo and paired variants** in a central registry (`backend/app/services/model_registry.py`,
  `GET /api/v1/policies`): Q-Learning, SARSA, Expected SARSA, Ensemble Q-average, Ensemble majority vote, Guided
  Expected SARSA (paired = certified ft51b; solo = `expected_sarsa_guided_solo_s207` on the new versioned
  `se-2.1-guided-solo` encoder) and Hierarchical SMDP. Unavailable combinations are refused with
  `VARIANT_UNAVAILABLE` and a reason — never a fallback.
- **Seed protocol:** development 960000+, promotion gate 970000+, final holdout v2 991000+ (run once per promoted
  variant, after promotion). 990000–990499 was not reused.
- **Final holdout v2 (team success / 500 per level, easy · medium · hard):**

| Policy | Solo | Paired |
|---|---|---|
| Q-Learning | 496 · 481 · 457 | 467 · 430 · 369 |
| SARSA | 496 · 485 · 466 | 491 · 460 · 382 |
| Expected SARSA | 496 · 486 · 475 | 477 · 446 · 383 |
| Ensemble Q-average | 496 · 486 · 473 | 491 · 457 · 409 |
| Ensemble majority vote | 496 · 486 · 472 | 490 · 446 · 397 |
| Guided Expected SARSA | 496 · 486 · 475 (fine-tune; no measurable gain over its parent) | ft51b: 99.2% · 91.6% · 80.8% (990000+, certified) |
| Hierarchical SMDP | 499 · 495 · 495 | 491 · 473 · 395 |

- **Bonuses:** see `OMNISTOCK_BONUS_IMPLEMENTATION_REPORT.md` (multi-agent, online learning with measured child
  identity, HRL, adaptive difficulty with hysteresis/cooldown, voice GMM-HMM — partial: synthetic data only).
- **Training management:** process-based jobs (`/api/v1/training/jobs`) with real per-episode progress,
  pause/resume/cancel, evaluation jobs per split, and a two-step explicit promotion.
- **Verification:** `OMNISTOCK_FULL_CONFIGURATION_TEST_REPORT.md` (168 runtime configurations),
  `OMNISTOCK_MODEL_COMPATIBILITY_MATRIX.md`, `OMNISTOCK_COMPLETE_FEATURE_TRACEABILITY.md`, CI in
  `.github/workflows/omnistock-ci.yml`, reproduction in `scripts/reproduce.sh`.
- **Limits:** flat paired runs are single-stage (no fine-tune) and stay below ft51b on hard; HRL final holdout was
  run before its promotion gate (disclosed); voice is not validated on human recordings.
