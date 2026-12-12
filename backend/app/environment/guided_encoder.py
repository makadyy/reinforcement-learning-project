"""se-2.1-guided: compact, route-guidance-augmented tabular state encoder.

Why a new encoder (not a rename of se-1.3, and not the historical se-1.5)
-------------------------------------------------------------------------
se-1.3 encodes absolute (x, y) plus 17 local features: a 16.3-trillion state
space. A 9,000-episode run visited only ~0.3M rows and reached 0% success; a
tabular learner cannot both learn time-aware multi-agent routing around moving
forklifts *and* energy planning from that sparse coverage. The historical se-1.5
implementation was never recovered, so it is not reconstructed here.

se-2.0-guided keeps the learned policy tabular and primitive-action based (the
policy still chooses UP/DOWN/LEFT/RIGHT/WAIT/CHARGE/PICKUP/DELIVER every tick
under the environment's valid-action mask), but replaces absolute position with
an *advisory* feature: the action proposed by the time-aware cooperative route
advisor (``ReferenceController``).  The policy is free to ignore the advice; it
learns from reward which action to take in each compact situation.

IMPORTANT (directive §0 / §9): this is a learned policy with an engineered
observation. The advisor is an input feature, never an override: no action is
replaced after the policy chooses it. Reports must show the agreement rate
between the learned action and the advice, and the ablation without advice.

Feature order and radices
-------------------------
  advice            8   advisor action id (0..7)
  advice_valid      2   advice is allowed by the current mask
  nav_kind          2   0 task station, 1 charger
  stage             2   0 heading to pickup, 1 carrying
  battery_bucket    5   20 % bands
  teammate_near     3   Manhattan distance 0-1 / 2-3 / >=4 or inactive
  stagnation        3   no-progress ticks <3 / <7 / >=7
  energy_margin     3   battery - required_energy: <5 / <20 / >=20  (added in se-2.1:
                        se-2.0 aliased energy-critical and relaxed situations; Hard plateaued at ~80 %)
"""
from __future__ import annotations

import math

from .layout import CHARGERS

GUIDED_ENCODER_VERSION = "se-2.1-guided"
GUIDED_FEATURE_ORDER = ["advice", "advice_valid", "nav_kind", "stage", "battery_bucket",
                        "teammate_near", "stagnation", "energy_margin"]
GUIDED_RADICES = [8, 2, 2, 2, 5, 3, 3, 3]
GUIDED_STATE_SPACE = math.prod(GUIDED_RADICES)

# Ablation: same encoder without the advisor feature (advice fixed to 0, valid 0).
UNGUIDED_ENCODER_VERSION = "se-2.1-unguided"


def encode(features):
    if len(features) != len(GUIDED_RADICES):
        raise ValueError(f"Expected {len(GUIDED_RADICES)} features, got {len(features)}")
    sid = 0
    for value, radix in zip(features, GUIDED_RADICES):
        value = int(value)
        if not 0 <= value < radix:
            raise ValueError(f"Feature {value} outside radix {radix}")
        sid = sid * radix + value
    return sid


def decode(state_id):
    if not 0 <= int(state_id) < GUIDED_STATE_SPACE:
        raise ValueError("state id out of range")
    value, out = int(state_id), [0] * len(GUIDED_RADICES)
    for i in range(len(GUIDED_RADICES) - 1, -1, -1):
        value, out[i] = divmod(value, GUIDED_RADICES[i])
    return tuple(out)


class RouteAdvisor:
    """Computes the cooperative advisor action for every active robot once per tick."""

    def __init__(self):
        from app.training.navigation_reference import ReferenceController
        self.controller = ReferenceController("time_aware")
        self._key = None
        self._advice = {}

    def reset(self):
        self.controller.reset()
        self._key = None
        self._advice = {}

    def advice(self, env):
        key = (id(env), env.episode_seed, env.step_count, tuple(env.active_ids()))
        if key != self._key:
            self._advice = self.controller.act_all(env) if env.active_ids() else {}
            self._key = key
        return self._advice


def features(env, robot_id, advice_action, guided=True):
    robot = env.robots[robot_id]
    mask = env.valid_actions(robot_id)
    nav = env.navigation_target_cell(robot)
    nav_kind = 1 if (nav is not None and nav in CHARGERS and nav != env.target_cell(robot)) else 0
    stage = 1 if robot.carrying else 0
    battery = min(4, max(0, int(robot.battery // 20)))
    near = 2
    for other_id, other in env.robots.items():
        if other_id != robot_id and other.status == "active":
            d = abs(other.pos[0] - robot.pos[0]) + abs(other.pos[1] - robot.pos[1])
            near = 0 if d <= 1 else 1 if d <= 3 else 2
    stagnation = 0 if robot.no_progress_steps < 3 else 1 if robot.no_progress_steps < 7 else 2
    if guided:
        adv = int(advice_action)
        adv_valid = int(bool(mask[adv]))
    else:
        adv, adv_valid = 0, 0
    margin = robot.battery - env.required_energy(robot)
    energy = 0 if margin < 5 else 1 if margin < 20 else 2
    return [adv, adv_valid, nav_kind, stage, battery, near, stagnation, energy]


def observe(env, robot_id, advisor, guided=True):
    advice = advisor.advice(env).get(robot_id, 4) if guided else 4
    return encode(features(env, robot_id, advice, guided)), advice


# ---------------------------------------------------------------------------
# Solo variant (one robot). A separate, versioned encoder rather than a paired
# table fed a constant teammate value: the teammate feature is removed, so a
# solo Q-table can never be confused with (or loaded as) a paired one.
# ---------------------------------------------------------------------------
SOLO_ENCODER_VERSION = "se-2.1-guided-solo"
SOLO_FEATURE_ORDER = [f for f in GUIDED_FEATURE_ORDER if f != "teammate_near"]
SOLO_RADICES = [r for f, r in zip(GUIDED_FEATURE_ORDER, GUIDED_RADICES) if f != "teammate_near"]
SOLO_STATE_SPACE = math.prod(SOLO_RADICES)

ENCODER_SPECS = {
    GUIDED_ENCODER_VERSION: {"feature_order": list(GUIDED_FEATURE_ORDER), "radices": list(GUIDED_RADICES),
                             "state_space": GUIDED_STATE_SPACE, "guided": True, "num_robots": 2},
    UNGUIDED_ENCODER_VERSION: {"feature_order": list(GUIDED_FEATURE_ORDER), "radices": list(GUIDED_RADICES),
                               "state_space": GUIDED_STATE_SPACE, "guided": False, "num_robots": 2},
    SOLO_ENCODER_VERSION: {"feature_order": list(SOLO_FEATURE_ORDER), "radices": list(SOLO_RADICES),
                           "state_space": SOLO_STATE_SPACE, "guided": True, "num_robots": 1},
}


def encoder_for(num_robots):
    """The compact advisor-guided encoder version for a robot count."""
    return SOLO_ENCODER_VERSION if int(num_robots) == 1 else GUIDED_ENCODER_VERSION


def encode_with(version, feats):
    spec = ENCODER_SPECS[version]
    if len(feats) != len(spec["radices"]):
        raise ValueError(f"Expected {len(spec['radices'])} features for {version}, got {len(feats)}")
    sid = 0
    for value, radix in zip(feats, spec["radices"]):
        value = int(value)
        if not 0 <= value < radix:
            raise ValueError(f"Feature {value} outside radix {radix}")
        sid = sid * radix + value
    return sid


def observe_with(version, env, robot_id, advisor):
    """Observation (state id, advice) for any registered compact encoder version."""
    spec = ENCODER_SPECS[version]
    if version == SOLO_ENCODER_VERSION and len(env.robot_ids) != 1:
        raise ValueError("se-2.1-guided-solo is only defined for one-robot environments")
    advice = advisor.advice(env).get(robot_id, 4) if spec["guided"] else 4
    feats = features(env, robot_id, advice, spec["guided"])
    if version == SOLO_ENCODER_VERSION:
        feats = [v for f, v in zip(GUIDED_FEATURE_ORDER, feats) if f != "teammate_near"]
    return encode_with(version, feats), advice
