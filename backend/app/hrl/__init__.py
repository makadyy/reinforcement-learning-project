"""Hierarchical RL (options / SMDP manager-worker) for OMNISTOCK.

Two decision levels:
  * High level  -- a tabular SMDP manager per robot chooses an *option* (subgoal):
    GO_TO_TASK_STATION, GO_CHARGE or YIELD (``options.py``).
  * Low level   -- a tabular worker per (robot, option) chooses every primitive
    action UP/DOWN/LEFT/RIGHT/WAIT/CHARGE/PICKUP/DELIVER under the env mask.

See ``policy.HierarchicalPolicySet`` for the runtime interface and
``train.py`` for the trainer / evaluator CLI.
"""
from .options import OPTIONS_VERSION, OPTION_NAMES  # noqa: F401
from .policy import HierarchicalPolicySet, checkpoint_identity  # noqa: F401
