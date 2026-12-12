"""Closed command vocabulary for the GMM-HMM recognizer.

Every class maps to canonical command text that is executed by app/assistant/commands.py (the SAME
keyword-rule registry the typed / browser-transcribed commands use), so authorization and safety checks
stay in one place. `intent` is the commands.py intent that canonical text resolves to (checked by tests).

`report` is the only class without a commands.py intent (commands.py has no report rule and is a protected
file). It is read-only: it speaks the summary of the latest finished episode produced by the same
build_report() that serves GET /api/v1/report, and opens the /report page. It never changes simulation state.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class VoiceCommand:
    label: str          # model class / folder name
    phrase: str         # what the user says (also used by the synthetic smoke-test generator)
    text: Optional[str]  # canonical text for assistant/commands.py (None -> read-only special handler)
    intent: str         # expected commands.py intent name (or "report")
    group: str


COMMANDS: tuple[VoiceCommand, ...] = (
    VoiceCommand("start", "start simulation", "start simulation", "start", "Simulation"),
    VoiceCommand("pause", "pause simulation", "pause", "pause", "Simulation"),
    VoiceCommand("resume", "resume simulation", "resume", "resume", "Simulation"),
    VoiceCommand("speed_up", "speed up", "faster", "speed", "Simulation"),
    VoiceCommand("slow_down", "slow down", "slower", "speed", "Simulation"),
    VoiceCommand("policy_q_learning", "use Q learning", "use q learning", "agent", "Policy"),
    VoiceCommand("policy_sarsa", "use Sarsa", "use sarsa", "agent", "Policy"),
    VoiceCommand("policy_expected_sarsa", "use expected Sarsa", "use expected sarsa", "agent", "Policy"),
    VoiceCommand("difficulty_easy", "difficulty easy", "set difficulty easy", "difficulty", "Difficulty"),
    VoiceCommand("difficulty_medium", "difficulty medium", "set difficulty medium", "difficulty", "Difficulty"),
    VoiceCommand("difficulty_hard", "difficulty hard", "set difficulty hard", "difficulty", "Difficulty"),
    VoiceCommand("online_on", "online learning on", "online learning on", "online", "Learning"),
    VoiceCommand("online_off", "online learning off", "online learning off", "online", "Learning"),
    VoiceCommand("robot_status", "robot status", "robot status", "status", "Status"),
    VoiceCommand("task_progress", "task progress", "progress", "score", "Status"),
    VoiceCommand("alerts", "any alerts", "any alerts", "events", "Status"),
    VoiceCommand("report", "episode report", None, "report", "Status"),
)

BY_LABEL = {c.label: c for c in COMMANDS}
LABELS = tuple(c.label for c in COMMANDS)

# Out-of-vocabulary phrases: used only to measure / calibrate rejection (never trained as a class).
OOV_PHRASES = (
    "open the window", "what time is it", "banana bread", "turn left now", "hello there",
    "play some music", "call my mother", "the weather today", "seven eleven", "stop the music",
)
OOV_LABEL = "_oov"


def catalog() -> list[dict]:
    return [{"label": c.label, "phrase": c.phrase, "intent": c.intent, "group": c.group,
             "executes": c.text if c.text else "read-only episode report summary"} for c in COMMANDS]
