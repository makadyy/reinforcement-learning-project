"""Generate docs/engineering/OMNISTOCK_MODEL_COMPATIBILITY_MATRIX.md from the LIVE registry.

Every number comes from a SHA-bound evaluation report the registry accepted; nothing is typed by hand.
  cd backend && python tools/model_matrix_doc.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
ROOT = BACKEND.parent
sys.path.insert(0, str(BACKEND))

from app.services.model_registry import ModelRegistry  # noqa: E402

OUT = ROOT / "docs" / "engineering" / "OMNISTOCK_MODEL_COMPATIBILITY_MATRIX.md"
BONUS = ROOT / "experiments" / "omnistock_rl" / "bonus"


def fmt(rep, lv):
    if not rep or lv not in rep["levels"]:
        return "—"
    r = rep["levels"][lv]
    lo, hi = r.get("team_ci95") or (None, None)
    ci = f" [{lo * 100:.1f}–{hi * 100:.1f}]" if lo is not None else ""
    return f"{r['team_count']}/{r['n']}{ci}"


def main():
    reg = ModelRegistry()
    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    L = ["# OMNISTOCK — Model Compatibility Matrix", "",
         f"Generated from the live registry by `backend/tools/model_matrix_doc.py` "
         f"({datetime.now(timezone.utc).isoformat(timespec='seconds')}, git {head}).", "",
         "A variant is **available** only when its manifest, files, SHA-256 hashes, encoder, robot ids and pair id all "
         "validate. Team success = all robots finished; values are successes/episodes with Wilson 95% CI (%). "
         "Only reports whose `checkpoint_identity` matches the variant's files are shown.", "",
         "Seed splits: development 960000+ (200/level), promotion gate 970000+ (300/level), final holdout v2 991000+ "
         "(500/level, run once after promotion). 990000–990499 was consumed by ft51b's final evaluation and is never "
         "used for tuning.", "",
         "## Availability", "",
         "| Policy | Family | Solo (1 robot) | Paired (2 robots) |", "|---|---|---|---|"]
    view = reg.policies_view()
    for row in view:
        cells = []
        for n in ("1", "2"):
            v = row["variants"][n]
            if v["available"]:
                tag = " · certified baseline" if v["certified_baseline"] else ""
                cells.append(f"✅ `{v['checkpoint_id']}` ({v['encoder']}){tag} · eval: {v['evaluation_status']}")
            else:
                cells.append(f"❌ {v['reason']}")
        L.append(f"| {row['label']} (`{row['id']}`) | {row['family']} | {cells[0]} | {cells[1]} |")
    for key, title in (("development", "Development split"), ("promotion_gate", "Promotion gate"),
                       ("final", "Final holdout v2 (991000+, run once)")):
        L += ["", f"## {title} — team success", "", "| Policy | Robots | Easy | Medium | Hard | Binding |",
              "|---|---|---|---|---|---|"]
        for row in view:
            for n in ("1", "2"):
                if not row["variants"][n]["available"]:
                    continue
                ev = reg.evaluation(row["id"], int(n))
                rep = ev.get(key)
                b = (ev.get(f"{key}_binding") or {}).get("status", "—")
                L.append(f"| {row['label']} | {n} | {fmt(rep, 'easy')} | {fmt(rep, 'medium')} | {fmt(rep, 'hard')} | {b} |")
    L += ["", "## Per-robot and multi-agent metrics (promotion gate, hard)", "",
          "| Policy | Robots | robot_1 | robot_2 | Fairness gap (pp) | Collisions | Deadlock eps | Energy failures | Throughput /100 steps |",
          "|---|---|---|---|---|---|---|---|---|"]
    for row in view:
        for n in ("1", "2"):
            if not row["variants"][n]["available"]:
                continue
            rep = reg.evaluation(row["id"], int(n)).get("promotion_gate")
            if not rep or "hard" not in rep["levels"]:
                continue
            h = rep["levels"]["hard"]
            r2 = f"{h.get('robot_2_count')}/{h['n']}" if h.get("robot_2_count") is not None else "—"
            L.append(f"| {row['label']} | {n} | {h.get('robot_1_count')}/{h['n']} | {r2} | {h.get('fairness_gap_pp', '—')} | "
                     f"{h.get('collisions', '—')} | {h.get('deadlock_episodes', '—')} | {h.get('energy_failures', '—')} | "
                     f"{round(h['throughput_deliveries_per_100_steps'], 2) if h.get('throughput_deliveries_per_100_steps') is not None else '—'} |")
    if BONUS.is_dir():
        L += ["", "## Bonus experiments (development seeds)", ""]
        for p in sorted(BONUS.glob("*.json")):
            d = json.loads(p.read_text(encoding="utf-8"))
            if d["experiment"] == "online_vs_fixed":
                f, o, g = d["fixed"], d["online_during_learning"], d["online_child_greedy_after_learning"]
                L.append(f"- `{p.name}` ({d['difficulty']}, n={d['num_robots']}): fixed {f['team_success']}/{f['episodes']}, "
                         f"online during learning {o['team_success']}/{o['episodes']}, child greedy after learning "
                         f"{g['team_success']}/{g['episodes']}; child weights differ: {d['child_weights_differ_from_parent']}; "
                         f"parent files unchanged: {d['parent_files_unchanged']}.")
            else:
                f, a = d["fixed"], d["adaptive"]
                L.append(f"- `{p.name}` (n={d['num_robots']}): fixed {d['fixed_level']} {f['team_success']}/{f['episodes']} "
                         f"(return {f['avg_return']:.1f}); adaptive {a['team_success']}/{a['episodes']} "
                         f"(return {a['avg_return']:.1f}), levels {d['adaptive_level_counts']}, "
                         f"{len(d['adaptive_transitions'])} transitions; parent files unchanged: {d['parent_files_unchanged']}.")
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
