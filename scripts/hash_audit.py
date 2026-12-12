"""Verify ft51b (npz, metadata, history, final report) is byte-identical to docs/engineering/ft51b_baseline_audit.json."""
import hashlib, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.join(ROOT, "experiments", "omnistock_rl")
audit = json.load(open(os.path.join(ROOT, "docs", "engineering", "ft51b_baseline_audit.json"), encoding="utf-8"))
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest() if os.path.exists(p) else None
checks = []
for rid, row in audit["robots"].items():
    base = os.path.join(EXP, "checkpoints", "ft51b", f"expected_sarsa_{rid}")
    checks += [(f"{rid}.npz", sha(base + ".npz"), row["npz_sha256_actual"]),
               (f"{rid}.json", sha(base + ".json"), row["metadata_file_sha256"])]
checks += [("training_history.json", sha(os.path.join(EXP, "checkpoints", "ft51b", "training_history.json")),
            audit["ft51b/training_history.json_sha256"]),
           ("eval/final_ft51b.json", sha(os.path.join(EXP, "eval", "final_ft51b.json")), audit["eval/final_ft51b.json_sha256"])]
bad = 0
for name, got, want in checks:
    print(f"{name:24s} {got} {'OK' if got == want else 'MISMATCH (expected ' + str(want) + ')'}")
    bad += got != want
sys.exit(1 if bad else 0)
