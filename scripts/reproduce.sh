#!/usr/bin/env bash
# Reproduce OMNISTOCK compact-policy training, evaluation, promotion and reports.
# Bounded parallelism for a Ryzen 7 6800HS / 16 GB (max 6 training processes, eval workers=6).
# Usage: scripts/reproduce.sh {audit|smoke|train|evaluate|final|matrix|bonus|all}
set -euo pipefail
cd "$(dirname "$0")/../backend"
PY=${PY:-.venv/Scripts/python}; [ -x "$PY" ] || PY=python
EXP=../experiments/omnistock_rl; CK=$EXP/checkpoints; EV=$EXP/eval; mkdir -p "$EV" "$EXP/logs"
RUNS="q_learning:1:201 q_learning:2:202 sarsa:1:203 sarsa:2:204 expected_sarsa:1:205 expected_sarsa:2:206"
name() { local v=solo; [ "$2" = 2 ] && v=paired; echo "${1}_${v}_s$3"; }

case "${1:-all}" in
audit)  $PY ../scripts/hash_audit.py && $PY tools/protection_manifest.py verify ;;
smoke)  $PY -m pytest -q -p no:cacheprovider tests ;;
train)
  for r in $RUNS; do IFS=: read a n s <<<"$r"; o=$(name $a $n $s)
    [ -e "$CK/$o" ] && { echo "skip $o (exists)"; continue; }
    $PY -m app.training.compact_rl train --algorithm $a --robots $n --episodes 2400 --seed $s --out "$CK/$o" \
        --schedule easy,medium,hard,hard > "$EXP/logs/$o.log" 2>&1 &
  done; wait
  # Guided solo: low-alpha fine-tune lineage from the Expected SARSA solo run (mirrors ft51b's lineage).
  [ -e "$CK/expected_sarsa_guided_solo_s207" ] || $PY -m app.training.compact_rl finetune \
      --from "$CK/expected_sarsa_solo_s205" --episodes 1200 --seed 207 --alpha 0.02 --out "$CK/expected_sarsa_guided_solo_s207"
  ;;
evaluate)
  for d in "$CK"/*_s20[1-7]; do o=$(basename "$d")
    for split in development promotion_gate; do
      [ -e "$EV/${split}__$o.json" ] || $PY -m app.training.compact_rl eval --ckpt "$d" --split $split --workers 6 --report "$EV/${split}__$o.json"
    done
  done ;;
final)  # run ONCE per promoted variant, after all tuning/promotion decisions are frozen
  echo "per variant: compact_rl eval --split final_holdout_v2 --report X, then model_registry attach-report --key final --report X" ;;
matrix) $PY tools/config_matrix.py ;;
bonus)
  $PY -m app.training.bonus_experiments online   --ckpt "$CK/expected_sarsa_paired_s206" --episodes 150
  $PY -m app.training.bonus_experiments adaptive --ckpt "$CK/expected_sarsa_paired_s206" --episodes 150 ;;
all) "$0" audit; "$0" train; "$0" evaluate; "$0" matrix; "$0" bonus; "$0" audit ;;
*) echo "usage: $0 {audit|smoke|train|evaluate|final|matrix|bonus|all}"; exit 2 ;;
esac
