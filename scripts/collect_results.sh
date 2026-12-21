#!/usr/bin/env bash
# Copies the small result files that the experiment scripts leave inside runs/ to the places report/make_tables.py reads:
#   results/pilots/<experiment>.json                      the step-60 dev accuracies of the learning-rate pilots and the selected rates (Table 3)
#   results/update_size/<experiment>/rl16_s*_requant_stats.json   size of the merged 16-bit LoRA update against the grid (Table 5)
. scripts/lib.sh; . scripts/experiments.sh
for e in qwen3b qwen7b llama1b llama3b olmo1b olmo7b gemma1b; do experiment $e; [ -d $RUN ] || continue; mkdir -p results/pilots results/update_size/$e
  $PY - $RUN results/pilots/$e.json <<'PYEOF'
import json, os, sys
run, out = sys.argv[1], sys.argv[2]; choice = {}
for arm, name, rates in (("d1", "scale", ("3e-4", "5e-4")), ("f", "lora16", ("3e-5", "1e-4"))):
    m = {}
    for lr in rates:
        p = f"{run}/{name}_lr{lr}_s0/pilot_dev_log.jsonl"
        if not os.path.exists(p): break
        r = [x for x in map(json.loads, open(p)) if x["step"] == 60][-1]; m[lr] = dict(dev_T1=r["dev_acc_T1"], dev_greedy=r["dev_acc"])
    if len(m) == 2: choice[arm] = dict(lr=sorted(rates, key=lambda lr: (-m[lr]["dev_T1"], -m[lr]["dev_greedy"], float(lr)))[0], step60=m)
if len(choice) == 2: json.dump(choice, open(out, "w"), indent=1)
PYEOF
  for s in 0 1 2; do f=$RUN/lora16_lr${LORA_LR}_s$s/requant/requant_stats.json; [ -s $f ] && cp $f results/update_size/$e/rl16_s${s}_requant_stats.json; done
done
