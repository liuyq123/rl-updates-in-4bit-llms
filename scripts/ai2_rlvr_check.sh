#!/usr/bin/env bash
# Two RL updates of OLMo 2 1B written into 4 bits in three ways (Table 4 and the AI2 row of Section 5.3). Run after `run_experiment.sh olmo1b`.
# AI2's update: allenai/OLMo-2-0425-1B-Instruct (full-parameter RLVR) minus its start allenai/OLMo-2-0425-1B-DPO. Ours: the merged 16-bit LoRA.
# analysis/official_pair_size.py measures the update against the grid of the INT4 start and builds the converted models:
#   fixedgrid_full / fixedgrid_lin   the update merged into the 4-bit checkpoint, then rounded onto its grid
#   rtngrid_tuned                    the tuned 16-bit weights rounded onto that grid, rtngrid_base: the untrained 16-bit start rounded the same way
. scripts/lib.sh; . scripts/experiments.sh; experiment olmo1b
LORA=$RUN; AI2=${AI2:-allenai/OLMo-2-0425-1B-Instruct}; EXP=olmo1b_two_updates; T=runs/$EXP; mkdir -p results/update_size
gen(){ local d; for d in "$@"; do [ -e $d/generation_config.json ] || cp $M/generation_config.json $d/; done; }
heldout $AI2 ai2_rl16
gptq $AI2 $T/ai2_gptq; gen $T/ai2_gptq; heldout $T/ai2_gptq ai2_rlgptq
once $T/size_ai2.json $PY analysis/official_pair_size.py --base $M --tuned $AI2 --gptq_dir $QR --out $T/size_ai2.json --tag dpo__instruct --build_dir $T/ai2 --build lin,full,rtn
gen $T/ai2/fixedgrid_full $T/ai2/rtngrid_tuned $T/ai2/rtngrid_base
heldout $T/ai2/fixedgrid_full ai2_merged_into_int4_rounded; heldout $T/ai2/rtngrid_tuned ai2_rounded_from16; heldout $T/ai2/rtngrid_base start16_rounded
for s in 0 1 2; do
  merged16 $LORA/lora16_lr${LORA_LR}_s$s/final $T/lora_m$s
  once $T/size_lora_s$s.json $PY analysis/official_pair_size.py --base $M --tuned $T/lora_m$s --gptq_dir $QR --out $T/size_lora_s$s.json --tag dpo__ourF_s$s --build_dir $T/lora_b$s --build lin,rtn
  gen $T/lora_b$s/rtngrid_tuned $T/lora_b$s/fixedgrid_lin
  heldout $T/lora_b$s/fixedgrid_lin lora_merged_into_int4_rounded_s$s; heldout $T/lora_b$s/rtngrid_tuned lora_rounded_from16_s$s
done
# the size statistics of the four updates in one file, the form report/make_tables.py reads
$PY - $T <<'PYEOF'
import json, sys
t = sys.argv[1]; size = {"dpo__instruct": json.load(open(f"{t}/size_ai2.json"))}
for s in range(3): size[f"dpo__ourF_s{s}"] = json.load(open(f"{t}/size_lora_s{s}.json"))
json.dump({"size": size}, open("results/update_size/olmo1b_two_updates.json", "w"), indent=1)
PYEOF
