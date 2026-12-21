#!/usr/bin/env bash
# One experiment: RL-then-GPTQ against scale-space RL for one model-task pair (Tables 8 and 9, Figures 3b and 4).
#   bash scripts/run_experiment.sh <qwen15b|qwen3b|qwen7b|llama1b|llama3b|olmo1b|olmo7b|gemma1b>
# Steps: 1 INT4 start, 2 training prompts, 3 learning-rate pilots, 4 three seeds per approach, 5 merge and GPTQ, 6 held-out evaluation.
# Models up to 3B were run on one 24 GB GPU, the 7B models on an A100. A 250-step run of Gemma 3 1B (2,048 tokens) takes about 11 hours on an RTX 4090.
. scripts/lib.sh; . scripts/experiments.sh; experiment "${1:?experiment name}"

log "=== 1. INT4 start $QR (and $QI with the default calibration)"
once $QI/quantize_meta.json $PY quant/quantize.py --model $M --out $QI ${TOK:+--render_tokenizer $TOK}
gptq $M $QR

log "=== 2. training prompts: those the INT4 model solves 1 to 7 times in 8 samples at T = 1"
mkdir -p results/prompts
ev $QI results/prompts/${EXP}_pass8.json --data $POOL --n 8 --temperature 1.0
once $PROMPTS $PY analysis/filter_prompts.py --passrate results/prompts/${EXP}_pass8.json --train $POOL --out $PROMPTS

log "=== 3. learning-rate pilots: seed 0 for 60 steps at two rates per approach"
# Rule: higher sampled dev accuracy at step 60, tie -> higher greedy dev accuracy, tie -> lower rate. The recorded outcomes are in
# results/pilots/. Qwen2.5-1.5B, the first experiment, took its rates (scales 5e-4, LoRA 1e-4) from a wider set of pilots and has no pilot configs.
pick(){ $PY - "$RUN" "$@" <<'PYEOF'
import json, sys
run, arm, rates = sys.argv[1], sys.argv[2], sys.argv[3:]
m = {}
for lr in rates:
    r = [json.loads(l) for l in open(f"{run}/{arm}_lr{lr}_s0/pilot_dev_log.jsonl")]; r = [x for x in r if x["step"] == 60][-1]
    m[lr] = (r["dev_acc_T1"], r["dev_acc"])
print(sorted(rates, key=lambda lr: (-m[lr][0], -m[lr][1], float(lr)))[0])
PYEOF
}
if [ $EXP != qwen15b ]; then
  for x in "scale 3e-4" "scale 5e-4" "lora16 3e-5" "lora16 1e-4"; do set -- $x; O=$RUN/${1}_lr${2}_s0
    if [ ! -e $O/pilot_done.json ]; then train_rl $C/${1}_lr${2}_s0_pilot.yaml $O && mv $O/done.json $O/pilot_done.json && cp $O/dev_log.jsonl $O/pilot_dev_log.jsonl && rm -rf $O/final $O/final_gptq; fi
  done
  SCALE_LR=$(pick scale 3e-4 5e-4); LORA_LR=$(pick lora16 3e-5 1e-4); log "selected: scale-space RL $SCALE_LR, 16-bit LoRA $LORA_LR"
fi

log "=== 4. scale-space RL (seeds $SEEDS) and the 16-bit LoRA (seeds $LORA_SEEDS), 250 GRPO steps each. Seed 0 continues its pilot."
for s in $SEEDS; do train_rl $C/scale_lr${SCALE_LR}_s$s.yaml $RUN/scale_lr${SCALE_LR}_s$s; fix_generation_config $RUN/scale_lr${SCALE_LR}_s$s/final_gptq; done
for s in $LORA_SEEDS; do train_rl $C/lora16_lr${LORA_LR}_s$s.yaml $RUN/lora16_lr${LORA_LR}_s$s; done

log "=== 5. RL-then-GPTQ: merge each LoRA into the 16-bit model, then GPTQ with the settings and calibration of the INT4 start"
for s in $LORA_SEEDS; do O=$RUN/lora16_lr${LORA_LR}_s$s; Q=$O/requant
  # merged_bf16, and requant_stats.json: the size of the update relative to the grid spacing and the codes that rounding changes (Table 5)
  once $Q/requant_stats.json $PY analysis/bf16_merge_quant.py --model $M --adapter $O/final --gptq_dir $QI --out_dir $Q; fix_generation_config $Q/merged_bf16
  gptq $Q/merged_bf16 $Q/gptq_rft
done

log "=== 6. held-out accuracy at T = 0.6"
heldout $QR int4_start; heldout $M start16
for s in $SEEDS; do heldout $RUN/scale_lr${SCALE_LR}_s$s/final_gptq scale_s$s; done            # the exported scale-space RL checkpoint is a normal GPTQ checkpoint
for s in $LORA_SEEDS; do Q=$RUN/lora16_lr${LORA_LR}_s$s/requant; heldout $Q/gptq_rft rlgptq_s$s; [ $s -le 2 ] && heldout $Q/merged_bf16 rl16_s$s; done
log "done: results/heldout/$EXP"
