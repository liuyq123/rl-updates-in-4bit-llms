#!/usr/bin/env bash
# INT4 LoRA: an RL adapter trained over the frozen INT4 start, then written into a checkpoint in each possible way (Figure 2b, Table 7).
#   bash scripts/int4_lora.sh <qwen15b|qwen3b|llama1b|llama3b|olmo1b|gemma1b>        (after run_experiment.sh for the same experiment)
# Learning rate: 1e-4 at Qwen2.5-1.5B. Elsewhere two 60-step pilots (3e-5 and 1e-4) and the rule of run_experiment.sh, which selected
# 3e-5 on Gemma and the two Llama models and 1e-4 on OLMo 2 1B and Qwen2.5-3B. At Qwen2.5-3B one of the three seeds was used (seed 0).
. scripts/lib.sh; . scripts/experiments.sh; experiment "${1:?experiment name}"
case $EXP in gemma1b|llama1b|llama3b) LR=3e-5;; *) LR=1e-4;; esac; [ $EXP = qwen3b ] && SEEDS="0"
for s in $SEEDS; do O=$RUN/int4lora_lr${LR}_s$s; A=$O/final; W=$O/ways
  if [ $s = 0 ] && [ -e $C/int4lora_lr${LR}_s0_pilot.yaml ] && [ ! -e $O/pilot_done.json ]; then train_rl $C/int4lora_lr${LR}_s0_pilot.yaml $O && mv $O/done.json $O/pilot_done.json && rm -rf $O/final; fi
  train_rl $C/int4lora_lr${LR}_s$s.yaml $O
  # adapter: kept beside the INT4 model (the adapter over the decoded 4-bit weights, nothing rounded)
  once $W/adapter/materialize_meta.json $PY analysis/materialize_bf16.py --model $M --gptq_dir $QR --adapter $A --out $W/adapter; fix_generation_config $W/adapter
  heldout $W/adapter int4lora_adapter_s$s
  # rounded: merged into the 4-bit checkpoint and rounded to the nearest code with the checkpoint's own scales (rtn_gptq)
  once $W/merge_ok bash -c "$PY analysis/survival.py --model $M --gptq_dir $QR --adapter $A --out_dir $W --save_merged_bf16 && touch $W/merge_ok"; fix_generation_config $W/rtn_gptq
  heldout $W/rtn_gptq int4lora_rounded_s$s
  # regptq: the same merged weights, GPTQ run again (new scales and codes)
  gptq $W/merged_bf16 $W/gptq_rft; heldout $W/gptq_rft int4lora_regptq_s$s
  # m16: merged into the original 16-bit weights (not a 4-bit model), g16: m16 after GPTQ
  merged16 $A $W/m16; heldout $W/m16 int4lora_m16_s$s
  gptq $W/m16 $W/g16; heldout $W/g16 int4lora_g16_s$s
done
# Qwen2.5-1.5B only: GPTQ on the untrained INT4 start itself (decoded to 16 bits, quantized again), the cost named in Appendix B
if [ $EXP = qwen15b ]; then
  once runs/qwen15b/int4_start_decoded/materialize_meta.json $PY analysis/materialize_bf16.py --model $M --gptq_dir $QR --out runs/qwen15b/int4_start_decoded
  gptq runs/qwen15b/int4_start_decoded runs/qwen15b/int4_start_regptq; heldout runs/qwen15b/int4_start_regptq int4_start_regptq
fi
