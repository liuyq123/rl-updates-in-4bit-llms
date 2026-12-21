#!/usr/bin/env bash
# The SFT control (Table 2, Appendix A): self-distillation on as many completions as a GRPO run sees.
#   bash scripts/sft_control.sh <qwen15b|qwen3b|olmo1b|llama3b>                      (after run_experiment.sh for the same experiment)
# Data: the 16-bit start draws eight solutions per training prompt at T = 1 and every correct one is kept. SFT runs 1,000 steps of 64
# examples with learning rates 5e-4 (scales) and 2e-4 (LoRA). Three seeds at Qwen2.5-1.5B, one elsewhere.
. scripts/lib.sh; . scripts/experiments.sh; experiment "${1:?experiment name}"
case $EXP in qwen15b) DATA=data/rft_B_full_n8.jsonl;; qwen3b) DATA=data/rft_3b_full_n8.jsonl; SEEDS=0;; olmo1b) DATA=data/rft_olmo1b_gsm8k_n8.jsonl; SEEDS=0;; llama3b) DATA=data/rft_llama3b_gsm8k_n8.jsonl; SEEDS=0;; *) echo "no SFT control for $EXP"; exit 1;; esac
once $DATA $PY sft/make_rft_data.py --model $M --train $PROMPTS --out $DATA --n 8 --keep 8 --seed 0 ${TOK:+--tokenizer $TOK}
for s in $SEEDS; do
  O=$RUN/sft_scale_s$s; train_sft $C/sft_scale_s$s.yaml $O; heldout $O/final_gptq sft_scale_s$s                      # SFT on the scales of the INT4 start
  O=$RUN/sft_lora16_s$s; Q=$O/requant; train_sft $C/sft_lora16_s$s.yaml $O                                        # SFT LoRA on the 16-bit model, merged, GPTQ
  once $Q/requant_stats.json $PY analysis/bf16_merge_quant.py --model $M --adapter $O/final --gptq_dir $QR --out_dir $Q
  gptq $Q/merged_bf16 $Q/gptq_rft; heldout $Q/gptq_rft sft_gptq_s$s; heldout $Q/merged_bf16 sft16_s$s
done
# Qwen2.5-1.5B only: five passes over the data are too many (Appendix A). One repeated LoRA run with a checkpoint every 200 steps:
# the 16-bit model after three passes (step 600) and at the end (step 1,000), and the GPTQ checkpoint of the three-pass model.
if [ $EXP = qwen15b ]; then EXP=qwen15b_sft_passes; O=$RUN/sft_lora16_passes_s0
  # the trainer keeps only its last three checkpoints (one every 50 steps), so the adapter of step 600 is copied while training runs
  keep(){ local s c k   # steps 200 to 800: step 600 is evaluated here, all four are measured by scripts/measurements.sh (Table 6)
    while [ ! -e $O/done.json ]; do sleep 60
      for s in 200 400 600 800; do c=$O/checkpoint-$s; k=$O/kept/step-$s
        if [ -e $O/checkpoint-$((s + 50)) ] && [ -e $c/adapter_model.safetensors ] && [ ! -e $k/adapter_model.safetensors ]; then mkdir -p $k; cp $c/adapter_config.json $c/adapter_model.safetensors $k/; fi
      done
    done; }
  keep & train_sft $C/sft_lora16_passes_s0.yaml $O; wait; heldout $M start16
  merged16 $O/kept/step-600 $O/m_600; heldout $O/m_600 sft16_step600; merged16 $O/final $O/m_1000; heldout $O/m_1000 sft16_step1000
  gptq $O/m_600 $O/gptq_600; heldout $O/gptq_600 sft_gptq_step600
fi
