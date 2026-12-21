#!/usr/bin/env bash
# Measurements that need no new training (Figure 2a, Tables 1 and 6). Run after `run_experiment.sh qwen15b`, `int4_lora.sh qwen15b`
# and `sft_control.sh qwen15b`. Tables 5 and 2 need nothing here: the requant_stats.json files of run_experiment.sh and the held-out rows
# are collected by scripts/collect_results.sh.
. scripts/lib.sh; . scripts/experiments.sh; experiment qwen15b

log "=== the two earlier runs over the INT4 start calibrated on GSM8K (models/q15b_inst_int4, made by scripts/00_prepare_data.sh)"
G=runs/qwen15b_gsm8kcal; for s in 0 1 2; do train_rl configs/qwen15b_gsm8kcal/int4lora_lr1e-4_s$s.yaml $G/int4lora_lr1e-4_s$s; done
train_rl configs/qwen15b_gsm8kcal/scale_lr5e-4_s0.yaml $G/scale_lr5e-4_s0

log "=== Figure 2a: |dW| of the merged INT4 LoRA relative to each weight's grid spacing"
once results/update_size/histogram_qwen15b.json $PY analysis/update_hist.py --gptq_dir models/q15b_inst_int4 --out results/update_size/histogram_qwen15b.json

log "=== Table 6: update size by training length, GRPO against SFT"
once results/update_size/by_training_step.json $PY analysis/update_size_by_step.py

log "=== Table 1: serving cost under vLLM (tokens per second at batch 1 and 16, size on disk)"
once results/serving/bench.json $PY analysis/bench.py --out results/serving/bench.json
