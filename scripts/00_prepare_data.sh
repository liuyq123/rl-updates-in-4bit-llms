#!/usr/bin/env bash
# Data and the shared calibration set. Run once, before any experiment.
#  1. data/prep.py: GSM8K train/dev/test and MATH levels 3-5 train/dev from their public sources.
#  2. data/make_confirm.py: the 600 held-out MATH test problems (data/math_confirm600.jsonl).
#  3. Calibration set: 256 correct solutions to MATH training problems, sampled from the 16-bit Qwen2.5-1.5B-Instruct model.
#     Every INT4 start, of every model family, and every GPTQ run after training is calibrated on these 256 rows.
. scripts/lib.sh
once data/gsm8k_test.jsonl $PY data/prep.py
once data/math_confirm600.jsonl $PY data/make_confirm.py
# The prompts for Qwen2.5-1.5B: MATH training problems that its default-calibrated INT4 model solves 1 to 7 times in 8 (see run_experiment.sh, step 2)
M=Qwen/Qwen2.5-1.5B-Instruct
once models/q15b_inst_int4/quantize_meta.json $PY quant/quantize.py --model $M --out models/q15b_inst_int4
once results/prompts/qwen15b_pass8.json $PY eval/eval_vllm.py --model models/q15b_inst_int4 --out results/prompts/qwen15b_pass8.json --data data/math_l35_train.jsonl --max_tokens 1024 --seed 0 --n 8 --temperature 1.0
once data/filtered_train_B_full.jsonl $PY analysis/filter_prompts.py --passrate results/prompts/qwen15b_pass8.json --train data/math_l35_train.jsonl --out data/filtered_train_B_full.jsonl
# Eight sampled solutions per kept problem from the 16-bit model at T = 1, every correct one kept (also the SFT data of scripts/sft_control.sh)
once data/rft_B_full_n8.jsonl $PY sft/make_rft_data.py --model $M --train data/filtered_train_B_full.jsonl --out data/rft_B_full_n8.jsonl --n 8 --keep 8 --seed 0
mkdir -p results/calib
once results/calib/rft256.jsonl $PY analysis/make_calib.py --rft data/rft_B_full_n8.jsonl --n 256 --seed 0 --out results/calib/rft256.jsonl
