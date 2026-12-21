# Settings of the eight experiments (model-task pairs). `experiment NAME` sets:
#   M        the 16-bit start                      QR   the INT4 start (GPTQ, calibration set results/calib/rft256.jsonl)
#   QI       GPTQ with quantize.py's default calibration, used to select the training prompts and as the grid of the rounding statistics
#   POOL     training problems                     PROMPTS  the prompts kept for RL (solved 1 to 7 times in 8 by QI)
#   DEV, HELDOUT  evaluation sets                  MAXTOK   completion limit in tokens
#   TOK      tokenizer copy whose chat template has no leading BOS (vLLM adds one), empty where the template has none
#   SCALE_LR, LORA_LR   the learning rates the 60-step pilots selected (Appendix Table 3; Qwen2.5-1.5B: Appendix A)
# Local model folders: models/llama32_{1b,3b} are made by scripts/make_llama_dirs.py from meta-llama/Llama-3.2-{1B,3B}-Instruct,
# models/olmo{1b,7b}_dpo are downloads of allenai/OLMo-2-0425-1B-DPO and allenai/OLMo-2-1124-7B-DPO, and models/gemma3_1b_it_tok_nobos is
# Gemma's tokenizer with the leading {{ bos_token }} removed from the chat template.
experiment(){
  EXP=$1; TOK=""; MAXTOK=1024; SEEDS="0 1 2"; LORA_SEEDS="0 1 2"; MATH="data/math_l35_train.jsonl data/math_l35_dev.jsonl data/math_confirm600.jsonl"; GSM="data/gsm8k_train.jsonl data/gsm8k_dev.jsonl data/gsm8k_test.jsonl"
  case "$1" in
    qwen15b) M=Qwen/Qwen2.5-1.5B-Instruct; QR=models/q15b_inst_int4_rft; D=$MATH; PROMPTS=data/filtered_train_B_full.jsonl; SCALE_LR=5e-4; LORA_LR=1e-4; LORA_SEEDS="0 1 2 3 4 5";;
    qwen3b)  M=Qwen/Qwen2.5-3B-Instruct;   QR=models/q3b_inst_int4_rft;  D=$MATH; PROMPTS=data/filtered_train_3b.jsonl; SCALE_LR=5e-4; LORA_LR=1e-4;;
    qwen7b)  M=Qwen/Qwen2.5-7B-Instruct;   QR=models/q7b_inst_int4_rft;  D=$MATH; PROMPTS=data/filtered_train_7b.jsonl; SCALE_LR=5e-4; LORA_LR=3e-5;;
    llama1b) M=models/llama32_1b;  QR=models/llama32_1b_int4_rft;  D=$GSM; PROMPTS=data/filtered_train_llama1b_gsm8k.jsonl; TOK=models/llama32_1b_tok_nobos; SCALE_LR=5e-4; LORA_LR=1e-4;;
    llama3b) M=models/llama32_3b;  QR=models/llama32_3b_int4_rft;  D=$GSM; PROMPTS=data/filtered_train_llama3b_gsm8k.jsonl; TOK=models/llama32_3b_tok_nobos; SCALE_LR=5e-4; LORA_LR=3e-5;;
    olmo1b)  M=models/olmo1b_dpo;  QR=models/olmo1b_dpo_int4_rft;  D=$GSM; PROMPTS=data/filtered_train_olmo1b_gsm8k.jsonl; SCALE_LR=5e-4; LORA_LR=1e-4;;
    olmo7b)  M=models/olmo7b_dpo;  QR=models/olmo7b_dpo_int4_rft;  D=$GSM; PROMPTS=data/filtered_train_olmo7b_gsm8k.jsonl; SCALE_LR=5e-4; LORA_LR=1e-4;;
    gemma1b) M=google/gemma-3-1b-it; QR=models/g1b_it_int4_rft;    D=$GSM; PROMPTS=data/filtered_train_g1b_gsm8k.jsonl; TOK=models/gemma3_1b_it_tok_nobos; MAXTOK=2048; SCALE_LR=5e-4; LORA_LR=3e-5;;
    *) echo "unknown experiment $1 (qwen15b qwen3b qwen7b llama1b llama3b olmo1b olmo7b gemma1b)"; exit 1;;
  esac
  set -- $D; POOL=$1; DEV=$2; HELDOUT=$3; QI=${QR%_rft}; C=configs/$EXP; RUN=runs/$EXP
}
