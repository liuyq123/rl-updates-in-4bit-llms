#!/usr/bin/env bash
# The comparison under other quantizers (Figure 3a, the lower rows of Tables 8 and 9, Appendix D).
#   bash scripts/other_quantizers.sh <qwen15b_asym|qwen15b_awq|llama1b_asym>          (after run_experiment.sh for qwen15b or llama1b)
# Only the quantizer changes. RL-then-GPTQ: the same merged 16-bit LoRA RL models are quantized again. Scale-space RL: new runs on the
# INT4 start of that quantizer, at the learning rate of the symmetric runs (5e-4). vLLM serves the asymmetric checkpoints in the AWQ layout
# (quant/gptq_to_awq.py repacks them without changing a value), and the trainer exports them as final_awq.
. scripts/lib.sh; . scripts/experiments.sh
NAME=${1:?qwen15b_asym, qwen15b_awq or llama1b_asym}; BASE=${NAME%_*}; KIND=${NAME#*_}; experiment $BASE; LORA=$RUN; EXP=$NAME; C=configs/$NAME; RUN=runs/$NAME
case $NAME in qwen15b_asym) SEEDS="0 1 2";; qwen15b_awq) SEEDS="0 1 2";; llama1b_asym) SEEDS="0 1 2 3 4 5";; *) echo "unknown: $NAME"; exit 1;; esac
if [ $KIND = asym ]; then FLAG=--asym; START=${QR}_asym; SERVE=${START}_awq; FINAL=final_awq; else FLAG=--awq; START=${QR}_awq; SERVE=$START; FINAL=final_gptq; fi
quantize(){ gptq $1 $2 $FLAG; [ $KIND = asym ] && once ${2}_awq/awq_repack.json $PY quant/gptq_to_awq.py --gptq_dir $2 --out ${2}_awq; return 0; }
quantize $M $START; heldout $SERVE int4_start
for s in $SEEDS; do O=$RUN/scale_lr5e-4_s$s; train_rl $C/scale_lr5e-4_s$s.yaml $O; heldout $O/$FINAL scale_s$s; done
for s in $LORA_SEEDS; do A=$LORA/lora16_lr${LORA_LR}_s$s; [ -d $A/final ] || continue; X=$RUN/rl16_s$s
  merged16 $A/final $X; quantize $X ${X}_q; if [ $KIND = asym ]; then heldout ${X}_q_awq rlgptq_s$s; else heldout ${X}_q rlgptq_s$s; fi
done
