#!/usr/bin/env bash
# Gemma 3 1B, scale-space RL at a second learning rate (Appendix E, Table 10, Figure 5). Run after `run_experiment.sh gemma1b`.
# At the rate the pilots selected (5e-4) scale-space RL did not learn. These three runs use 1.5e-4 and are otherwise the same configs.
# run_experiment.sh writes the 5e-4 rows as scale_s*: the report keeps them as scale_lr5e-4_s* next to the rows written here.
. scripts/lib.sh; . scripts/experiments.sh; experiment gemma1b
for s in $SEEDS; do [ -s results/heldout/$EXP/scale_s${s}_t06.json ] && mv results/heldout/$EXP/scale_s${s}_t06.json results/heldout/$EXP/scale_lr5e-4_s${s}_t06.json; done
for s in $SEEDS; do O=$RUN/scale_lr1.5e-4_s$s
  train_rl $C/scale_lr1.5e-4_s$s.yaml $O; fix_generation_config $O/final_gptq; heldout $O/final_gptq scale_lr1.5e-4_s$s
  mkdir -p results/training_logs; cp $O/train_log.jsonl results/training_logs/gemma1b_scale_lr1.5e-4_s$s.jsonl
  cp $RUN/scale_lr5e-4_s$s/train_log.jsonl results/training_logs/gemma1b_scale_lr5e-4_s$s.jsonl          # the training reward of Figure 5
done
