# Helpers shared by the experiment scripts. Every script is run from the repository root, for example:
#   bash scripts/run_experiment.sh gemma1b
# Trained models go to runs/<experiment>/, evaluation results to results/heldout/<experiment>/ (the files report/make_tables.py reads).
set -u
PY=${PY:-python}
CAL="--calib_jsonl results/calib/rft256.jsonl --calib_name rft256"   # calibration set of every INT4 start and of every GPTQ run after training

log(){ echo "[$(date '+%F %T')] $*"; }
once(){ local mark=$1; shift; if [ -s "$mark" ]; then log "skip $mark"; else log "run: $*"; "$@"; fi; }   # a step is skipped when its output exists
train_rl(){ [ -e "$2/done.json" ] || $PY rl/train_grpo.py --config "$1" --resume; }     # config, run folder. Resumes from the last checkpoint.
train_sft(){ [ -e "$2/done.json" ] || $PY sft/train_sft.py --config "$1" --resume; }

# ev MODEL OUT [eval_vllm.py options]: one evaluation with the experiment's completion limit and tokenizer
ev(){ local model=$1 out=$2; shift 2; once "$out" $PY eval/eval_vllm.py --model "$model" --out "$out" --max_tokens $MAXTOK --seed 0 ${TOK:+--tokenizer $TOK} "$@"; }
# heldout MODEL NAME: the setting of every accuracy in the report (T = 0.6, top-p 0.95, 8 samples per problem) -> results/heldout/$EXP/NAME_t06.json
heldout(){ mkdir -p results/heldout/$EXP; ev "$1" results/heldout/$EXP/${2}_t06.json --data $HELDOUT --n 8 --temperature 0.6 --top_p 0.95; }

# gptq MODEL OUT [quantize.py options]: 4-bit GPTQ (group size 128) with the shared calibration set
gptq(){ local model=$1 out=$2; shift 2; once "$out/quantize_meta.json" $PY quant/quantize.py --model "$model" --out "$out" $CAL ${TOK:+--render_tokenizer $TOK} "$@"; fix_generation_config "$out"; }
# merged16 ADAPTER OUT: the adapter merged into the 16-bit start
merged16(){ once "$2/materialize_meta.json" $PY analysis/materialize_bf16.py --model $M --bf16_base --adapter "$1" --out "$2"; fix_generation_config "$2"; }

# Gemma only: a model folder written without Gemma's end-of-turn token (106) in generation_config.json runs on to the token limit
fix_generation_config(){ [ "${EXP%%_*}" = gemma1b ] || return 0; [ -d "$1" ] || return 0
  $PY - "$1" <<'PYEOF'
import json, os, shutil, sys
from huggingface_hub import hf_hub_download
p = os.path.join(sys.argv[1], "generation_config.json")
eos = json.load(open(p)).get("eos_token_id") if os.path.exists(p) else None
if 106 not in (eos if isinstance(eos, list) else [eos]): shutil.copy(hf_hub_download("google/gemma-3-1b-it", "generation_config.json"), p)
PYEOF
}
