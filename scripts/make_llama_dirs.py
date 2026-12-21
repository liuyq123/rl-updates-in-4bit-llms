"""Working copies of meta-llama/Llama-3.2-{1B,3B}-Instruct.

usage: python scripts/make_llama_dirs.py [1b|3b]   (default 1b; the paths below are written for 1b)

Source: models/llama32_1b_inst, a download of the model (it is gated: accept Meta's license on Hugging Face first).
Two properties of Llama 3.2's chat template would break comparability if left alone:
  1. it starts with {{ bos_token }}, and eval/eval_vllm.py hands rendered text to vLLM, which tokenizes with add_special_tokens=True
     and so writes two <|begin_of_text|>. The trainer tokenizes with the template and passes ids, which gives one.
  2. it writes "Today Date: <strftime_now>" into the system header, so the prompt would change from day to day. It is fixed to the
     template's own fallback, "26 Jul 2024".
Outputs:
  models/llama32_1b            16-bit working model (weights hard-linked; tokenizer with the date fixed and pad_token set to Meta's
                               <|finetune_right_pad_id|>, id 128004; the template still starts with bos) -> training, quantization source
  models/llama32_1b_tok_nobos  tokenizer only: the same, minus the leading {{ bos_token }} -> eval_vllm.py --tokenizer, quantize.py --render_tokenizer
Check at the end: the trainer's ids, the dev-prompt ids and the evaluation path each carry exactly one BOS."""
import json, os, shutil, sys
SIZE = sys.argv[1] if len(sys.argv) > 1 else "1b"; assert SIZE in ("1b", "3b", "8b")
FAM, VER = ("llama31", "3.1") if SIZE == "8b" else ("llama32", "3.2")
SRC, M, NB = f"models/{FAM}_{SIZE}_inst", f"models/{FAM}_{SIZE}", f"models/{FAM}_{SIZE}_tok_nobos"
DATE_OLD = '''{%- if not date_string is defined %}
    {%- if strftime_now is defined %}
        {%- set date_string = strftime_now("%d %b %Y") %}
    {%- else %}
        {%- set date_string = "26 Jul 2024" %}
    {%- endif %}
{%- endif %}'''
DATE_NEW = '''{%- if not date_string is defined %}
    {%- set date_string = "26 Jul 2024" %}
{%- endif %}'''
BOS = "{{- bos_token }}\n"
tc = json.load(open(f"{SRC}/tokenizer_config.json")); ct = tc["chat_template"]
assert ct.startswith(BOS), "template differs from the one this script was written for (no leading bos)"
if ct.count(DATE_OLD) == 1: ct_fixed = ct.replace(DATE_OLD, DATE_NEW); DATE_CH = "date fixed"; DATE_NOTE = '"Today Date" fixed to the template fallback "26 Jul 2024" (was strftime_now)'
else:
    assert ct.count(DATE_NEW) == 1 and "strftime_now" not in ct, "template differs from the ones this script was written for (date block)"
    ct_fixed = ct; DATE_CH = "date already fixed in the original"; DATE_NOTE = '"Today Date" is the fixed string "26 Jul 2024" in the original template (nothing changed)'
assert "strftime_now" not in ct_fixed
for d in (M, NB): os.makedirs(d, exist_ok=True)
for f in ("config.json", "generation_config.json"): shutil.copy2(f"{SRC}/{f}", f"{M}/{f}")
for f in sorted(os.listdir(SRC)):   # weights: hard links (one file at 1B, two shards + index at 3B)
    if f.endswith(".safetensors") and not os.path.exists(f"{M}/{f}"): os.link(f"{SRC}/{f}", f"{M}/{f}")
    if f == "model.safetensors.index.json": shutil.copy2(f"{SRC}/{f}", f"{M}/{f}")
for d, tmpl in ((M, ct_fixed), (NB, ct_fixed[len(BOS):])):
    for f in ("tokenizer.json", "special_tokens_map.json"): shutil.copy2(f"{SRC}/{f}", f"{d}/{f}")
    t = dict(tc); t["chat_template"] = tmpl; t["pad_token"] = "<|finetune_right_pad_id|>"
    json.dump(t, open(f"{d}/tokenizer_config.json", "w"), indent=2, ensure_ascii=False)
    sm = json.load(open(f"{d}/special_tokens_map.json")); sm["pad_token"] = "<|finetune_right_pad_id|>"; json.dump(sm, open(f"{d}/special_tokens_map.json", "w"), indent=2)
note = dict(source=f"meta-llama/Llama-{VER}-{SIZE.upper()}-Instruct ({SRC})", date=DATE_NOTE,
            pad_token="<|finetune_right_pad_id|> (128004)", made_by="scripts/make_llama_dirs.py")
json.dump(dict(note, change=f"{DATE_CH}; pad token set; template still starts with bos"), open(f"{M}/PREP_README.json", "w"), indent=1)
json.dump(dict(note, change="chat template without the leading {{ bos_token }}; " + DATE_CH + "; pad token set",
               why="eval/eval_vllm.py (frozen) passes rendered text to vLLM, which tokenizes with add_special_tokens=True; with this tokenizer vLLM adds exactly one BOS, matching TRL's training prompts"),
          open(f"{NB}/NOBOS_README.json", "w"), indent=1)
# ---- verification
sys.path.insert(0, "."); from eval.scoring import build_messages
from transformers import AutoTokenizer
tO, tM, tN = (AutoTokenizer.from_pretrained(p) for p in (SRC, M, NB))
msgs = build_messages("Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?")
ids_train = tM.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
ids_train = ids_train["input_ids"] if isinstance(ids_train, dict) or hasattr(ids_train, "keys") else ids_train
text_M = tM.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True); ids_dev = tM(text_M, add_special_tokens=False).input_ids
text_N = tN.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True); ids_eval = tN(text_N, add_special_tokens=True).input_ids
text_O = tO.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True); ids_orig_text = tO(text_O, add_special_tokens=True).input_ids
bos = tM.bos_token_id
print("train ids == dev_prompt_ids path:", list(ids_train) == ids_dev, "| == eval path (nobos tokenizer + vLLM-style tokenization):", list(ids_train) == ids_eval)
print("BOS count: train", list(ids_train).count(bos), "| eval", ids_eval.count(bos), "| original template through the eval path:", ids_orig_text.count(bos))
print("date line (ours):", [l for l in text_M.split("\n") if "Today Date" in l], "| original:", [l for l in text_O.split("\n") if "Today Date" in l])
print("pad:", tM.pad_token, tM.pad_token_id, "| eos:", tM.eos_token, tM.eos_token_id, "| prompt tokens:", len(ids_eval))
print(text_M)
assert list(ids_train) == ids_dev == ids_eval and ids_eval.count(bos) == 1
assert [l for l in text_M.split("\n") if "Today Date" in l] == ["Today Date: 26 Jul 2024"] and tM.pad_token_id is not None and tM.pad_token_id != tM.eos_token_id
print("OK")
