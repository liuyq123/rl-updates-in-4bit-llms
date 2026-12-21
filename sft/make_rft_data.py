"""Rejection-sampled SFT data: sample the BF16 Instruct model on the filtered training prompts,
keep correct solutions (at most `--keep` per prompt), write JSONL of {prompt, completion}.
Usage: python sft/make_rft_data.py --train data/filtered_train_B_full.jsonl --out data/rft_B_full.jsonl --n 4 --keep 1
"""
import argparse, json, os, sys, random
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval.scoring import build_messages, is_correct

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--train", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=4); ap.add_argument("--keep", type=int, default=1)
    ap.add_argument("--max_tokens", type=int, default=1024); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tokenizer", default=None, help="tokenizer dir for vLLM and the chat template (models/llama32_3b_tok_nobos for Llama, one BOS as in eval/eval_vllm.py)")
    a = ap.parse_args()
    from vllm import LLM, SamplingParams
    rows = [json.loads(l) for l in open(a.train)]
    kw = dict(model=a.model, dtype="bfloat16", gpu_memory_utilization=0.85, max_model_len=2048, seed=a.seed)
    if a.tokenizer: kw["tokenizer"] = a.tokenizer
    llm = LLM(**kw)
    tok = llm.get_tokenizer()
    prompts = [tok.apply_chat_template(build_messages(r["question"]), tokenize=False, add_generation_prompt=True) for r in rows]
    outs = llm.generate(prompts, SamplingParams(n=a.n, temperature=1.0, max_tokens=a.max_tokens, seed=a.seed))
    rng = random.Random(a.seed); kept = 0; n_prompts_with = 0
    with open(a.out, "w") as f:
        for r, o in zip(rows, outs):
            good = [c.text for c in o.outputs if c.finish_reason != "length" and is_correct(c.text, r["answer"])]
            if not good: continue
            n_prompts_with += 1; rng.shuffle(good)
            for t in good[: a.keep]:
                f.write(json.dumps(dict(id=r["id"], prompt=build_messages(r["question"]), completion=[{"role": "assistant", "content": t}])) + "\n"); kept += 1
    print(f"prompts {len(rows)}, with ≥1 correct {n_prompts_with}, examples written {kept} -> {a.out}")

if __name__ == "__main__":
    main()
