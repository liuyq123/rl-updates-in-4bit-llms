"""vLLM evaluation harness.
Examples:
  python eval/eval_vllm.py --model Qwen/Qwen2.5-1.5B-Instruct --data data/gsm8k_test.jsonl --out results/pilot/x.json
  python eval/eval_vllm.py --model models/q15b_int4 --data data/gsm8k_train.jsonl --limit 1000 --n 8 --temperature 1.0 --out ...
Writes JSON: {config, accuracy (mean over samples), per_problem: [{id, n_correct, n, responses?}]}.
Prefix budgets: --max_tokens 4096 --budgets 1024 2048 4096 also scores every sample's first b tokens
(a sample capped at b tokens is exactly the b-token prefix of the longer one) -> "budgets": {b: {accuracy, truncated_frac}}
and per-problem n_correct_at; --save_samples writes <out>.samples.jsonl.gz (id, k, n_tokens, finish, correct_at, text).
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval.scoring import build_messages, is_correct


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top_p", type=float, default=1.0, help="nucleus sampling; 1.0 = off (0.95 with T = 0.6 for the reported accuracies)")
    ap.add_argument("--max_tokens", type=int, default=1024)
    ap.add_argument("--gpu_mem", type=float, default=0.85)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--quantization", default=None, help="e.g. gptq_marlin, or None for auto")
    ap.add_argument("--save_responses", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--enforce_eager", action="store_true")
    ap.add_argument("--no_prefix_caching", action="store_true")
    ap.add_argument("--max_model_len", type=int, default=0, help="0 = max(4096, max_tokens + 1024)")
    ap.add_argument("--budgets", type=int, nargs="*", default=[], help="also score the first b tokens of every sample")
    ap.add_argument("--save_samples", action="store_true")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.data)]
    if args.limit:
        rows = rows[: args.limit]

    from vllm import LLM, SamplingParams
    kw = dict(model=args.model, dtype=args.dtype, gpu_memory_utilization=args.gpu_mem,
              seed=args.seed, max_model_len=args.max_model_len or max(4096, args.max_tokens + 1024), enable_prefix_caching=not args.no_prefix_caching,
              enforce_eager=args.enforce_eager)
    if args.tokenizer:
        kw["tokenizer"] = args.tokenizer
    if args.quantization:
        kw["quantization"] = args.quantization
    llm = LLM(**kw)
    tok = llm.get_tokenizer()
    prompts = [tok.apply_chat_template(build_messages(r["question"]), tokenize=False,
                                       add_generation_prompt=True) for r in rows]
    sp = SamplingParams(n=args.n, temperature=args.temperature, top_p=args.top_p, max_tokens=args.max_tokens,
                        seed=args.seed)
    t0 = time.time()
    outs = llm.generate(prompts, sp)
    dt = time.time() - t0

    per, tot_c, tot_n, tot_tok, trunc = [], 0, 0, 0, 0
    bud = {b: dict(c=0, t=0) for b in args.budgets}
    samples = []
    for r, o in zip(rows, outs):
        texts = [c.text for c in o.outputs]
        cs = [is_correct(t, r["answer"]) for t in texts]
        tot_tok += sum(len(c.token_ids) for c in o.outputs)
        trunc += sum(1 for c in o.outputs if c.finish_reason == "length")
        rec = dict(id=r["id"], n=len(cs), n_correct=int(sum(cs)))
        if args.budgets:
            at = {b: 0 for b in args.budgets}
            for k, (c, ok) in enumerate(zip(o.outputs, cs)):
                ids, cat = list(c.token_ids), {}
                for b in args.budgets:
                    cut = len(ids) > b or (len(ids) == b and c.finish_reason == "length")
                    okb = is_correct(tok.decode(ids[:b], skip_special_tokens=True), r["answer"]) if len(ids) > b else ok
                    cat[b] = int(okb); at[b] += int(okb); bud[b]["c"] += int(okb); bud[b]["t"] += int(cut)
                if args.save_samples:
                    samples.append(dict(id=r["id"], k=k, n_tokens=len(ids), finish=c.finish_reason, correct_at=cat, text=c.text))
            rec["n_correct_at"] = at
        elif args.save_samples:
            samples += [dict(id=r["id"], k=k, n_tokens=len(c.token_ids), finish=c.finish_reason, correct=int(ok), text=c.text)
                        for k, (c, ok) in enumerate(zip(o.outputs, cs))]
        if args.save_responses:
            rec["responses"] = texts
        per.append(rec)
        tot_c += sum(cs); tot_n += len(cs)

    res = dict(config=vars(args), accuracy=tot_c / max(1, tot_n), n_problems=len(rows),
               n_samples=tot_n, gen_seconds=dt, gen_tokens=tot_tok,
               tokens_per_s=tot_tok / max(dt, 1e-9), truncated_frac=trunc / max(1, tot_n),
               budgets={b: dict(accuracy=v["c"] / max(1, tot_n), truncated_frac=v["t"] / max(1, tot_n)) for b, v in bud.items()},
               per_problem=per)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    if samples:
        import gzip
        with gzip.open(args.out[:-5] + ".samples.jsonl.gz" if args.out.endswith(".json") else args.out + ".samples.jsonl.gz", "wt") as f:
            for x in samples:
                f.write(json.dumps(x) + "\n")
    json.dump(res, open(args.out, "w"), indent=1)
    print(f"{args.model} {os.path.basename(args.data)}: acc={res['accuracy']:.4f} "
          f"n={len(rows)}x{args.n} trunc={res['truncated_frac']:.3f} "
          f"gen={dt:.0f}s {res['tokens_per_s']:.0f} tok/s"
          + "".join(f" | @{b}: acc={v['accuracy']:.4f} trunc={v['truncated_frac']:.3f}" for b, v in res["budgets"].items()))


if __name__ == "__main__":
    main()
