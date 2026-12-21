"""GPTQ 4-bit, group 128, symmetric, desc_act=False — the same format as Qwen's released GPTQ-Int4 checkpoints.
--asym: asymmetric quantization with per-group integer zero-points instead; default off.
--desc_act: GPTQ with activation ordering (columns processed in order of
  decreasing Hessian diagonal; the file carries a g_idx). vLLM's Marlin kernel serves it; our trainer does not (quant/quant_linear.py
  refuses a reordered g_idx), so such files are only evaluated, never trained. Default off; nothing else changes.
--awq: AWQ instead of GPTQ, by the same library (GPTQModel's AWQ processor, which follows
  AutoAWQ: per-channel scale search on a 20-point grid with duo scaling, then a clipping search). 4 bits, group 128, zero-points, saved
  in the "gemm" layout of the released AWQ checkpoints, which vLLM serves. AWQ also rewrites the preceding normalization gains and
  biases, so the file's non-quantized tensors differ from the 16-bit model's. Default off; nothing else changes.
Usage: python quant/quantize.py --model Qwen/Qwen2.5-1.5B --out models/q15b_base_int4 [--n_calib 256]
Calibration: GSM8K train question + gold solution, chat-formatted (domain-matched).
"""
import argparse, json, os, sys, time, random
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_calib", type=int, default=256)
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--group_size", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--calib_jsonl", default=None, help="JSONL rows {prompt:[msgs], completion:[msgs]} instead of GSM8K train")
    ap.add_argument("--calib_name", default="gsm8k-train chat-formatted")
    ap.add_argument("--asym", action="store_true", help="asymmetric (per-group zero-points); default symmetric")
    ap.add_argument("--desc_act", action="store_true", help="activation ordering (act-order); default off")
    ap.add_argument("--awq", action="store_true", help="AWQ (zero-points, gemm layout) instead of GPTQ; default off")
    # --render_tokenizer (Gemma): GPTQModel tokenizes calibration text with add_special_tokens=True, so a chat template
    # that already starts with <bos> (Gemma) gives two. Render with a template without it (models/gemma3_1b_it_tok_nobos); the
    # model's own tokenizer is still the one saved. Default: the model's tokenizer (Qwen has no <bos>; unchanged).
    ap.add_argument("--render_tokenizer", default=None)
    args = ap.parse_args()

    from gptqmodel import GPTQModel, QuantizeConfig
    from transformers import AutoTokenizer
    from datasets import load_dataset
    from eval.scoring import build_messages

    tok = AutoTokenizer.from_pretrained(args.model)
    rtok = AutoTokenizer.from_pretrained(args.render_tokenizer) if args.render_tokenizer else tok
    calib = []
    if args.calib_jsonl:
        for l in open(args.calib_jsonl):
            r = json.loads(l)
            calib.append(rtok.apply_chat_template(r["prompt"] + r["completion"], tokenize=False))
        calib = calib[: args.n_calib]
    else:
        ds = load_dataset("openai/gsm8k", "main")["train"]
        idx = list(range(len(ds))); random.Random(args.seed).shuffle(idx)
        for i in idx[: args.n_calib]:
            r = ds[i]
            msgs = build_messages(r["question"]) + [{"role": "assistant",
                    "content": r["answer"].split("####")[0].strip() + f"\n\nThe final answer is \\boxed{{{r['answer'].split('####')[-1].strip()}}}."}]
            calib.append(rtok.apply_chat_template(msgs, tokenize=False))

    sym = not args.asym
    if args.awq:
        assert not args.desc_act and not args.asym, "--awq sets its own format (zero-points, no activation order)"
        from gptqmodel.quantization.config import FORMAT, METHOD
        sym = False
        qc = QuantizeConfig(bits=args.bits, group_size=args.group_size, sym=False, method=METHOD.AWQ, format=FORMAT.GEMM)
        print("quantize: AWQ config", type(qc).__name__, dict(bits=qc.bits, group_size=qc.group_size, sym=qc.sym, method=str(qc.method), format=str(qc.format)), flush=True)
    else:
        qc = QuantizeConfig(bits=args.bits, group_size=args.group_size, sym=sym, desc_act=bool(args.desc_act))
    t0 = time.time()
    model = GPTQModel.load(args.model, qc)
    model.quantize(calib, batch_size=8)
    # Gemma 3: its RoPE config is nested by attention type ({"sliding_attention": {...}, "full_attention": {...}}).
    # GPTQModel's compat shim (utils/hf.py, _normalize_rope_parameters_config_compat) adds flat "rope_type" / "rope_theta" keys to
    # that dict, and transformers' save-time validation then fails on them. Keep only the per-layer-type entries. No-op for Qwen.
    cfg = model.model.config
    rp, lt = getattr(cfg, "rope_parameters", None), set(getattr(cfg, "layer_types", None) or [])
    if isinstance(rp, dict) and lt and lt & set(rp) and set(rp) - lt:
        cfg.rope_parameters = {k: v for k, v in rp.items() if k in lt}
        print("quantize: removed GPTQModel's flat RoPE keys", sorted(set(rp) - lt), flush=True)
    model.save(args.out)
    tok.save_pretrained(args.out)
    dt = time.time() - t0
    meta = dict(model=args.model, method="awq" if args.awq else "gptq", bits=args.bits, group_size=args.group_size, sym=sym, desc_act=bool(args.desc_act),
                n_calib=len(calib), calib=args.calib_name, calib_file=args.calib_jsonl, render_tokenizer=args.render_tokenizer, seconds=dt,
                gptqmodel=__import__("gptqmodel").__version__)
    json.dump(meta, open(os.path.join(args.out, "quantize_meta.json"), "w"), indent=1)
    print("done", json.dumps(meta))


if __name__ == "__main__":
    main()
