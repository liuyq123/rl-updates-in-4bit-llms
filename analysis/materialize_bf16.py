"""Save a plain BF16 HF model for GPTQ re-runs and long-budget evals. Three sources:
  --gptq_dir only                 dequantized INT4 base (the no-update precursor of the INT4-LoRA -> GPTQ route; plan B2)
  --gptq_dir + --adapter          dequant(INT4 base) + LoRA delta (= analysis/survival.py --save_merged_bf16, the adapter reference)
  --adapter + --bf16_base         BF16 base + LoRA delta (= analysis/bf16_merge_quant.py merged_bf16, the BF16-LoRA precursor)
Deltas are added in fp32 and cast to BF16 once, as in those two scripts.
Usage: python analysis/materialize_bf16.py --model Qwen/Qwen2.5-1.5B-Instruct [--gptq_dir DIR] [--adapter A] [--bf16_base] --out OUT
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from quant.quant_linear import quantize_model_inplace, QuantLinear


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--gptq_dir", default=None); ap.add_argument("--adapter", default=None)
    ap.add_argument("--bf16_base", action="store_true")
    a = ap.parse_args()
    assert a.gptq_dir or (a.adapter and a.bf16_base), "need --gptq_dir, or --adapter with --bf16_base"
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda")
    if a.gptq_dir and not a.bf16_base:
        quantize_model_inplace(model, a.gptq_dir)
    hf = model
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter); hf = model.get_base_model()
    merged, n_delta = {}, 0
    with torch.no_grad():
        for name, mod in hf.named_modules():
            base = getattr(mod, "base_layer", mod)
            if name.endswith(".base_layer") or not (isinstance(base, QuantLinear) or (base is not mod and isinstance(base, torch.nn.Linear))):
                continue
            W = base.dequant().float() if isinstance(base, QuantLinear) else base.weight.float()
            if base is not mod:
                for ad in mod.active_adapters:
                    W = W + mod.scaling[ad] * (mod.lora_B[ad].weight.float() @ mod.lora_A[ad].weight.float()); n_delta += 1
            merged[name] = W.to(torch.bfloat16).cpu()
    plain = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cpu")
    pm = dict(plain.named_modules())
    for name, W in merged.items():
        pm[name].weight.data.copy_(W)
        base = dict(hf.named_modules())[name]; base = getattr(base, "base_layer", base)
        if isinstance(base, QuantLinear) and base.bias is not None:
            pm[name].bias.data.copy_(base.bias.data.cpu())
    plain.save_pretrained(a.out); tok.save_pretrained(a.out)
    meta = dict(model=a.model, gptq_dir=a.gptq_dir, adapter=a.adapter, bf16_base=a.bf16_base, n_linear=len(merged), n_lora_deltas=n_delta)
    json.dump(meta, open(os.path.join(a.out, "materialize_meta.json"), "w"), indent=1)
    print("wrote", a.out, json.dumps(meta))


if __name__ == "__main__":
    main()
