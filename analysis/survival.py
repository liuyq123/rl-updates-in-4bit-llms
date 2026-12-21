"""Survival after merge-and-requantize.
Given a LoRA-RL (or LoRA-SFT) adapter trained on the INT4 base:
  1. merged W = dequant(base) + scaling * B@A  per QuantLinear
  2. RTN requant with the ORIGINAL scales/zeros -> new codes; stats: flipped-code fraction per layer, |dW|/bin distribution
  3. write RTN checkpoint (GPTQ format) for vLLM eval; also save the merged BF16 model for a GPTQ re-run (quant/quantize.py)
Usage: python analysis/survival.py --model Qwen/Qwen2.5-1.5B-Instruct --gptq_dir models/q15b_inst_int4 \
          --adapter results/.../final --out_dir results/.../requant
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from quant.quant_linear import quantize_model_inplace, QuantLinear, export_codes_to_gptq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--gptq_dir", required=True)
    ap.add_argument("--adapter", required=True); ap.add_argument("--out_dir", required=True)
    ap.add_argument("--save_merged_bf16", action="store_true", help="also save merged BF16 HF model for GPTQ re-run")
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda")
    quantize_model_inplace(model, a.gptq_dir)
    model = PeftModel.from_pretrained(model, a.adapter)
    hf = model.get_base_model()
    new_codes, stats, merged = {}, {}, {}
    tot_flip = tot_n = 0
    with torch.no_grad():
        for name, mod in hf.named_modules():
            base = getattr(mod, "base_layer", None)
            if not isinstance(base, QuantLinear):
                continue
            W0 = base.dequant().float()
            dW = torch.zeros_like(W0)
            for ad in mod.active_adapters:
                dW += mod.scaling[ad] * (mod.lora_B[ad].weight.float() @ mod.lora_A[ad].weight.float())
            W = W0 + dW
            out_f, ng = base.s0.shape; gs = base.group_size
            s = base.scales()[:, :, None].expand(out_f, ng, gs).reshape(out_f, -1)
            z = base.zero[:, :, None].expand(out_f, ng, gs).reshape(out_f, -1)
            q = torch.clamp(torch.round(W / s + z), 0, 15)
            codes0 = base.codes.float()
            flips = (q != codes0)
            rel = (dW.abs() / s)                      # |dW| in units of bin width
            stats[name] = dict(flip_frac=flips.float().mean().item(), n=flips.numel(),
                               rel_dw_mean=rel.mean().item(), rel_dw_p50=rel.median().item(),
                               rel_dw_p99=torch.quantile(rel.flatten()[:2_000_000], 0.99).item(),
                               frac_dw_over_half_bin=(rel > 0.5).float().mean().item(),
                               lora_fro_over_w_fro=(dW.norm() / W0.norm()).item())
            tot_flip += flips.sum().item(); tot_n += flips.numel()
            new_codes[name] = q.to(torch.int8)
            merged[name] = W.to(torch.bfloat16)
    os.makedirs(a.out_dir, exist_ok=True)
    summary = dict(flip_frac_total=tot_flip / tot_n, n_layers=len(stats), per_layer=stats)
    json.dump(summary, open(os.path.join(a.out_dir, "requant_stats.json"), "w"), indent=1)
    print(f"total flipped codes: {tot_flip/tot_n:.5f} over {len(stats)} layers")
    export_codes_to_gptq(new_codes, a.gptq_dir, os.path.join(a.out_dir, "rtn_gptq"))
    tok.save_pretrained(os.path.join(a.out_dir, "rtn_gptq"))
    print("wrote", os.path.join(a.out_dir, "rtn_gptq"))
    if a.save_merged_bf16:
        # replace QuantLinears by plain Linears holding merged weights, drop LoRA, save
        import torch.nn as nn
        plain = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cpu")
        pm = dict(plain.named_modules())
        for name, W in merged.items():
            lin = pm[name]; lin.weight.data.copy_(W.cpu())
        plain.save_pretrained(os.path.join(a.out_dir, "merged_bf16")); tok.save_pretrained(os.path.join(a.out_dir, "merged_bf16"))
        print("wrote", os.path.join(a.out_dir, "merged_bf16"), "(run quant/quantize.py on it for the GPTQ re-run)")


if __name__ == "__main__":
    main()
