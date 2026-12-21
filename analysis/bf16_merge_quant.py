"""BF16-LoRA arm post-processing. Given a LoRA adapter trained on the BF16 model:
  1. merged BF16 model (W + dW) -> out_dir/merged_bf16 (the adapter reference; input for the GPTQ re-runs)
  2. delta statistics against the base INT4 checkpoint's grid (|dW| in bins of the GPTQ scales, code flips of RTN(W+dW) vs
     RTN(W) on that grid, relative Frobenius norm) -> out_dir/requant_stats.json (same fields as analysis/survival.py)
  3. round-to-nearest quantization from scratch (symmetric, group 128, zero 8, scale = absmax / 7.5 as in GPTQ's quantizer)
     of the merged model -> out_dir/rtn_scratch_gptq, and of the BF16 base -> --base_rtn_out (once).
Usage: python analysis/bf16_merge_quant.py --model Qwen/Qwen2.5-1.5B-Instruct --adapter RUN/final \
         --gptq_dir models/q15b_inst_int4 --out_dir RUN/requant --base_rtn_out models/q15b_inst_rtn
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from quant.quant_linear import load_gptq_tensors, export_codes_to_gptq


def rtn(W, gs):
    out_f, in_f = W.shape; ng = in_f // gs
    Wg = W.view(out_f, ng, gs)
    s = (Wg.abs().amax(-1) / 7.5).clamp_min(1e-8)
    q = torch.clamp(torch.round(Wg / s[:, :, None]) + 8, 0, 15)
    return q.view(out_f, in_f).to(torch.int8).cpu(), s.cpu()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--adapter", required=True)
    ap.add_argument("--gptq_dir", required=True); ap.add_argument("--out_dir", required=True)
    ap.add_argument("--base_rtn_out", default=None)
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda")
    layers, meta = load_gptq_tensors(a.gptq_dir); gs = meta["group_size"]
    pm = PeftModel.from_pretrained(model, a.adapter); hf = pm.get_base_model()
    mods = dict(hf.named_modules())
    stats, cm, sm, cb, sb = {}, {}, {}, {}, {}
    tot_flip = tot_rflip = tot_n = 0
    with torch.no_grad():
        for name, t in layers.items():
            mod = mods[name]; base = mod.base_layer
            W = base.weight.float()
            dW = torch.zeros_like(W)
            for ad in mod.active_adapters:
                dW += mod.scaling[ad] * (mod.lora_B[ad].weight.float() @ mod.lora_A[ad].weight.float())
            Wm = W + dW
            s_g = t["scales"].cuda(); z_g = t["zeros"].cuda(); out_f, ng = s_g.shape
            assert torch.all(z_g == 8), name
            S = s_g[:, :, None].expand(out_f, ng, gs).reshape(out_f, -1); Z = z_g[:, :, None].expand(out_f, ng, gs).reshape(out_f, -1)
            qb = torch.clamp(torch.round(W / S + Z), 0, 15); qm = torch.clamp(torch.round(Wm / S + Z), 0, 15)
            flips = qb != qm; rel = dW.abs() / S
            stats[name] = dict(flip_frac=flips.float().mean().item(), n=flips.numel(),
                               rel_dw_mean=rel.mean().item(), rel_dw_p50=rel.median().item(),
                               rel_dw_p99=torch.quantile(rel.flatten()[:2_000_000], 0.99).item(),
                               frac_dw_over_half_bin=(rel > 0.5).float().mean().item(),
                               lora_fro_over_w_fro=(dW.norm() / W.norm()).item())
            tot_flip += flips.sum().item(); tot_n += flips.numel()
            cb[name], sb[name] = rtn(W, gs); cm[name], sm[name] = rtn(Wm, gs)
            qm_b = torch.clamp(torch.round(Wm.view(out_f, ng, gs) / sb[name].cuda()[:, :, None]) + 8, 0, 15).view(out_f, -1).to(torch.int8).cpu()
            rf = (qm_b != cb[name]).float().mean().item(); stats[name]["rtn_scratch_flip_frac"] = rf
            tot_rflip += rf * flips.numel()
    os.makedirs(a.out_dir, exist_ok=True)
    summary = dict(flip_frac_total=tot_flip / tot_n, rtn_scratch_flip_frac_total=tot_rflip / tot_n, n_layers=len(stats), per_layer=stats)
    json.dump(summary, open(os.path.join(a.out_dir, "requant_stats.json"), "w"), indent=1)
    print(f"flips on the base GPTQ grid: {tot_flip/tot_n:.6f}; on the base RTN grid: {tot_rflip/tot_n:.6f}; layers {len(stats)}", flush=True)
    d = os.path.join(a.out_dir, "rtn_scratch_gptq"); export_codes_to_gptq(cm, a.gptq_dir, d, new_scales=sm); tok.save_pretrained(d); print("wrote", d)
    if a.base_rtn_out and not os.path.exists(os.path.join(a.base_rtn_out, "model.safetensors")):
        export_codes_to_gptq(cb, a.gptq_dir, a.base_rtn_out, new_scales=sb); tok.save_pretrained(a.base_rtn_out); print("wrote", a.base_rtn_out)
    merged = pm.merge_and_unload()
    md = os.path.join(a.out_dir, "merged_bf16"); merged.save_pretrained(md); tok.save_pretrained(md); print("wrote", md)


if __name__ == "__main__":
    main()
