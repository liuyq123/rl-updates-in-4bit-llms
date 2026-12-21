"""Size of the update between two full 16-bit checkpoints, relative to the grid of an INT4 start.

Question: are our RL updates a small fraction of the grid spacing only because every run is 250 GRPO steps with a rank-16 LoRA?
AI2's OLMo 2 Instruct models are full-parameter RLVR on top of the DPO checkpoints that are our pre-RL starts, so
dW = W_tuned - W_base between two FULL 16-bit checkpoints is a production RLVR update. This script measures it against the grid of the
INT4 start (--gptq_dir, the file the scale arm trains and serves), with the fields of analysis/bf16_merge_quant.py plus a few more.

Per quantized linear layer (S = the file's scale of the weight's group of 128 = the bin width; codes = the file's codes):
  rel_dw_mean / p50 / p99      |dW| / S
  frac_dw_over_half_bin / _one_bin
  fro_ratio                    ||dW||_F / ||W_base||_F
  rtn_flip_frac                codes that differ between nearest rounding of W_tuned and of W_base on that grid (rounding FROM THE 16-BIT
                               weights: a weight flips when the update carries it across a bin boundary)
  merge_flip_frac              codes that change when dW is merged INTO THE FILE and rounded on its own grid: round(codes + dW / S) != codes
                               (the weights start at bin centres, so a weight flips only if |dW| > S / 2)
  scale_share                  share of ||dW||^2 inside the group-scale subspace (per group, the projection of dW on (codes - 8)); a random
                               direction gives 1 / 128 = 0.008. Weight space only: it says nothing about what scale TRAINING can reach.
  gptq_vs_rtn_base             share of the file's codes that differ from nearest rounding of W_base (context: GPTQ is not nearest rounding)
  frac_identical               share of weights that are bit-identical in the two 16-bit checkpoints (bfloat16 resolves about 0.4 % of a
                               weight's size, so an update smaller than that is stored as zero or as one bfloat16 step)
Totals are weighted by the number of weights; also by layer type, and the relative change of every non-quantized tensor (embedding, norms,
head), which a full-parameter update moves and an INT4 file stores at 16 bits.

--build_dir D --build lin,full,rtn writes GPTQ-format files on the start file's OWN scales:
  D/fixedgrid_lin    the update merged into the file, nearest rounding, non-quantized tensors of the start file
  D/fixedgrid_full   the same codes, non-quantized tensors taken from the tuned model (16 bits)
  D/rtngrid_base     nearest rounding of W_base on the grid, the start file's non-quantized tensors (the matched floor of rtngrid_tuned)
  D/rtngrid_tuned    nearest rounding of W_tuned on the grid, the tuned model's non-quantized tensors

Zero scales: a float16 scale can underflow to 0 (0.65 % of the groups of the 7B start, none at 1B); such a group dequantizes to zero whatever
its codes and has no bin width. Those weights are EXCLUDED from every bin-relative statistic (their count is n_zero_scale; n is the number
of weights with a positive scale) and kept in fro_ratio. rel_dw_mean_capped caps each weight's |dW| / S at 1 (robust to near-zero scales).

--scales_file F (instead of --gptq_dir): only the INT4 file's scale tensors are at hand (hpc/extract_scales.py; the 7B start lives on the
cluster). The fields that need the codes (scale_share, gptq_vs_rtn_base) are then null and merge_flip_frac is round(dW / S) != 0, i.e. the
same count without the clipping at the ends of the code range. --base may be a folder of pytorch_model*.bin shards (read with
weights_only=True, memory-mapped), as AI2's 7B DPO checkpoint is.

usage: python analysis/official_pair_size.py --base models/olmo1b_dpo --tuned DIR_OR_SAFETENSORS --gptq_dir models/olmo1b_dpo_int4_rft
         --out results/probes/official/olmo1b/size_dpo__instruct.json [--tag T] [--build_dir D --build lin,full,rtn] [--device cpu] [--threads 6]
"""
import argparse, glob, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from safetensors import safe_open
from quant.quant_linear import load_gptq_tensors, export_codes_to_gptq

TYPES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
QSUF = (".qweight", ".qzeros", ".scales", ".g_idx")


class _Bin:
    """one torch-pickle shard, loaded with weights_only=True and memory-mapped; same get_tensor() as a safetensors handle."""
    def __init__(self, f): self.sd = torch.load(f, map_location="cpu", weights_only=True, mmap=True)
    def get_tensor(self, k): return self.sd[k]


def open_sd(path):
    """dir with *.safetensors (or pytorch_model*.bin shards), or one .safetensors file -> {key: handle} (tensors are read one at a time)."""
    files = sorted(glob.glob(os.path.join(path, "*.safetensors"))) if os.path.isdir(path) else [path]
    idx = {}
    for f in files:
        h = safe_open(f, "pt")
        for k in h.keys(): idx[k] = h
    if not idx and os.path.isdir(path):
        for f in sorted(glob.glob(os.path.join(path, "pytorch_model*.bin"))):
            h = _Bin(f)
            for k in h.sd: idx[k] = h
    assert idx, f"no weights under {path}"
    return idx


def swap_nonquant(d, T):
    """replace every non-quantized tensor of the GPTQ file(s) in d by the tuned model's tensor of the same name."""
    from safetensors.torch import load_file, save_file
    n = 0
    for f in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
        sd = load_file(f)
        for k in list(sd):
            if k.endswith(QSUF): continue
            assert k in T and tuple(T[k].get_slice(k).get_shape()) == tuple(sd[k].shape), k
            sd[k] = T[k].get_tensor(k).to(sd[k].dtype); n += 1
        save_file(sd, f, metadata={"format": "pt"})
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True); ap.add_argument("--tuned", required=True); ap.add_argument("--gptq_dir", default=None); ap.add_argument("--scales_file", default=None)
    ap.add_argument("--out", required=True); ap.add_argument("--tag", default=None); ap.add_argument("--build_dir", default=None)
    ap.add_argument("--build", default="lin,full,rtn"); ap.add_argument("--device", default="cpu"); ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args(); torch.set_num_threads(a.threads); dev = a.device; t0 = time.time()
    B, T = open_sd(a.base), open_sd(a.tuned)
    assert bool(a.gptq_dir) != bool(a.scales_file), "give --gptq_dir or --scales_file"
    if a.gptq_dir: L, meta = load_gptq_tensors(a.gptq_dir); gs = meta["group_size"]
    else:
        from safetensors.torch import load_file
        md = safe_open(a.scales_file, "pt").metadata(); gs = int(md["group_size"]); assert md.get("sym") == "True" and md.get("bits") == "4", md
        L = {k[:-len(".scales")]: dict(scales=v.t().contiguous().float(), codes=None, zeros=None) for k, v in load_file(a.scales_file).items()}
        assert not a.build_dir, "building files needs the codes (--gptq_dir)"
    names = sorted(L); has_codes = bool(a.gptq_dir)
    assert sorted(B) == sorted(T), "the two checkpoints hold different tensors"
    build = [x for x in a.build.split(",") if x] if a.build_dir else []
    per, tot = {}, dict(n=0, rel=0.0, half=0, one=0, rtn=0, merge=0, dw2=0.0, w2=0.0, sc_num=0.0, gvr=0, ident=0, cap=0.0, nz=0, nall=0)
    by = {t: dict(n=0, rel=0.0, half=0, rtn=0, merge=0, dw2=0.0, w2=0.0) for t in TYPES}
    cm, cb, ct = {}, {}, {}
    with torch.no_grad():
        for li, name in enumerate(names):
            W = B[name + ".weight"].get_tensor(name + ".weight").float().to(dev); Wt = T[name + ".weight"].get_tensor(name + ".weight").float().to(dev)
            t = L[name]; s = t["scales"].float().to(dev); out_f, ng = s.shape
            assert (not has_codes or torch.all(t["zeros"] == 8)) and tuple(W.shape) == (out_f, ng * gs) == tuple(Wt.shape), name
            S = s[:, :, None].expand(out_f, ng, gs).reshape(out_f, -1); codes = t["codes"].to(dev).float() if has_codes else None
            dW = Wt - W; ok = S > 0; nz = int((~ok).sum().item()); n = int(ok.sum().item()); assert n > 0, name
            S = torch.where(ok, S, torch.full_like(S, float("inf")))          # zero-scale groups: |dW| / S = 0, no flips, not counted in n
            rel = dW.abs() / S; flat = rel[ok] if nz else rel.flatten(); fr = lambda m: m.float().sum().item() / n
            qb = torch.clamp(torch.round(W / S + 8), 0, 15); qt = torch.clamp(torch.round(Wt / S + 8), 0, 15)
            dw2 = dW.pow(2).sum().item(); w2 = W.pow(2).sum().item()
            if has_codes:
                qm = torch.clamp(torch.round(codes + dW / S), 0, 15); mflip = fr((qm != codes) & ok); gvr = fr((qb != codes) & ok)
                u = (codes - 8).view(out_f, ng, gs); d = dW.view(out_f, ng, gs)
                sc_num = ((d * u).sum(-1).pow(2) / u.pow(2).sum(-1).clamp_min(1e-12)).sum().item()
            else: mflip = fr(torch.round(dW / S) != 0); gvr = 0.0; sc_num = 0.0
            r = dict(n=n, n_zero_scale=nz, rel_dw_mean=rel.sum().item() / n, rel_dw_mean_capped=rel.clamp(max=1.0).sum().item() / n,
                     rel_dw_p50=flat.kthvalue(max(1, n // 2)).values.item(), rel_dw_p99=flat.kthvalue(max(1, int(0.99 * n))).values.item(),
                     frac_dw_over_half_bin=fr(rel > 0.5), frac_dw_over_one_bin=fr(rel > 1.0),
                     fro_ratio=(dw2 / w2) ** 0.5, rtn_flip_frac=fr(qb != qt), merge_flip_frac=mflip,
                     scale_share=(sc_num / max(dw2, 1e-30)) if has_codes else None, gptq_vs_rtn_base=gvr if has_codes else None, frac_identical=(dW == 0).float().mean().item())      # frac_identical: over ALL weights
            per[name] = r
            tot["n"] += n; tot["rel"] += r["rel_dw_mean"] * n; tot["half"] += r["frac_dw_over_half_bin"] * n; tot["one"] += r["frac_dw_over_one_bin"] * n
            tot["rtn"] += r["rtn_flip_frac"] * n; tot["merge"] += r["merge_flip_frac"] * n; tot["dw2"] += dw2; tot["w2"] += w2; tot["sc_num"] += sc_num; tot["gvr"] += gvr * n; tot["ident"] += r["frac_identical"] * (n + nz); tot["cap"] += r["rel_dw_mean_capped"] * n; tot["nz"] += nz; tot["nall"] += n + nz
            ty = [x for x in TYPES if name.endswith(x)]
            if ty:
                y = by[ty[0]]; y["n"] += n; y["rel"] += r["rel_dw_mean"] * n; y["half"] += r["frac_dw_over_half_bin"] * n; y["rtn"] += r["rtn_flip_frac"] * n; y["merge"] += r["merge_flip_frac"] * n; y["dw2"] += dw2; y["w2"] += w2
            if "lin" in build or "full" in build: cm[name] = qm.to(torch.int8).cpu()
            if "rtn" in build: cb[name] = qb.to(torch.int8).cpu(); ct[name] = qt.to(torch.int8).cpu()
            if li % 16 == 0: print(f"  {li + 1}/{len(names)} {name}: mean |dW|/bin {r['rel_dw_mean']:.4f}, over half a bin {r['frac_dw_over_half_bin']:.5f} ({time.time() - t0:.0f} s)", flush=True)
        nonq = {}
        for k in sorted(B):
            if k.endswith(".weight") and k[:-len(".weight")] in L: continue
            x = B[k].get_tensor(k).float(); y = T[k].get_tensor(k).float()
            nonq[k] = dict(n=x.numel(), fro_ratio=((y - x).norm() / x.norm().clamp_min(1e-30)).item(), max_abs_change=(y - x).abs().max().item())
    N = tot["n"]; layer_p50 = sorted(v["rel_dw_p50"] for v in per.values()); layer_fro = sorted(v["fro_ratio"] for v in per.values())
    nq_n = sum(v["n"] for v in nonq.values())
    res = dict(tag=a.tag, base=a.base, tuned=a.tuned, gptq_dir=a.gptq_dir, scales_file=a.scales_file, group_size=gs, n_layers=len(names), n_weights=N,
               n_zero_scale=tot["nz"], frac_zero_scale=tot["nz"] / tot["nall"],
               total=dict(rel_dw_mean=tot["rel"] / N, rel_dw_mean_capped=tot["cap"] / N, median_layer_rel_dw_p50=layer_p50[len(layer_p50) // 2], frac_dw_over_half_bin=tot["half"] / N, frac_dw_over_one_bin=tot["one"] / N,
                          fro_ratio=(tot["dw2"] / tot["w2"]) ** 0.5, median_layer_fro_ratio=layer_fro[len(layer_fro) // 2], rtn_flip_frac=tot["rtn"] / N, merge_flip_frac=tot["merge"] / N,
                          scale_share=(tot["sc_num"] / max(tot["dw2"], 1e-30)) if has_codes else None, gptq_vs_rtn_base=(tot["gvr"] / N) if has_codes else None, frac_identical=tot["ident"] / tot["nall"]),
               by_type={k: dict(n=v["n"], rel_dw_mean=v["rel"] / v["n"], frac_dw_over_half_bin=v["half"] / v["n"], rtn_flip_frac=v["rtn"] / v["n"], merge_flip_frac=v["merge"] / v["n"],
                                fro_ratio=(v["dw2"] / v["w2"]) ** 0.5) for k, v in by.items() if v["n"]},
               non_quantized=dict(n_tensors=len(nonq), n_values=nq_n, fro_ratio_weighted=sum(v["fro_ratio"] * v["n"] for v in nonq.values()) / max(nq_n, 1), per_tensor=nonq),
               per_layer=per, seconds=time.time() - t0)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); json.dump(res, open(a.out, "w"), indent=1)
    x = res["total"]
    print(f"{a.tag or a.tuned}: zero-scale weights excluded {res['frac_zero_scale']:.4f} | mean |dW|/bin {x['rel_dw_mean']:.4f} (capped at one bin {x['rel_dw_mean_capped']:.4f}) | over half a bin {x['frac_dw_over_half_bin']:.5f} | over one bin {x['frac_dw_over_one_bin']:.6f} | ||dW||/||W|| {x['fro_ratio']:.4f} | "
          f"rounding flips from 16 bits {x['rtn_flip_frac']:.4f} | flips merged into the file {x['merge_flip_frac']:.5f} | scale share {x['scale_share'] if x['scale_share'] is None else round(x['scale_share'], 4)} | bit-identical {x['frac_identical']:.3f} | non-quantized change {res['non_quantized']['fro_ratio_weighted']:.4f}", flush=True)
    if build:
        D = a.build_dir; os.makedirs(D, exist_ok=True); made = {}
        if "lin" in build: export_codes_to_gptq(cm, a.gptq_dir, os.path.join(D, "fixedgrid_lin")); made["fixedgrid_lin"] = 0
        if "full" in build: export_codes_to_gptq(cm, a.gptq_dir, os.path.join(D, "fixedgrid_full")); made["fixedgrid_full"] = swap_nonquant(os.path.join(D, "fixedgrid_full"), T)
        if "rtn" in build:
            export_codes_to_gptq(cb, a.gptq_dir, os.path.join(D, "rtngrid_base")); made["rtngrid_base"] = 0
            export_codes_to_gptq(ct, a.gptq_dir, os.path.join(D, "rtngrid_tuned")); made["rtngrid_tuned"] = swap_nonquant(os.path.join(D, "rtngrid_tuned"), T)
        res["built"] = made; json.dump(res, open(a.out, "w"), indent=1); print("built (non-quantized tensors swapped):", made, flush=True)
    print("wrote", a.out, f"({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
