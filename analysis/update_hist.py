"""Distribution of the merged LoRA update in quantization-bin units, for the report's first figure (CPU only, no GPU).
For each adapter trained over the INT4 start: dW = (alpha / r) B A for every adapted projection, divided elementwise by the scale of
the GPTQ group the weight belongs to (models/q15b_inst_int4, symmetric, group 128). A code can change under fixed-grid rounding only
where |dW| / scale > 0.5, since every weight of the start sits on a bin centre. The per-run summaries (median, p99, share over half a
bin) reproduce the per-layer statistics of analysis/survival.py (results/.../requant/requant_stats.json), pooled over all weights.
usage: python analysis/update_hist.py [--out results/update_size/histogram_qwen15b.json]
"""
import argparse, json, os
import torch
from safetensors import safe_open

RUNS = {"rl": [f"runs/qwen15b_gsm8kcal/int4lora_lr1e-4_s{i}/final" for i in range(3)]}   # INT4 LoRA over the start calibrated on GSM8K (models/q15b_inst_int4)
EDGES = torch.logspace(-6, 1, 141)          # 1e-6 ... 10 bins, 20 per decade


def scales_of(gptq_dir):
    S = {}
    for fn in sorted(os.listdir(gptq_dir)):
        if fn.endswith(".safetensors"):
            with safe_open(os.path.join(gptq_dir, fn), "pt") as f:
                for k in f.keys():
                    if k.endswith(".scales"): S[k[:-len(".scales")]] = f.get_tensor(k).t().float().contiguous()   # [out, n_groups]
    return S


def one(adapter, S, gs):
    cfg = json.load(open(os.path.join(adapter, "adapter_config.json"))); scal = cfg["lora_alpha"] / cfg["r"]
    assert not cfg.get("use_rslora"), cfg
    hist = torch.zeros(len(EDGES) + 1, dtype=torch.float64); n = over = 0; zeros = 0; sample = []
    with safe_open(os.path.join(adapter, "adapter_model.safetensors"), "pt") as f:
        keys = [k for k in f.keys() if k.endswith("lora_A.weight")]
        for kA in keys:
            name = kA[len("base_model.model."):-len(".lora_A.weight")]
            A = f.get_tensor(kA).float(); B = f.get_tensor(kA.replace("lora_A", "lora_B")).float()
            dW = scal * (B @ A); s = S[name]; out_f, ng = s.shape
            rel = (dW.abs() / s[:, :, None].expand(out_f, ng, gs).reshape(out_f, -1)).flatten()
            hist += torch.bincount(torch.bucketize(rel, EDGES), minlength=len(EDGES) + 1).double()
            n += rel.numel(); over += int((rel > 0.5).sum()); zeros += int((rel == 0).sum())
            idx = torch.randint(0, rel.numel(), (20000,), generator=torch.Generator().manual_seed(0)); sample.append(rel[idx])
    sm = torch.cat(sample)
    return dict(adapter=adapter, n_weights=n, n_layers=len(keys), share_over_half_bin=over / n, share_zero=zeros / n,
                p50_sampled=sm.median().item(), p99_sampled=torch.quantile(sm, 0.99).item(), mean_sampled=sm.mean().item(),
                hist=(hist / n).tolist())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--gptq_dir", default="models/q15b_inst_int4")
    ap.add_argument("--out", default="results/update_size/histogram_qwen15b.json"); ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args(); torch.set_num_threads(a.threads)
    gs = json.load(open(os.path.join(a.gptq_dir, "config.json")))["quantization_config"]["group_size"]
    S = scales_of(a.gptq_dir)
    res = dict(gptq_dir=a.gptq_dir, group_size=gs, edges=EDGES.tolist(),
               note="hist[i] = share of weights with edges[i-1] <= |dW|/scale < edges[i] (hist[0]: below edges[0]; hist[-1]: above edges[-1])",
               runs={k: [one(p, S, gs) for p in v if os.path.exists(p)] for k, v in RUNS.items()})
    os.makedirs(os.path.dirname(a.out), exist_ok=True); json.dump(res, open(a.out, "w"), indent=1)
    for k, v in res["runs"].items():
        for r in v: print(k, r["adapter"], f"p50 {r['p50_sampled']:.4f} p99 {r['p99_sampled']:.4f} over half {r['share_over_half_bin']:.2e} n {r['n_weights']}")


if __name__ == "__main__":
    main()
