"""Size of a LoRA update against the bins of the INT4 start, for RL and SFT adapters at several training steps.
SFT checkpoints at step counts close to the RL runs: the report compares 1,000 SFT steps at lr 2e-4 with 250 GRPO steps at 1e-4.
CPU only, every 4th output row of all 196 adapted layers. Usage: OMP_NUM_THREADS=2 nice -n 19 python analysis/update_size_by_step.py
"""
import json, os, glob, torch
from safetensors import safe_open
torch.set_num_threads(2)
QR = "models/q15b_inst_int4_rft"; OUT = "results/update_size/by_training_step.json"; G = 128; ROW = 4
sc = {}
for f in sorted(glob.glob(f"{QR}/*.safetensors")):
    with safe_open(f, "pt") as h:
        for k in h.keys():
            if k.endswith(".scales"): sc[k[:-7]] = h.get_tensor(k).float()
def lora(d):
    c = json.load(open(f"{d}/adapter_config.json")); s = c["lora_alpha"] / c["r"]; A, B = {}, {}
    with safe_open(f"{d}/adapter_model.safetensors", "pt") as h:
        for k in h.keys():
            n = k.replace("base_model.model.", "").replace(".lora_A.weight", "").replace(".lora_B.weight", "")
            (A if "lora_A" in k else B)[n] = h.get_tensor(k).float()
    return A, B, s
edges = torch.logspace(-7, 2, 4001)
def size(d):
    A, B, s = lora(d); hist = torch.zeros(4002); n = 0; tot = 0.0; over = 0; sq = 0.0; med = []
    for k in A:
        dW = s * (B[k][::ROW] @ A[k]); S = sc[k]; ng = -(-dW.shape[1] // G)
        if S.shape[0] == ng and S.shape[1] == B[k].shape[0]: S = S.t()
        assert S.shape == (B[k].shape[0], ng), (k, S.shape, dW.shape)
        bins = S[::ROW].repeat_interleave(G, 1)[:, :dW.shape[1]]; r = (dW.abs() / bins).flatten()
        med.append(r.median().item()); hist += torch.bincount(torch.bucketize(r, edges), minlength=4002).float(); n += r.numel(); tot += r.sum().item(); over += (r > 0.5).sum().item(); sq += dW.double().square().sum().item()
    cdf = hist.double().cumsum(0) / n; q = lambda p: edges[min(int((cdf < p).sum()), 4000)].item()
    return dict(layers=len(A), median_layer_avg_pct=100 * sum(med) / len(med), median_pct_of_bin=100 * q(0.5), mean_pct_of_bin=100 * tot / n, p99_bins=q(0.99), over_half_bin_pct=100 * over / n, fro=(sq * ROW) ** 0.5)
RUNS = [(f"RL INT4 LoRA, 250 steps, s{i}", f"runs/qwen15b/int4lora_lr1e-4_s{i}/final") for i in range(3)] + [(f"RL 16-bit LoRA, 250 steps, s{i}", f"runs/qwen15b/lora16_lr1e-4_s{i}/final") for i in range(3)]
RUNS += [(f"SFT 16-bit LoRA MATH, step {k}", f"runs/qwen15b/sft_lora16_passes_s0/kept/step-{k}") for k in (200, 400, 600, 800)] + [("SFT 16-bit LoRA MATH, step 1000", "runs/qwen15b/sft_lora16_passes_s0/final")]
res = {}
for name, d in RUNS:
    if not os.path.exists(f"{d}/adapter_model.safetensors"): print("missing", d, flush=True); continue
    res[name] = dict(path=d, **size(d)); v = res[name]
    print(f"{name:48s} layer-avg median {v['median_layer_avg_pct']:.2f} % | pooled {v['median_pct_of_bin']:.2f} % | mean {v['mean_pct_of_bin']:.2f} % | p99 {v['p99_bins']:.3f} bins | past half {v['over_half_bin_pct']:.5f} % | fro {v['fro']:.2f}", flush=True)
json.dump(res, open(OUT, "w"), indent=1)
