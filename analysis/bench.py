"""Deployment benchmark: tokens/s and peak VRAM for each artifact under vLLM, batch 1 and 16.
Artifacts: BF16 model, INT4 base (Marlin), INT4 base + LoRA adapter (vLLM LoRA), INT4 with learned scales (Marlin).
Each artifact runs in its own subprocess (in-process engines don't free memory).
Usage: python analysis/bench.py --out results/serving/bench.json
"""
import argparse, json, os, subprocess, sys, time

WORKER = r'''
import sys, json, time, torch
from vllm import LLM, SamplingParams
cfg = json.loads(sys.argv[1])
kw = dict(model=cfg["model"], dtype="bfloat16", gpu_memory_utilization=0.85, max_model_len=2048, seed=0, enable_prefix_caching=False)
if cfg.get("adapter"): kw.update(enable_lora=True, max_lora_rank=16)
llm = LLM(**kw)
tok = llm.get_tokenizer()
rows = [json.loads(l) for l in open("data/math500.jsonl")][:64]
prompts = [tok.apply_chat_template([{"role":"user","content":r["question"]+"\n\nPlease reason step by step, and put your final answer within \\boxed{}."}], tokenize=False, add_generation_prompt=True) for r in rows]
lr = None
if cfg.get("adapter"):
    from vllm.lora.request import LoRARequest
    lr = LoRARequest("a", 1, cfg["adapter"])
sp = SamplingParams(temperature=0.0, max_tokens=512, ignore_eos=True)
res = {}
for bs in (1, 16):
    ps = prompts[:bs]
    llm.generate(ps, sp, lora_request=lr)  # warmup
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t0 = time.time()
    outs = llm.generate(ps, sp, lora_request=lr)
    torch.cuda.synchronize(); dt = time.time() - t0
    ntok = sum(len(c.token_ids) for o in outs for c in o.outputs)
    res[f"bs{bs}"] = dict(tokens_per_s=ntok/dt, seconds=dt, gen_tokens=ntok, peak_alloc_gb=torch.cuda.max_memory_allocated()/2**30)
free, total = torch.cuda.mem_get_info(); res["gpu_used_gb_after"] = (total-free)/2**30
def dsize(p):
    return sum(os.path.getsize(os.path.join(d,f)) for d,_,fs in os.walk(p) for f in fs) if os.path.isdir(p) else None
import os; res["artifact_bytes"] = dsize(cfg["model"]); res["adapter_bytes"] = dsize(cfg["adapter"]) if cfg.get("adapter") else 0
print("BENCH_RESULT " + json.dumps(res))
'''

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True)
    ap.add_argument("--lora_run", default="runs/qwen15b_gsm8kcal/int4lora_lr1e-4_s0")
    ap.add_argument("--scales_run", default="runs/qwen15b_gsm8kcal/scale_lr5e-4_s0")
    a = ap.parse_args()
    from huggingface_hub import snapshot_download
    bf16 = snapshot_download("Qwen/Qwen2.5-1.5B-Instruct")
    arts = {
        "bf16": dict(model=bf16),
        "int4_base": dict(model="models/q15b_inst_int4"),
        "int4_plus_lora_adapter": dict(model="models/q15b_inst_int4", adapter=os.path.join(a.lora_run, "final")),
        "int4_learned_scales": dict(model=os.path.join(a.scales_run, "final_gptq")),
    }
    wpath = "/tmp/_bench_worker.py"; open(wpath, "w").write(WORKER)
    out = {}
    for name, cfg in arts.items():
        r = subprocess.run([sys.executable, wpath, json.dumps(cfg)], capture_output=True, text=True)
        line = [l for l in r.stdout.splitlines() if l.startswith("BENCH_RESULT ")]
        out[name] = json.loads(line[-1][len("BENCH_RESULT "):]) if line else dict(error=r.stderr[-3000:])
        print(name, json.dumps(out[name])[:300], flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True); json.dump(out, open(a.out, "w"), indent=1)

if __name__ == "__main__":
    main()
