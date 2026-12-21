"""Every number and table of the report, computed from the result files in results/.

    python report/make_tables.py

Writes report/numbers.json and report/tables/*.tex (the tables as LaTeX fragments, and three macro files with the numbers the report's text names).
Accuracies are held-out accuracies in percent at T = 0.6, top-p 0.95, 8 samples per problem: 600 MATH problems for the Qwen
models and the 1,319 GSM8K test problems for the others. Statistics are mean and sample standard deviation (sd) over seeds.
The +- of a difference between two approaches is sqrt(sd_1^2 + sd_2^2).
"""
import glob, json, math, os, statistics as st
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.environ.get("RESULTS_DIR", os.path.join(ROOT, "results")) + "/"
TAB = os.path.join(ROOT, "report", "tables")


def load(path): return json.load(open(R + path))
def acc(path): return float(np.mean([100 * e["n_correct"] / e["n"] for e in load(path)["per_problem"]]))
def runs(exp, name): return [f"heldout/{exp}/{name}_s{i}_t06.json" for i in range(9) if os.path.exists(f"{R}heldout/{exp}/{name}_s{i}_t06.json")]   # every seed that exists
def accs(exp, name): return [acc(f) for f in runs(exp, name)]
def num(x, p=1): return f"{x:.{p}f}" if round(x, p) >= 0 else f"$-${abs(x):.{p}f}"
def sgn(x, p=1): return f"+{x:.{p}f}" if x >= 0 else f"$-${-x:.{p}f}"
def sd_of_difference(*runs): return math.sqrt(sum(st.variance(v) for v in runs if len(v) > 1))
def pm(s): return r"\unskip\pmsd{" + f"{s:.1f}" + "}"
def mean_sd(v): return num(st.mean(v)) + (r"\pmsd{" + f"{st.stdev(v):.1f}" + "}" if len(v) > 1 else "")
def thousands(n): return f"{n:,}".replace(",", "{,}")


def write(name, lines):
    open(os.path.join(TAB, name + ".tex"), "w").write("\n".join(lines) + "\n")


def table(name, spec, head, body):
    lines = [f"\\begin{{tabular}}{{@{{}}{spec}@{{}}}}", "\\toprule", *head, "\\midrule"]
    lines += [r if isinstance(r, str) else " & ".join(r) + r" \\" for r in body]
    write(name, lines + ["\\bottomrule", "\\end{tabular}"])


# ---------------------------------------------------------------------------------------------------------------------
# The experiments. results/heldout/<experiment>/ holds one file per evaluated model:
#   int4_start, start16 (the 16-bit start), scale_s* (scale-space RL), rlgptq_s* (RL-then-GPTQ), rl16_s* (the merged 16-bit LoRA RL model before GPTQ)
def experiment(exp, scale="scale", sixteen=None):   # -> INT4 start, 16-bit start, S, P, M
    sixteen = sixteen or exp
    return (f"heldout/{exp}/int4_start_t06.json", f"heldout/{sixteen}/start16_t06.json", runs(exp, scale), runs(exp, "rlgptq"), runs(sixteen, "rl16"))
EXPERIMENTS = {
    "QOne": experiment("qwen15b"), "QThree": experiment("qwen3b"), "QSeven": experiment("qwen7b"), "LlOne": experiment("llama1b"), "LlThree": experiment("llama3b"),
    "OlOne": experiment("olmo1b"), "OlSeven": experiment("olmo7b"),
    # Gemma 3 1B: scale-space RL at the second learning rate (1.5e-4). GOnePre is the rate the pilots selected (5e-4).
    "GOne": experiment("gemma1b", scale="scale_lr1.5e-4"), "GOnePre": experiment("gemma1b", scale="scale_lr5e-4"),
    # other quantizers: the same merged 16-bit models quantized again, and scale-space RL on the other INT4 start
    "QOneAsym": experiment("qwen15b_asym", sixteen="qwen15b"), "LlOneAsym": experiment("llama1b_asym", sixteen="llama1b"), "QOneAwq": experiment("qwen15b_awq", sixteen="qwen15b")}
FEW_BOXED = ("LlOne", "LlOneAsym")   # these starts box few answers and score near zero, so the cost before RL and the gains are not given
EIGHT = ["QOne", "QThree", "QSeven", "LlOne", "LlThree", "OlOne", "OlSeven", "GOne"]

N, HX = {}, {}   # numbers.json, and the macros \Hx<experiment><field>
for k, (q, b, S, P, M) in EXPERIMENTS.items():
    Q, B, s, p, m = acc(q), acc(b), [acc(x) for x in S], [acc(x) for x in P], [acc(x) for x in M]
    o = dict(Q=Q, B=B, S=s, P=p, M=m, difference=st.mean(s) - st.mean(p), difference_sd=sd_of_difference(s, p), cost_after_rl=st.mean(m) - st.mean(p),
             gain_scale_space=st.mean(s) - Q, gain_16bit_lora=st.mean(m) - B)
    f = dict(Q=num(Q), S=num(st.mean(s)), P=num(st.mean(p)), Ssd=f"{st.stdev(s):.1f}", Psd=f"{st.stdev(p):.1f}", Lead=sgn(o["difference"]), LeadW=pm(o["difference_sd"]),
             L=num(o["cost_after_rl"]), GainS=sgn(o["gain_scale_space"]), GainSP=pm(st.stdev(s)), GainL=sgn(o["gain_16bit_lora"]),
             Sruns=" / ".join(num(x) for x in s), Pruns=" / ".join(num(x) for x in p), C="--")
    if k not in FEW_BOXED: o["cost_before_rl"] = B - Q; f["C"] = num(B - Q)
    N[k] = o; HX.update({f"Hx{k}{x}": v for x, v in f.items()})
    assert o["difference"] < o["cost_after_rl"], k   # Section 5.4: the difference stays below the cost after RL
HX["HxMeanLeadAll"] = num(st.mean(N[k]["difference"] for k in EIGHT))
HX["HxMeanLead"] = num(st.mean(N[k]["difference"] for k in EIGHT if k != "GOne"))   # without Gemma (Appendix E)
floor = acc("heldout/qwen15b/int4_start_regptq_t06.json")   # the untrained INT4 start decoded and quantized with GPTQ again
N["gptq_on_the_int4_start_costs"] = N["QOne"]["Q"] - floor; HX["HxLoFloorCost"] = num(N["QOne"]["Q"] - floor)

# ---------------------------------------------------------------------------------------------------------------------
# Table 8 (accuracies and their difference) and Table 9 (costs and gains)
def shade(cells): return cells[:2] + [r"\cellcolor{maincmp}" + x for x in cells[2:5]] + cells[5:]
def accuracy_row(label, k): return shade([label, f"\\Hx{k}Q", f"\\Hx{k}P\\pmsd{{\\Hx{k}Psd}}", f"\\Hx{k}S\\pmsd{{\\Hx{k}Ssd}}", f"\\Hx{k}Lead\\Hx{k}LeadW"])
LABELS = [("Qwen2.5-1.5B, MATH", "QOne"), ("Qwen2.5-3B, MATH", "QThree"), ("Qwen2.5-7B, MATH", "QSeven"), (r"Llama~3.2 1B, GSM8K$^\dagger$", "LlOne"),
          ("Llama~3.2 3B, GSM8K", "LlThree"), ("OLMo~2 1B, GSM8K", "OlOne"), ("OLMo~2 7B, GSM8K", "OlSeven"), ("Gemma~3 1B, GSM8K", "GOne")]
table("nt_main", "lcccc", [r" & \multicolumn{3}{c}{Held-out accuracy (\%)} & \\", r"\cmidrule(lr){2-4}", r"Experiment & INT4 start & RL-then-GPTQ & Scale-space RL & Difference \\"],
      [accuracy_row(lab, k) for lab, k in LABELS] + [r"\midrule", r"\multicolumn{5}{@{}l}{\emph{Other quantizers (not counted among the eight)}} \\",
       accuracy_row("Qwen2.5-1.5B, asymmetric GPTQ", "QOneAsym"), accuracy_row(r"Llama~3.2 1B, asymmetric GPTQ$^\dagger$", "LlOneAsym"), accuracy_row("Qwen2.5-1.5B, AWQ", "QOneAwq")])


def terms_row(label, k):
    gains = ["--", "--"] if k in FEW_BOXED else [f"\\Hx{k}GainS", f"\\Hx{k}GainL"]
    return [label, f"\\Hx{k}C", f"\\Hx{k}L", *gains, f"\\Hx{k}Lead\\Hx{k}LeadW"]
table("nt_s_terms06", "lccccc", [r" & \multicolumn{2}{c}{Cost of quantizing} & \multicolumn{2}{c}{Gain over its own start} & \\", r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
      r"Experiment & before RL & after RL & scale-space RL & 16-bit LoRA & Difference \\"],
      [terms_row(lab + (r"$^\ddagger$" if k == "GOne" else ""), k) for lab, k in LABELS] + [r"\midrule", terms_row("Qwen2.5-1.5B, asymmetric GPTQ", "QOneAsym"),
       terms_row("Qwen2.5-1.5B, AWQ", "QOneAwq"), terms_row(r"Llama~3.2 1B, asymmetric GPTQ$^\dagger$", "LlOneAsym")])

# Table 10: Gemma 3 1B under the selected and the second learning rate of scale-space RL
table("nt_s_gemma_lr", "lc", [r"Gemma~3 1B, GSM8K & Held-out accuracy (\%) \\"], [
    ["INT4 start", r"\HxGOneQ"], [r"RL-then-GPTQ, $3\times10^{-5}$ (runs)", r"\HxGOnePruns"], [r"scale-space RL, $5\times10^{-4}$, selected by the pilots (runs)", r"\HxGOnePreSruns"],
    [r"scale-space RL, $1.5\times10^{-4}$, follow-up (runs)", r"\HxGOneSruns"], r"\midrule", r" & Points \\", r"\midrule", [r"gain of the follow-up over the start", r"\HxGOneGainS{} \HxGOneGainSP"],
    [r"difference from RL-then-GPTQ, $5\times10^{-4}$", r"\HxGOnePreLead{} \HxGOnePreLeadW"], [r"difference from RL-then-GPTQ, $1.5\times10^{-4}$", r"\HxGOneLead{} \HxGOneLeadW"]])

# ---------------------------------------------------------------------------------------------------------------------
# Table 2: cost of quantizing before training, after GRPO and after SFT, and the accuracy difference after each
SFT = [("Qwen2.5-1.5B (MATH)", "QOne", "qwen15b"), ("Qwen2.5-3B (MATH)", "QThree", "qwen3b"), ("OLMo~2 1B (GSM8K)", "OlOne", "olmo1b"), ("Llama~3.2 3B (GSM8K)", "LlThree", "llama3b")]   # three SFT seeds at 1.5B, one elsewhere
body = []; N["sft"] = {}
for label, k, exp in SFT:
    s, p, m = (accs(exp, x) for x in ("sft_scale", "sft_gptq", "sft16")); e = N[k]
    N["sft"][k] = dict(S=s, P=p, M=m, cost_after_sft=st.mean(m) - st.mean(p), difference=st.mean(s) - st.mean(p))
    body.append([label, f"{e['cost_before_rl']:.1f}", f"{e['cost_after_rl']:.1f}", f"{N['sft'][k]['cost_after_sft']:.1f}", f"{e['difference']:+.1f}", f"{N['sft'][k]['difference']:+.1f}"])
table("rlsft_loss", "lccccc", [r" & \multicolumn{3}{c}{Cost of quantizing (16-bit minus GPTQ)} & \multicolumn{2}{c}{Accuracy difference} \\", r"\cmidrule(lr){2-4}\cmidrule(l){5-6}",
      r"Model & Before training & After GRPO & After SFT & GRPO & SFT \\"], body)

# ---------------------------------------------------------------------------------------------------------------------
# Table 7: the INT4 LoRA written into a checkpoint in each way. adapter: kept beside the INT4 model, rounded: merged into the 4-bit
# checkpoint and rounded onto its grid, regptq: merged into the 4-bit checkpoint and GPTQ re-run, m16: merged into the 16-bit model,
# g16: m16 after GPTQ. One adapter at Qwen2.5-3B, three elsewhere.
WAYS = ("adapter", "rounded", "regptq", "m16", "g16")
ROUTES = {label: (k, {w: accs(exp, "int4lora_" + w) for w in WAYS}) for label, k, exp in (("Qwen2.5-1.5B", "QOne", "qwen15b"), ("Qwen2.5-3B$^\\ast$", "QThree", "qwen3b"),
          ("Llama~3.2 1B$^\\dagger$", "LlOne", "llama1b"), ("Llama~3.2 3B", "LlThree", "llama3b"), ("OLMo~2 1B", "OlOne", "olmo1b"), ("Gemma~3 1B$^\\ddagger$", "GOne", "gemma1b"))}
N["int4_lora"] = {label: v for label, (k, v) in ROUTES.items()}
cols = list(ROUTES)
def route(way): return [mean_sd(ROUTES[c][1][way]) for c in cols]
table("nt_int4lora_routes", "l" + "c" * len(cols), [" & " + " & ".join(cols) + r" \\"], [
    ["INT4 start"] + [num(N[ROUTES[c][0]]["Q"]) for c in cols],
    ["INT4 LoRA, kept beside the INT4 model"] + route("adapter"),
    [r"\quad merged into the 4-bit checkpoint and rounded"] + route("rounded"),
    [r"\quad merged into the 4-bit checkpoint, GPTQ re-run"] + route("regptq"),
    [r"\quad \textit{merged into the 16-bit model (not 4-bit)}"] + route("m16"),
    [r"\quad merged into the 16-bit model, then GPTQ"] + route("g16"), r"\midrule",
    [r"\textit{16-bit LoRA RL model (not 4-bit)}"] + [mean_sd(N[ROUTES[c][0]]["M"]) for c in cols],
    ["RL-then-GPTQ"] + [mean_sd(N[ROUTES[c][0]]["P"]) for c in cols],
    ["Scale-space RL"] + [r"\HxGOneS\pmsd{\HxGOneSsd}" if c.startswith("Gemma") else mean_sd(N[ROUTES[c][0]]["S"]) for c in cols]])

# ---------------------------------------------------------------------------------------------------------------------
# Table 1: serving cost (analysis/bench_serving.py)
bench = load("serving/bench.json"); body = []
for label, k in (("16-bit model", "bf16"), ("INT4 start", "int4_base"), ("INT4 start + LoRA adapter", "int4_plus_lora_adapter"), ("Scale-space RL checkpoint", "int4_learned_scales")):
    x = bench[k]; size = f"{x['artifact_bytes'] / 1e9:.2f}\\,GB" + (f" + {x['adapter_bytes'] / 1e6:.0f}\\,MB" if x.get("adapter_bytes") else "")
    body.append([label, f"{x['bs1']['tokens_per_s']:.0f}", f"{x['bs16']['tokens_per_s']:.0f}", size])
table("serving", "lccc", [r"Served model (1.5B) & Tokens/s, batch 1 & Tokens/s, batch 16 & On disk \\"], body)

# Table 3: the 60-step learning-rate pilots. Rule: higher sampled dev accuracy at step 60, tie -> higher greedy accuracy, tie -> lower rate.
PILOTS = (("Qwen2.5 3B", "MATH", "qwen3b"), ("Qwen2.5 7B", "MATH", "qwen7b"), ("OLMo~2 1B", "GSM8K", "olmo1b"), ("OLMo~2 7B", "GSM8K", "olmo7b"),
          ("Llama~3.2 1B", "GSM8K", "llama1b"), ("Llama~3.2 3B", "GSM8K", "llama3b"), ("Gemma~3 1B", "GSM8K", "gemma1b"))
RATES = dict(d1=("3e-4", "5e-4"), f=("3e-5", "1e-4")); body = []; N["lr_pilots"] = {}
for name, task, d in PILOTS:
    choice = load(f"pilots/{d}.json"); cells = []
    for approach in ("d1", "f"):   # d1: scale-space RL, f: the 16-bit LoRA of RL-then-GPTQ
        lo, hi = RATES[approach]; a = choice[approach]; v = {r: 100 * a["step60"][r]["dev_T1"] for r in (lo, hi)}; g = {r: 100 * a["step60"][r]["dev_greedy"] for r in (lo, hi)}
        assert a["lr"] == (hi if (v[hi], g[hi]) > (v[lo], g[lo]) else lo), (d, approach)   # the rule reproduces every recorded choice
        cells += [(r"\textbf{%.1f}" if r == a["lr"] else "%.1f") % v[r] for r in (lo, hi)]; N["lr_pilots"][f"{d} {approach}"] = dict(selected=a["lr"], sampled=v, greedy=g)
    body.append([name, task] + cells)
write("lr_pilots", [r"\begin{tabular}{@{}llcccc@{}}", r"\toprule", r" & & \multicolumn{2}{c}{Scale-space RL} & \multicolumn{2}{c}{RL-then-GPTQ (16-bit LoRA)} \\",
      r"\cmidrule(lr){3-4}\cmidrule(lr){5-6} Model & Task & $3\times10^{-4}$ & $5\times10^{-4}$ & $3\times10^{-5}$ & $10^{-4}$ \\", r"\midrule",
      *[" & ".join(r) + r" \\" for r in body], r"\bottomrule", r"\end{tabular}"])

# ---------------------------------------------------------------------------------------------------------------------
# Update sizes relative to the grid spacing of the INT4 start
# Table 4: two RL updates of OLMo 2 1B, our 16-bit LoRA and AI2's full-parameter RLVR (allenai/OLMo-2-0425-1B-Instruct), and the share of
# the 16-bit gain that each way of writing them into 4 bits keeps: (converted model - the untrained start converted the same way) / gain.
# Sizes: analysis/official_pair_size.py. Evaluations: scripts/ai2_rlvr_check.sh.
size = load("update_size/olmo1b_two_updates.json")["size"]; ai2, ours = size["dpo__instruct"], [size[f"dpo__ourF_s{i}"] for i in range(3)]
U = "heldout/olmo1b_two_updates/"; o = N["OlOne"]; B, Q, RB = o["B"], o["Q"], acc(U + "start16_rounded_t06.json")   # RB: the 16-bit start rounded onto the grid
rl16, rlgptq, merged, rounded = (acc(U + f"ai2_{x}_t06.json") for x in ("rl16", "rlgptq", "merged_into_int4_rounded", "rounded_from16")); gain = rl16 - B
stat = lambda v: dict(mean=st.mean(v), sd=st.stdev(v)); lora = lambda name: [acc(f) for f in runs("olmo1b_two_updates", name)]
kept = dict(c=B - Q, ai2=dict(L=rl16 - rlgptq, kept_merge_into_4bit=(merged - Q) / gain, kept_rounded_from_16bit=(rounded - RB) / gain, kept_gptq=(rlgptq - Q) / gain),
            ours=dict(kept_merge_into_4bit=stat([(x - Q) / (m - B) for x, m in zip(lora("lora_merged_into_int4_rounded"), o["M"])]),
                      kept_rounded_from_16bit=stat([(x - RB) / (m - B) for x, m in zip(lora("lora_rounded_from16"), o["M"])]), kept_gptq=stat([(x - Q) / (m - B) for x, m in zip(o["P"], o["M"])])))
N["olmo1b_two_updates"] = kept; pct = lambda x, p=2: f"{100 * x:.{p}f}" + r"\,\%"
MAC = {"OpMeanBin": pct(ai2["rel_dw_mean"]), "OpHalfBin": pct(ai2["frac_dw_over_half_bin"], 4),
       "OpOursMeanBinMin": pct(min(x["rel_dw_mean"] for x in ours), 1), "OpOursMeanBinMax": pct(max(x["rel_dw_mean"] for x in ours), 1)}
half = [100 * x["frac_dw_over_half_bin"] for x in ours]; share = lambda d: num(d["mean"], 2) + r"\pmsd{" + f"{d['sd']:.2f}" + "}"
table("nt_s_update", "lccccc", [r" & \multicolumn{2}{c}{Size of the update} & \multicolumn{3}{c}{Share of the gain kept} \\", r"\cmidrule(lr){2-3}\cmidrule(l){4-6}",
      r" & & past half & merged into the & rounded from the & \\", r"Update of OLMo~2 1B & $|\Delta W|$ / spacing & the spacing & 4-bit model, rounded & 16-bit weights & GPTQ \\"], [
      ["GRPO, 16-bit LoRA", r"\OpOursMeanBinMin{} to \OpOursMeanBinMax", f"{min(half):.2f} to {max(half):.2f}" + r"\,\%"] + [share(kept["ours"][x]) for x in ("kept_merge_into_4bit", "kept_rounded_from_16bit", "kept_gptq")],
      ["AI2's RLVR, all parameters", r"\OpMeanBin", r"\OpHalfBin"] + [num(kept["ai2"][x], 2) for x in ("kept_merge_into_4bit", "kept_rounded_from_16bit", "kept_gptq")]])

# Table 5: the merged 16-bit LoRA update in every experiment (requant_stats.json of analysis/bf16_merge_quant.py, mean over seeds)
by_step = load("update_size/by_training_step.json")   # analysis/update_size_by_step.py
CAMPAIGNS = [("Qwen2.5-1.5B, MATH", None, "1e-4"), ("Qwen2.5-3B, MATH", "qwen3b", "1e-4"), ("Qwen2.5-7B, MATH", "qwen7b", "3e-5"), ("Llama~3.2 1B, GSM8K", "llama1b", "1e-4"),
             ("Llama~3.2 3B, GSM8K", "llama3b", "3e-5"), ("OLMo~2 1B, GSM8K", "olmo1b", "1e-4"), ("OLMo~2 7B, GSM8K", "olmo7b", "1e-4"), ("Gemma~3 1B, GSM8K", "gemma1b", "3e-5")]
RATE = {"1e-4": "$10^{-4}$", "3e-5": r"$3\times10^{-5}$"}; body = []; N["update_size"] = {}
for label, d, lr in CAMPAIGNS:
    if d is None:   # Qwen2.5-1.5B: the median from the probe of Table 6, the rounding counts were not measured
        med = st.mean(by_step[f"RL 16-bit LoRA, 250 steps, s{i}"]["median_layer_avg_pct"] for i in range(3)); body.append([label, RATE[lr], num(med), "--", "--"]); continue
    med, flip, ctrl = [], [], []
    for f in sorted(glob.glob(f"{R}update_size/{d}/rl16_s[012]_requant_stats.json")):
        s = json.load(open(f)); layers = s["per_layer"].values(); n = sum(v["n"] for v in layers)
        med.append(100 * sum(v["rel_dw_p50"] * v["n"] for v in layers) / n); flip.append(100 * s["flip_frac_total"]); ctrl.append(100 * s["rtn_scratch_flip_frac_total"])
    assert len(med) == 3, (d, len(med)); N["update_size"][d] = dict(median_pct_of_spacing=st.mean(med), codes_changed_pct=st.mean(flip), codes_changed_untrained_pct=st.mean(ctrl))
    body.append([label, RATE[lr], num(st.mean(med)), num(st.mean(flip)), num(st.mean(ctrl))])
table("nt_update_by_exp", "lcccc", [r" & LoRA & Median $|\Delta W|$ & \multicolumn{2}{c}{Codes of the start changed by rounding (\%)} \\", r"\cmidrule(l){4-5}",
      r"Experiment & learning rate & (\% of the spacing) & merged 16-bit model & untrained 16-bit start \\"], body)


# Table 6: update size by training length, GRPO against SFT (Qwen2.5-1.5B)
def size_row(label, rate, steps, keys):
    g = lambda f: st.mean(by_step[k][f] for k in keys); h = g("over_half_bin_pct"); d = max(1, -math.floor(math.log10(h))) if h > 0 else 1
    return [label, rate, thousands(steps), num(g("median_layer_avg_pct")), f"{100 * g('p99_bins'):.0f}", f"{h:.{d}f}" if h > 1e-6 else "0"]
table("nt_s_size_by_step", "lccccc", [r"Update (Qwen2.5-1.5B, LoRA rank 16) & Learning & Steps & Median $|\Delta W|$ & 99th percentile & Past half \\",
      r" & rate & & (\% of the spacing) & (\% of the spacing) & the spacing (\%) \\"], [
      size_row("GRPO on MATH, over the INT4 start", "$10^{-4}$", 250, [f"RL INT4 LoRA, 250 steps, s{i}" for i in range(3)]),
      size_row("GRPO on MATH, over the 16-bit start", "$10^{-4}$", 250, [f"RL 16-bit LoRA, 250 steps, s{i}" for i in range(3)]), r"\midrule",
      *[size_row("SFT on MATH, over the 16-bit start" if k == 200 else "", r"$2\times10^{-4}$" if k == 200 else "", k, [f"SFT 16-bit LoRA MATH, step {k}"]) for k in (200, 400, 600, 800, 1000)]])

# ---------------------------------------------------------------------------------------------------------------------
# Numbers the text names
MAC["CfN"] = str(load("heldout/qwen15b/int4_start_t06.json")["n_problems"]); MAC["GcTestN"] = MAC["OcTestN"] = thousands(load("heldout/gemma1b/int4_start_t06.json")["n_problems"])
diag = {json.loads(l)["file"].split("/")[-1].replace(".samples.jsonl.gz", ""): json.loads(l) for l in open(R + "format/llama1b_dev_format.jsonl")}
MAC["LscOneEfQr"], MAC["LscOneEfBf"] = (f"{100 * diag[k]['lenient_last_number_acc']:.1f}" for k in ("qr_dev_T1n4", "bf16_dev_T1n4"))   # Llama 3.2 1B starts, scored by the last number
MAC["OlMTEnd"] = f"{load('math_screen/olmo1b.json')['pilot']['dev_T1'][-1][1]:.1f}"   # OLMo 2 1B on MATH: sampled dev accuracy after the 60-step pilot
SH = {"AiL": num(kept["ai2"]["L"]), "AiC": num(kept["c"])}   # GPTQ on AI2's RL model and on its start
passes = "heldout/qwen15b_sft_passes/"; three, five, start = acc(passes + "sft16_step600_t06.json"), acc(passes + "sft16_step1000_t06.json"), acc(passes + "start16_t06.json")
three_gptq = acc(passes + "sft_gptq_step600_t06.json"); sft15 = N["sft"]["QOne"]
SH.update(SftStart=num(start), SftThree=num(three), SftFive=num(five), SftThreeFile=num(three_gptq), SftFiveFile=num(st.mean(sft15["P"])), SftLead=f"{sft15['difference']:+.1f}",
          SftThreeLoss=num(three - three_gptq), SftLeadThree=sgn(st.mean(sft15["S"]) - three_gptq))
ll = N["LlOne"]; worst = ll["P"].index(min(ll["P"]))   # the RL-then-GPTQ seed that lost its stop token
SH["LlOneNoSeed"] = sgn(st.mean(ll["S"]) - st.mean(x for i, x in enumerate(ll["P"]) if i != worst))
N["sft_passes_qwen15"] = dict(start=start, three_passes=three, five_passes=five, three_passes_gptq=three_gptq)

macros = lambda d, prefix="": [f"\\newcommand{{\\{prefix}{k}}}{{{v}}}" for k, v in d.items()]
write("macros", ["% written by report/make_tables.py"] + macros(MAC)); write("t06_macros", ["% written by report/make_tables.py"] + macros(HX)); write("short_macros", macros(SH, "Sh"))
json.dump(N, open(os.path.join(ROOT, "report", "numbers.json"), "w"), indent=1)
for k in EIGHT: print(f"{k:8s} INT4 start {N[k]['Q']:5.1f}  RL-then-GPTQ {st.mean(N[k]['P']):5.1f}  scale-space RL {st.mean(N[k]['S']):5.1f}  difference {N[k]['difference']:+.1f} +- {N[k]['difference_sd']:.1f}")
print("mean difference over the eight:", HX["HxMeanLeadAll"])
