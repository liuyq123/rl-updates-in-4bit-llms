"""Figures 2 to 5 of the report, from report/numbers.json (written by report/make_tables.py) and the result files in results/.

    python report/make_tables.py && python report/make_figures.py

Writes figures/paper/*.pdf and *.png. Figure 1 of the report is a schematic drawn by hand and has no script here.
The figures in the report use Arial. Set FIG_FONT_DIR to a folder with Arial's .ttf files if matplotlib does not find the font,
otherwise its default sans-serif font is used. A rebuilt figure also carries a new creation date, so the file differs even
when the picture is the same.
"""
import glob, json, math, os, statistics as st
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.environ.get("RESULTS_DIR", os.path.join(ROOT, "results")) + "/"
OUT = os.path.join(ROOT, "figures", "paper"); os.makedirs(OUT, exist_ok=True)
N = json.load(open(os.path.join(ROOT, "report", "numbers.json")))

for f in glob.glob(os.path.join(os.environ.get("FIG_FONT_DIR", ""), "arial*.ttf")) if os.environ.get("FIG_FONT_DIR") else []: font_manager.fontManager.addfont(f)
ARIAL = any(f.name == "Arial" for f in font_manager.fontManager.ttflist)
BLUE, ORANGE, GREEN, GRAY, MUTED, GRID, AXIS, INK = "#2a78d6", "#eb6834", "#1baf7a", "#b9b7ae", "#898781", "#e1e0d9", "#c3c2b7", "#000000"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 8, "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "pdf.fonttype": 42,
                     "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"})
if ARIAL: plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold", "mathtext.cal": "Arial"})
WIDTH, TICK, LABEL, TITLE = 5.5, 8, 8.5, 9   # the text width of the page in inches, and font sizes in pt as printed


def style(ax, ylabel=None):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True); ax.tick_params(length=0, labelsize=TICK)
    if ylabel: ax.set_ylabel(ylabel)
    ax.xaxis.label.set_size(LABEL); ax.yaxis.label.set_size(LABEL)


def save(fig, name):
    fig.tight_layout(); fig.savefig(f"{OUT}/{name}.png", dpi=200); fig.savefig(f"{OUT}/{name}.pdf"); plt.close(fig); print("wrote", name)


def figure2():
    """(a) Size of the merged RL update relative to the grid spacing. (b) Held-out gain of the INT4 LoRA written in four ways (Qwen2.5-1.5B)."""
    H = json.load(open(R + "update_size/histogram_qwen15b.json")); E = H["edges"]   # analysis/update_hist.py
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.25)); xs = [math.sqrt(E[i - 1] * E[i]) for i in range(1, len(E))]
    per = [r["hist"][1:len(E)] for r in H["runs"]["rl"]]; mean = [st.mean(p[i] for p in per) * 20 for i in range(len(xs))]; a.plot(xs, mean, color=BLUE, linewidth=2)
    a.text(xs[mean.index(max(mean))] * 0.30, max(mean) * 1.03, f"RL (GRPO)\nmedian\n{st.mean(r['p50_sampled'] for r in H['runs']['rl']):.2f} of\nthe spacing", color=BLUE, fontsize=TICK, ha="right", va="top")
    a.axvline(0.5, color=INK, linewidth=0.9, linestyle=(0, (3, 2))); a.text(0.62, 0.86, "half the\nspacing:\ncode\nchanges", fontsize=TICK, color=INK, va="top", ha="left")
    a.set_xscale("log"); a.set_xlim(1e-4, 10); a.set_xlabel("|ΔW| / grid spacing"); style(a, "share of weights per decade"); a.set_ylim(0, 1.05); a.set_title("(a) Size of the RL update", loc="left", fontsize=TITLE)
    q = N["QOne"]["Q"]; lora = N["int4_lora"]["Qwen2.5-1.5B"]
    for i, v in enumerate((lora["adapter"], lora["g16"], lora["rounded"], lora["regptq"])):
        m, s = st.mean(v) - q, st.stdev(v)
        b.bar(i, m, width=0.6, color=BLUE, alpha=0.9 if i == 0 else 0.55, zorder=2); b.errorbar(i, m, yerr=s, color=INK, capsize=3, linewidth=0.9, zorder=3)
        b.text(i, m + s + 0.15, f"+{m:.1f}", ha="center", va="bottom", fontsize=TICK, color=INK)
    b.axhline(0, color=AXIS, linewidth=0.8); b.set_ylim(0, 6.6); b.set_xticks(range(4)); b.set_xticklabels(["kept\nseparate", "16-bit\nmerge,\nGPTQ", "rounded\nonto its\ngrid", "GPTQ\nre-run"])
    style(b, "gain over the start"); b.set_title("(b) RL gain, $T=0.6$", loc="left", fontsize=TITLE); save(fig, "fig13_subbin_t06")


def figure3():
    """(a) Qwen2.5-1.5B with three quantizers: the cost of quantizing the untrained model and the accuracy difference. (b) The cost after RL by model size."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.5), gridspec_kw=dict(width_ratios=[1.25, 1])); w = 0.36
    quantizers = [("QOneAsym", "asymmetric\nGPTQ"), ("QOne", "symmetric\nGPTQ"), ("QOneAwq", "AWQ")]
    for i, (k, _) in enumerate(quantizers):
        c, d, s = N[k]["cost_before_rl"], N[k]["difference"], N[k]["difference_sd"]; x1, x2 = i - w / 2 - 0.02, i + w / 2 + 0.02
        a.bar(x1, c, width=w, color=GRAY, zorder=2, label="cost before RL" if i == 0 else None); a.text(x1, c + 0.15, f"{c:.1f}", ha="center", va="bottom", fontsize=TICK, color=INK)
        a.bar(x2, d, width=w, color=BLUE, alpha=0.9, zorder=2, label="accuracy difference" if i == 0 else None); a.errorbar(x2, d, yerr=s, color=INK, capsize=3, linewidth=0.9, zorder=3)
        a.text(x2, d + s + 0.15, f"{d:+.1f}", ha="center", va="bottom", fontsize=TICK, color=INK)
    a.axhline(0, color=AXIS, linewidth=0.8, zorder=1); a.set_xlim(-0.6, 2.6); a.set_ylim(-1.6, 12.2); a.set_yticks(range(0, 11, 2)); a.set_xticks(range(3)); a.set_xticklabels([l for _, l in quantizers])
    style(a, "points"); a.legend(frameon=False, fontsize=TICK, loc="upper left", handlelength=1.0, labelspacing=0.3, borderaxespad=0.1); a.set_title("(a) Qwen2.5-1.5B, $T=0.6$", loc="left", fontsize=TITLE, pad=7)
    families = {"Qwen2.5": (BLUE, [("QOne", 1.5), ("QThree", 3), ("QSeven", 7)]), "OLMo 2": (ORANGE, [("OlOne", 1), ("OlSeven", 7)]), "Llama 3.2": (GREEN, [("LlOne", 1), ("LlThree", 3)]), "Gemma 3": (MUTED, [("GOne", 1)])}
    for name, (col, sizes) in families.items():   # small dots: the same merged model before and after GPTQ, seeds 0 to 2
        for k, x in sizes: v = [m - p for m, p in zip(N[k]["M"], N[k]["P"])]; b.scatter([x] * len(v), v, s=9, color=col, alpha=0.35, linewidths=0, zorder=2)
        b.plot([x for _, x in sizes], [N[k]["cost_after_rl"] for k, _ in sizes], color=col, linewidth=2, marker="o", markersize=6, markeredgecolor="white", markeredgewidth=1.4, label=name, zorder=3)
    b.set_xscale("log"); b.set_xticks([1, 1.5, 3, 7]); b.set_xticklabels(["1B", "1.5B", "3B", "7B"]); b.minorticks_off(); b.set_xlim(0.85, 8.2); b.set_ylim(0, 10.6); b.set_xlabel("model size"); style(b, "cost after RL (points)")
    b.set_title("(b) Cost after RL by size, $T=0.6$", loc="left", fontsize=TITLE, pad=7)
    b.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=1, borderpad=0.1, fontsize=TICK, loc="upper right", handlelength=1.2, labelspacing=0.3, borderaxespad=0.1); save(fig, "fig14_rule_t06")


def figure4():
    """The accuracy difference, scale-space RL minus RL-then-GPTQ, in the eight experiments."""
    groups = [("Qwen2.5, MATH", [("QOne", "1.5B"), ("QThree", "3B"), ("QSeven", "7B")]), ("Llama 3.2, GSM8K", [("LlOne", "1B\u2020"), ("LlThree", "3B")]),
              ("OLMo 2, GSM8K", [("OlOne", "1B"), ("OlSeven", "7B")]), ("Gemma 3, GSM8K", [("GOne", "1B")])]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.1)); x = 0.0; xs, labels = [], []
    for name, members in groups:
        x0 = x
        for k, lab in members:
            d, s = N[k]["difference"], N[k]["difference_sd"]
            ax.bar(x, d, width=0.62, color=BLUE, alpha=0.9, zorder=2); ax.errorbar(x, d, yerr=s, color=INK, capsize=3, linewidth=0.9, zorder=3)
            ax.text(x, d + s + 0.2, f"{d:+.1f}", ha="center", va="bottom", fontsize=TICK, color=INK); xs.append(x); labels.append(lab); x += 1
        ax.text((x0 + x - 1) / 2, -0.21, name, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=TICK, color=INK); x += 1.0
    ax.axhline(0, color=AXIS, linewidth=0.8, zorder=1); ax.set_xticks(xs); ax.set_xticklabels(labels); ax.set_xlim(-0.8, xs[-1] + 0.8); ax.set_ylim(-2, 8); ax.set_yticks(range(-2, 9, 2))
    style(ax, "accuracy difference\n(points)"); save(fig, "fig16_difference_t06")


def figure5():
    """Gemma 3 1B, scale-space RL: training reward by step at the learning rate the pilots selected and at the second one, seeds 0 to 2.
    The reward is the share of a step's 256 completions that are correct. Centered 25-step moving average, shorter windows at the two ends."""
    panels = [("(a) $5\\times10^{-4}$, selected by the pilots", [f"gemma1b_scale_lr5e-4_s{s}" for s in range(3)]), ("(b) $1.5\\times10^{-4}$, second rate", [f"gemma1b_scale_lr1.5e-4_s{s}" for s in range(3)])]
    def reward(run):
        by_step = {}
        for line in open(f"{R}training_logs/{run}.jsonl"):
            try: r = json.loads(line)
            except ValueError: continue
            if "grad_norm" in r and r["step"] <= 250: by_step[r["step"]] = r["reward"]   # a step logged again after a restart replaces the earlier line
        assert sorted(by_step) == list(range(1, 251)), run; return [by_step[k] for k in range(1, 251)]
    def smooth(v, h=12): return [st.mean(v[max(0, i - h):i + h + 1]) for i in range(len(v))]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.05), sharey=True); x = list(range(1, 251))
    for ax, (title, runs) in zip(axes, panels):
        S = [reward(d) for d in runs]; m = [st.mean(c) for c in zip(*S)]
        for i, v in enumerate(S): ax.plot(x, smooth(v), color=BLUE, linewidth=0.8, alpha=0.45, zorder=2, label="single run" if i == 0 else None)
        ax.plot(x, smooth(m), color=BLUE, linewidth=2, zorder=3, label="mean of the three runs")
        ax.set_xlim(0, 252); ax.set_xticks(range(0, 251, 50)); ax.set_ylim(0.48, 0.70); ax.set_yticks([0.5, 0.55, 0.6, 0.65, 0.7]); ax.set_xlabel("training step"); style(ax); ax.set_title(title, loc="left", fontsize=TITLE, pad=7)
    axes[0].set_ylabel("training reward", fontsize=LABEL); axes[0].legend(frameon=False, fontsize=TICK, loc="upper left", handlelength=1.4, labelspacing=0.3, borderaxespad=0.1); save(fig, "fig17_gemma_reward")


if __name__ == "__main__":
    for f in (figure2, figure3, figure4, figure5): f()
