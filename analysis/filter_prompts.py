"""Keep training prompts with 1..n-1 correct out of n base samples (non-zero GRPO advantage).
Usage: python analysis/filter_prompts.py --passrate results/pilot/A_int4_train_pass8.json --train data/gsm8k_train.jsonl --out data/filtered_train_A.jsonl
"""
import argparse, json, collections

ap = argparse.ArgumentParser()
ap.add_argument("--passrate", required=True); ap.add_argument("--train", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
pr = json.load(open(a.passrate))
by_id = {r["id"]: r for r in pr["per_problem"]}
hist = collections.Counter(r["n_correct"] for r in pr["per_problem"])
n = pr["per_problem"][0]["n"]
kept = []
for l in open(a.train):
    r = json.loads(l)
    p = by_id.get(r["id"])
    if p and 0 < p["n_correct"] < p["n"]:
        r["base_pass"] = p["n_correct"] / p["n"]; kept.append(r)
with open(a.out, "w") as f:
    for r in kept:
        f.write(json.dumps(r) + "\n")
tot = len(pr["per_problem"])
zero_adv = (hist[0] + hist[n]) / tot
print(f"hist n_correct/{n}: {dict(sorted(hist.items()))}")
print(f"zero-advantage rate (0 or {n} correct): {zero_adv:.3f}; kept {len(kept)}/{tot} -> {a.out}")
json.dump(dict(hist=dict(hist), zero_adv_rate=zero_adv, kept=len(kept), total=tot),
          open(a.out.replace(".jsonl", "_stats.json"), "w"), indent=1)
