"""The held-out MATH set.
600 MATH *test* problems at levels 3-5 that are not in MATH500, chosen with a fixed seed before any candidate is evaluated on them.
Excluded by normalised problem text: MATH500, every MATH train problem (all levels; our train / dev / calibration rows all come
from the train split), and anything in data/math_l35_{train,dev}.jsonl or results/calib/rft256.jsonl.
Open once, at the end, after every candidate / budget / temperature choice is frozen.
Usage: python data/make_confirm.py  -> data/math_confirm600.jsonl + data/math_confirm600_stats.json
"""
import json, os, random, re, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from datasets import load_dataset
from eval.scoring import last_boxed

N, SEED = 600, 20260929
CFGS = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra", "precalculus"]


def norm(t):
    return re.sub(r"\s+", " ", t).strip().lower()


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    excl = set()
    for f in ("math500.jsonl", "math_l35_train.jsonl", "math_l35_dev.jsonl"):
        excl |= {norm(json.loads(l)["question"]) for l in open(os.path.join(here, f))}
    n_local = len(excl)
    test = []
    for cfg in CFGS:
        ds = load_dataset("EleutherAI/hendrycks_math", cfg)
        excl |= {norm(r["problem"]) for r in ds["train"]}
        for i, r in enumerate(ds["test"]):
            lvl = re.sub(r"\D", "", r["level"] or "")
            ans = last_boxed(r["solution"])
            if ans is None or not lvl:
                continue
            test.append(dict(id=f"math-test-{cfg}-{i}", question=r["problem"], answer=ans, source="math_test", level=int(lvl), type=cfg))
    cal = [json.loads(l)["prompt"][0]["content"] for l in open(os.path.join(here, "..", "results", "calib", "rft256.jsonl"))]
    cal = [norm(c) for c in cal]
    hard = [r for r in test if r["level"] >= 3]
    elig, drop = [], dict(overlap_text=0, in_calibration=0)
    for r in hard:
        q = norm(r["question"])
        if q in excl:
            drop["overlap_text"] += 1; continue
        if any(q in c for c in cal):
            drop["in_calibration"] += 1; continue
        elig.append(r)
    random.Random(SEED).shuffle(elig)
    pick = sorted(elig[:N], key=lambda r: r["id"])
    with open(os.path.join(here, "math_confirm600.jsonl"), "w") as f:
        for r in pick:
            f.write(json.dumps(r) + "\n")
    lv = {l: sum(r["level"] == l for r in pick) for l in (3, 4, 5)}
    ty = {c: sum(r["type"] == c for r in pick) for c in CFGS}
    stats = dict(seed=SEED, n=len(pick), test_total=len(test), test_l35=len(hard), eligible=len(elig), dropped=drop,
                 excluded_texts=len(excl), local_excluded_texts=n_local, levels=lv, types=ty,
                 note="selected before any model output on these problems; not to be used for selection")
    json.dump(stats, open(os.path.join(here, "math_confirm600_stats.json"), "w"), indent=1)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
