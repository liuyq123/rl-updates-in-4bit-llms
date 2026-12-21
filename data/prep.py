"""Download and normalise datasets to data/*.jsonl with fields id, question, answer, source, level.
Run: python data/prep.py
"""
import json, re, os, random
from datasets import load_dataset

OUT = os.path.dirname(os.path.abspath(__file__))


def dump(rows, name):
    p = os.path.join(OUT, name)
    with open(p, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"{name}: {len(rows)}")


def gsm8k_answer(a):
    return a.split("####")[-1].strip().replace(",", "")


def main():
    # GSM8K
    ds = load_dataset("openai/gsm8k", "main")
    train = [dict(id=f"gsm8k-train-{i}", question=r["question"], answer=gsm8k_answer(r["answer"]),
                  source="gsm8k", level=None) for i, r in enumerate(ds["train"])]
    test = [dict(id=f"gsm8k-test-{i}", question=r["question"], answer=gsm8k_answer(r["answer"]),
                 source="gsm8k", level=None) for i, r in enumerate(ds["test"])]
    random.Random(0).shuffle(train)
    dump(train[300:], "gsm8k_train.jsonl")
    dump(train[:300], "gsm8k_dev.jsonl")
    dump(test, "gsm8k_test.jsonl")

    # MATH (Hendrycks) train, levels 3-5
    from eval.scoring import last_boxed  # noqa
    ds = load_dataset("EleutherAI/hendrycks_math", "algebra")  # probe config list below
    rows = []
    for cfg in ["algebra", "counting_and_probability", "geometry", "intermediate_algebra",
                "number_theory", "prealgebra", "precalculus"]:
        d = load_dataset("EleutherAI/hendrycks_math", cfg)["train"]
        for i, r in enumerate(d):
            lvl = re.sub(r"\D", "", r["level"] or "")
            ans = last_boxed(r["solution"])
            if ans is None or not lvl:
                continue
            rows.append(dict(id=f"math-train-{cfg}-{i}", question=r["problem"], answer=ans,
                             source="math", level=int(lvl)))
    random.Random(0).shuffle(rows)
    hard = [r for r in rows if r["level"] >= 3]
    dump(hard[300:], "math_l35_train.jsonl")
    dump(hard[:300], "math_l35_dev.jsonl")

    # MATH500
    d = load_dataset("HuggingFaceH4/MATH-500")["test"]
    dump([dict(id=f"math500-{i}", question=r["problem"], answer=r["answer"], source="math500",
               level=r.get("level")) for i, r in enumerate(d)], "math500.jsonl")

    # AMC23
    d = load_dataset("math-ai/amc23")["test"]
    dump([dict(id=f"amc23-{i}", question=r["question"], answer=str(r["answer"]), source="amc23",
               level=None) for i, r in enumerate(d)], "amc23.jsonl")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(OUT))
    main()
