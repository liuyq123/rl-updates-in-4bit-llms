"""Calibration sets for GPTQ re-runs. Writes JSONL rows {"prompt": [msgs], "completion": [msgs]}.
  --rft FILE --n N --seed S      : N random rows of a rejection-sampled SFT file (BF16-teacher MATH solutions)
  --eval JSON --data JSONL       : the model's own sampled responses from eval/eval_vllm.py --save_responses (self-calibration)
"""
import argparse, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval.scoring import build_messages


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rft"); ap.add_argument("--eval"); ap.add_argument("--data")
    ap.add_argument("--n", type=int, default=256); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = []
    if a.rft:
        src = [json.loads(l) for l in open(a.rft)]
        random.Random(a.seed).shuffle(src)
        rows = [dict(id=r["id"], prompt=r["prompt"], completion=r["completion"]) for r in src[: a.n]]
    else:
        ev = json.load(open(a.eval)); q = {r["id"]: r for r in map(json.loads, open(a.data))}
        for p in ev["per_problem"][: a.n]:
            for t in p["responses"]:
                rows.append(dict(id=p["id"], prompt=build_messages(q[p["id"]]["question"]), completion=[dict(role="assistant", content=t)]))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} calibration rows -> {a.out}")


if __name__ == "__main__":
    main()
