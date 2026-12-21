"""Shared answer extraction and scoring. Used by eval/, rl/rewards.py and sft/."""
import re

_BOXED = re.compile(r"\\boxed\s*\{")


def last_boxed(text: str):
    """Return the content of the last \\boxed{...} in text (brace-balanced), or None."""
    idx = None
    for m in _BOXED.finditer(text):
        idx = m.end()
    if idx is None:
        return None
    depth, out = 1, []
    for ch in text[idx:]:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(ch)
    return "".join(out).strip() if depth == 0 else None


def _norm_num(s: str):
    s = s.replace(",", "").replace("$", "").replace("\\%", "").replace("%", "").strip()
    s = re.sub(r"\\text\{.*?\}", "", s).strip()
    s = s.rstrip(".")
    try:
        v = float(s)
        return v
    except ValueError:
        return None


def is_correct(response: str, gold: str) -> bool:
    """1 if the last boxed answer matches gold. Numeric compare first, then math_verify."""
    pred = last_boxed(response)
    if pred is None:
        return False
    pn, gn = _norm_num(pred), _norm_num(gold)
    if pn is not None and gn is not None:
        return abs(pn - gn) < 1e-6 * max(1.0, abs(gn))
    try:
        from math_verify import parse, verify
        g = parse("\\boxed{" + gold + "}")
        p = parse("\\boxed{" + pred + "}")
        return bool(verify(g, p))
    except Exception:
        return pred.replace(" ", "") == gold.replace(" ", "")


PROMPT_SUFFIX = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."


def build_messages(question: str):
    return [{"role": "user", "content": question.strip() + PROMPT_SUFFIX}]
