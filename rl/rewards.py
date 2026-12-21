"""Verifiable reward for GRPO: 1.0 if the last \\boxed{} matches the gold answer, else 0.0.
TRL reward-function signature: (prompts, completions, **kwargs) -> list[float]; gold comes in as
the dataset column `answer` via kwargs.
"""
import hashlib, random, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval.scoring import is_correct, last_boxed


def correctness_reward(prompts, completions, answer, **kwargs):
    out = []
    for c, a in zip(completions, answer):
        text = c[0]["content"] if isinstance(c, list) else c
        out.append(1.0 if is_correct(text, a) else 0.0)
    return out


def make_shuffled_reward(group, seed):
    """Control (config key reward_mode: shuffled): the true 0/1 rewards of one prompt's `group` completions, dealt back to
    those completions in random order. Each prompt keeps its number of rewarded completions, so the advantages have exactly the sizes of
    the real run and prompts with no reward spread still give no gradient; only the link between a reward and its completion is cut.
    The order is drawn from a hash of the seed and the group's texts, so it needs no state and a resumed run stays random."""
    def shuffled_reward(prompts, completions, answer, **kwargs):
        true = correctness_reward(prompts, completions, answer)
        assert len(true) % group == 0, f"{len(true)} completions, not a multiple of {group}"
        out = []
        for i in range(0, len(true), group):
            assert all(p == prompts[i] for p in prompts[i:i + group]), "completions of one prompt are not consecutive"
            texts = [c[0]["content"] if isinstance(c, list) else c for c in completions[i:i + group]]
            h = hashlib.sha256((str(seed) + "\x00" + "\x00".join(texts)).encode("utf-8", "replace")).digest()
            r = true[i:i + group]; random.Random(int.from_bytes(h[:8], "big")).shuffle(r); out += r
        lm = kwargs.get("log_metric")
        if lm is not None: lm("shuffle_agreement", sum(a == b for a, b in zip(true, out)) / len(out))
        return out
    return shuffled_reward


def format_rate(completions):
    """Diagnostic only: fraction of completions that contain a boxed answer."""
    n = 0
    for c in completions:
        text = c[0]["content"] if isinstance(c, list) else c
        n += last_boxed(text) is not None
    return n / max(1, len(completions))
