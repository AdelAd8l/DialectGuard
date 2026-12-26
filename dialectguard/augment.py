"""Make short, noisy "game chat" copies of training messages.   Owner: Khaled

Only the training split is ever augmented. The label never changes: we only add
gaming words, stretch letters or repeat punctuation.
"""
import random

import pandas as pd

GAMING = ["gg", "noob", "team", "lag", "afk", "ez", "bro", "lol", "report", "rank"]


def _noisy(text: str, rng: random.Random) -> str:
    words = text.split()[:20]  # chat messages are short
    if not words:
        return text
    words.insert(rng.randrange(len(words) + 1), rng.choice(GAMING))
    if rng.random() < 0.5:
        i = rng.randrange(len(words))
        if len(words[i]) > 2 and words[i] not in GAMING:
            words[i] += words[i][-1]
    if rng.random() < 0.3:
        words.append(rng.choice(["!!", "??", "..", "😂", "😡"]))
    return " ".join(words)


def augment(frame: pd.DataFrame, share: float = 0.3, seed: int = 42) -> pd.DataFrame:
    rng = random.Random(seed)
    sample = frame.sample(frac=share, random_state=seed).copy()
    sample["text"] = [_noisy(t, rng) for t in sample["text"]]
    return sample
