"""Synthetic Franco-Arabic: for training and for measuring.   Owner: Khaled

    python -m dialectguard.franco          build data/processed/franco.csv

The public datasets contain almost no Franco, so we write Arabic messages in
Latin letters ourselves, with random spelling like real players use. The model
then sees them the same way it sees typed Franco: after `arabizi_to_arabic`.

This is SYNTHETIC. It shows the model copes with our spelling rules, not with
every real Franco writer; the hand-written game-chat set should include Franco.
"""
import random

import pandas as pd

from .config import PROCESSED_DIR
from .preprocess import arabizi_to_arabic

# Arabic letter -> the ways players type it. A repeated entry is chosen more often.
_LETTERS = {
    "ا": ["a"], "ب": ["b"], "ت": ["t"], "ث": ["th", "s", "t"], "ج": ["g", "g", "j"],
    "ح": ["7", "7", "h"], "خ": ["5", "kh", "7'"], "د": ["d"], "ذ": ["z", "d"],
    "ر": ["r"], "ز": ["z"], "س": ["s"], "ش": ["sh", "sh", "ch"], "ص": ["s", "9"],
    "ض": ["d"], "ط": ["t", "6"], "ظ": ["z"], "ع": ["3", "3", "3", "a"],
    "غ": ["gh", "8", "3'"], "ف": ["f"], "ق": ["2", "k", "q"], "ك": ["k"],
    "ل": ["l"], "م": ["m"], "ن": ["n"], "ه": ["h"], "و": ["o", "ou", "u", "w"],
    "ي": ["y", "i", "e", "ee"], "ة": ["a", "a", "ah"], "ء": ["2"], "ئ": ["2"],
    "ؤ": ["2"],
}
_VOWELS = "اويةى"


# One Arabic word in Latin letters, with a random spelling.
def _word(word: str, rng: random.Random) -> str:
    out, i = [], 0
    # The article ال is usually typed as el or al.
    if word.startswith("ال") and len(word) > 3:
        out.append(rng.choice(["el ", "el", "al"]))
        i = 2
    while i < len(word):
        char = word[i]
        if char == "و" and i == 0:
            out.append("w")
        elif char == "ي" and i == 0:
            out.append("y")
        elif char in _LETTERS:
            out.append(rng.choice(_LETTERS[char]))
            following = word[i + 1] if i + 1 < len(word) else ""
            # Franco writers often add the short vowels Arabic leaves out.
            if (char not in _VOWELS and following in _LETTERS and following not in _VOWELS
                    and rng.random() < 0.45):
                out.append(rng.choice("aaeo"))
        else:
            out.append(char)
        i += 1
    return "".join(out)


# The same for a whole message.
def to_franco(text: str, rng: random.Random) -> str:
    return " ".join(_word(w, rng) for w in str(text).split())


def franco_copies(frame: pd.DataFrame, share: float = 0.5, seed: int = 42) -> pd.DataFrame:
    """Extra training rows: Franco spelling, converted back as the app would."""
    rng = random.Random(seed)
    sample = frame.sample(frac=share, random_state=seed).copy()
    sample["text"] = [arabizi_to_arabic(to_franco(t, rng), force=True)
                      for t in sample["text"]]
    return sample


def build_test(seed: int = 7) -> None:
    """The test set rewritten in Franco (a different seed from training).

    `text` stays in Latin letters: models convert it themselves, as in the demo.
    """
    test = pd.read_csv(PROCESSED_DIR / "test.csv", keep_default_na=False,
                       encoding="utf-8-sig")
    rng = random.Random(seed)
    test["raw"] = test["text"] = [to_franco(t, rng) for t in test["text"]]
    test.to_csv(PROCESSED_DIR / "franco.csv", index=False, encoding="utf-8-sig")
    print(f"franco.csv: {len(test)} messages")


if __name__ == "__main__":
    build_test()
