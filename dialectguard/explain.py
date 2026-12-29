"""Which words pushed the model to its decision?   Owner: Adel

    python -m dialectguard.explain --model marbert --text "..."
    python -m dialectguard.explain --model marbert --text "..." --lime

`word_importance` tries each word removed and alone: fast enough for the demo.
`lime_importance` is slower and is meant for the report.
"""
import argparse

import numpy as np

from .config import LABELS
from .models import load_model


def word_importance(model, text: str, target: int | None = None):
    """Return (probabilities, [(word, score)]).

    Two questions per word, and the score is the larger answer:
      - removed: how much does P(target) drop without it?
      - alone:   how much does the word by itself raise P(target)?
    The second one matters when a message holds two insults: removing either
    one changes little, although both are to blame.
    """
    # Only the first 64 words, to keep the demo fast.
    words = text.split()[:64]
    # The message once without each word.
    removed = [" ".join(words[:i] + words[i + 1:]) for i in range(len(words))]
    # One call: full message, empty message, each removal, each word alone.
    probabilities = model.predict_proba([text, ""] + removed + words)
    if target is None:
        target = int(probabilities[0].argmax())
    full, empty = probabilities[0, target], probabilities[1, target]
    drops = full - probabilities[2:2 + len(words), target]
    alone = probabilities[2 + len(words):, target] - empty
    # "alone" counts only when clearly high, so filler words are not blamed.
    scores = [max(float(d), float(a) if a > 0.3 else 0.0) for d, a in zip(drops, alone)]
    return probabilities[0], list(zip(words, scores))


# A second method (LIME): many random versions of the message. Slower.
def lime_importance(model, text: str, samples: int = 1000, seed: int = 42):
    from lime.lime_text import LimeTextExplainer

    target = int(model.predict_proba([text])[0].argmax())
    explainer = LimeTextExplainer(class_names=LABELS, split_expression=r"\s+",
                                  random_state=seed)
    explanation = explainer.explain_instance(
        text, lambda texts: np.asarray(model.predict_proba(list(texts))),
        labels=[target], num_features=10, num_samples=samples)
    return target, explanation.as_list(label=target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--lime", action="store_true")
    args = parser.parse_args()
    loaded = load_model(args.model)
    if args.lime:
        label, pairs = lime_importance(loaded, args.text)
    else:
        probs, pairs = word_importance(loaded, args.text)
        label = int(probs.argmax())
    print(f"prediction: {LABELS[label]}")
    for word, score in sorted(pairs, key=lambda p: -abs(p[1])):
        print(f"  {score:+.3f}  {word}")
