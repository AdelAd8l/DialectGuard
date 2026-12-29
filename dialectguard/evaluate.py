"""Score a saved model and write results/<name>.json.   Owner: Abdallah

    python -m dialectguard.evaluate --model marbert
"""
import argparse
import json

import pandas as pd

from .config import PROCESSED_DIR, RESULTS_DIR
from .metrics import evaluate_predictions
from .models import load_model

# The sets a model is scored on. A set that was not built is skipped.
EVAL_SPLITS = ["dev", "test", "external", "franco", "gaming"]


# Read one processed set. keep_default_na stops text like 'NA' becoming empty.
def load_split(name: str) -> pd.DataFrame:
    path = PROCESSED_DIR / f"{name}.csv"
    if not path.exists():
        raise SystemExit(f"{path} is missing. Run: python -m dialectguard.build_dataset")
    frame = pd.read_csv(path, keep_default_na=False)
    return frame


def report(model, name: str, extra: dict | None = None) -> dict:
    """Evaluate on every split that exists. `dev` is for choosing, `test` for reporting."""
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "predictions").mkdir(exist_ok=True)
    result = {"model": name, **(extra or {})}
    for split in EVAL_SPLITS:
        if not (PROCESSED_DIR / f"{split}.csv").exists():
            continue
        frame = load_split(split)
        probabilities = model.predict_proba(frame["text"].tolist())
        # The predicted class is the one with the highest probability.
        predicted = probabilities.argmax(1)
        result[split] = evaluate_predictions(frame, predicted)
        # Keep every prediction, so the errors can be read later.
        frame.assign(predicted=predicted, confidence=probabilities.max(1)).to_csv(
            RESULTS_DIR / "predictions" / f"{name}_{split}.csv", index=False,
            encoding="utf-8-sig")
    (RESULTS_DIR / f"{name}.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    test = result.get("test", {})
    print(f"{name}: test macro-F1 {test.get('macro_f1', float('nan')):.4f}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    previous = RESULTS_DIR / f"{args.model}.json"
    extra = {}
    if previous.exists():  # keep the training settings
        old = json.loads(previous.read_text(encoding="utf-8"))
        extra = {k: v for k, v in old.items() if k in ("settings", "history")}
    report(load_model(args.model), args.model, extra)
