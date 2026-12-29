"""TF-IDF baselines. Every transformer has to beat these.   Owner: Adel

    python -m dialectguard.baselines
"""
import argparse

import joblib
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from .config import MODELS_DIR, SEED
from .evaluate import load_split, report
from .models import BaselineModel


# Turns text into numbers: a weight for every word and group of characters.
def features() -> FeatureUnion:
    # Character n-grams cope with dialect spelling; word n-grams catch phrases.
    return FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                                 token_pattern=r"(?u)\S+")),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2,
                                 sublinear_tf=True, max_features=200_000)),
    ])


def candidates(name: str):
    """A few regularisation strengths, chosen on the dev split."""
    for strength in (0.3, 1.0, 3.0):
        if name == "logreg":
            yield strength, LogisticRegression(C=strength, max_iter=3000,
                                               class_weight="balanced", random_state=SEED)
        else:  # calibration gives the SVM probabilities for the demo
            svm = LinearSVC(C=strength / 3, class_weight="balanced", random_state=SEED)
            yield strength / 3, CalibratedClassifierCV(svm, cv=3)


# Try each setting, keep the one that is best on dev, save it and score it.
def train(name: str) -> None:
    train_set, dev_set = load_split("train"), load_split("dev")
    best = None
    for strength, classifier in candidates(name):
        pipeline = Pipeline([("tfidf", features()), ("model", classifier)])
        pipeline.fit(train_set["text"], train_set["label"])
        score = f1_score(dev_set["label"], pipeline.predict(dev_set["text"]),
                         average="macro")
        print(f"  {name} C={strength:.2f}: dev macro-F1 {score:.4f}")
        if best is None or score > best[0]:
            best = (score, strength, pipeline)
    MODELS_DIR.mkdir(exist_ok=True)
    path = MODELS_DIR / f"{name}.joblib"
    joblib.dump(best[2], path, compress=3)
    report(BaselineModel(path), name,
           {"settings": {"type": "tfidf", "C": best[1], "seed": SEED}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=["logreg", "svm"])
    args = parser.parse_args()
    for model_name in [args.only] if args.only else ["logreg", "svm"]:
        train(model_name)
