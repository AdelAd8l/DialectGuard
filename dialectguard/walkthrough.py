"""Follow one message from raw text to the final decision.   Owner: Adel, Khaled, Abdallah

    python -m dialectguard.walkthrough
    python -m dialectguard.walkthrough --text "..." --model marbert_franco

Prints every stage: cleaning, tokens, tensor shapes, probabilities, decision,
the words that drove it, what the word-count baseline sees, and how macro-F1 is
worked out from the confusion matrix.
"""
import argparse
import json
import sys

import numpy as np
import torch

from .blocklist import blocked_words
from .config import LABELS, MODELS_DIR, RESULTS_DIR
from .decision import decide
from .explain import word_importance
from .models import load_model
from .preprocess import STEPS

EXAMPLE = "@Player2 enta 7maaaar awy!!!! http://clip.gg/x"


def title(text: str) -> None:
    print(f"\n=== {text}")


# Stage 1: print each cleaning step that changes the text.
def show_cleaning(text: str) -> str:
    title("1. Cleaning (only the steps that change this message)")
    print(f"  raw: {text}")
    for name, step in STEPS:
        new = step(text)
        if new != text:
            print(f"  {name}:\n       {new}")
        text = new
    return text


# Stages 2 to 4: tokens, shapes and probabilities, taken from inside the model.
@torch.inference_mode()
def show_model(model, cleaned: str) -> np.ndarray:
    title("2. Tokens: what the model actually reads")
    batch = model.tokenizer([cleaned], truncation=True, max_length=model.max_length,
                            return_tensors="pt").to(model.device)
    ids = batch["input_ids"][0].tolist()
    for token, number in zip(model.tokenizer.convert_ids_to_tokens(ids), ids):
        print(f"  {number:>6}  {token}")

    title("3. Shapes passed from stage to stage")
    hidden = model.net.encoder(**batch).last_hidden_state
    first = hidden[:, 0]
    logits = model.net.label_head(first).float()
    probabilities = logits.softmax(-1)[0].cpu().numpy()
    print(f"  input_ids       {tuple(batch['input_ids'].shape)}   (messages, tokens)")
    print(f"  encoder output  {tuple(hidden.shape)}   (messages, tokens, numbers per token)")
    print(f"  [CLS] vector    {tuple(first.shape)}   (first token: summary of the message)")
    print(f"  logits          {tuple(logits.shape)}   (one raw score per class)")

    title("4. Softmax: raw scores to probabilities")
    for name, score, p in zip(LABELS, logits[0].tolist(), probabilities):
        print(f"  {name:10} logit {score:+.3f}  ->  probability {p:.3f}")
    return probabilities


# Stage 5: what the demo would do with these probabilities.
def show_decision(probabilities, raw: str, flag: float, review: float) -> None:
    title("5. Decision")
    harmful = float(probabilities[1] + probabilities[2])
    print(f"  harm probability = offensive + hate = {harmful:.3f}  (flag at {flag})")
    print(f"  model decision: {decide(probabilities, review, flag)}  "
          f"(ask a human when confidence is below {review})")
    found = blocked_words(raw)
    if found:
        print(f"  word list matches {found}: the demo flags it whatever the model says")


# Stage 7: the same message as the baseline sees it.
def show_baseline(cleaned: str, label: int) -> None:
    path = MODELS_DIR / "logreg.joblib"
    if not path.exists():
        return
    title("7. What the word-count baseline sees (strongest TF-IDF features)")
    pipeline = load_model("logreg").pipeline
    vector = pipeline.named_steps["tfidf"].transform([cleaned])
    names = pipeline.named_steps["tfidf"].get_feature_names_out()
    weights = pipeline.named_steps["model"].coef_[label]
    pairs = sorted(((float(v * weights[i]), names[i], float(v))
                    for i, v in zip(vector.indices, vector.data)), reverse=True)
    for push, name, value in pairs[:8]:
        kind, feature = name.split("__", 1)
        print(f"  {kind:5} '{feature}'  TF-IDF {value:.3f}, push towards "
              f"{LABELS[label]} {push:+.3f}")
    print(f"  {vector.nnz} features are non-zero. Word order beyond two words is lost.")


# Stage 8: macro-F1 calculated from the confusion matrix.
def show_metric(name: str) -> None:
    path = RESULTS_DIR / f"{name}.json"
    if not path.exists():
        return
    test = json.loads(path.read_text(encoding="utf-8"))["test"]
    table = np.array(test["confusion_matrix"])
    title(f"8. Macro-F1 worked out by hand ({name}, test set)")
    print("  rows = true class, columns = predicted:", ", ".join(LABELS))
    for label, row in zip(LABELS, table):
        print(f"  {label:10}", "  ".join(f"{v:5d}" for v in row))
    scores = []
    for i, label in enumerate(LABELS):
        right, predicted, true = table[i, i], table[:, i].sum(), table[i].sum()
        precision, recall = right / predicted, right / true
        scores.append(2 * precision * recall / (precision + recall))
        print(f"  {label:10} precision {right}/{predicted} = {precision:.3f}   "
              f"recall {right}/{true} = {recall:.3f}   F1 = {scores[-1]:.3f}")
    print(f"  macro-F1 = average of the three F1 = {np.mean(scores):.3f}")
    clean = table[0].sum() / table.sum()
    print(f"  always answering 'clean' would score only {2 * clean / (1 + clean) / 3:.3f}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles need this for Arabic
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--text", default=EXAMPLE)
    parser.add_argument("--model", default="marbert_franco")
    parser.add_argument("--flag", type=float, default=0.5, help="harm probability to flag at")
    parser.add_argument("--review", type=float, default=0.7, help="confidence to ask a human")
    args = parser.parse_args()

    model = load_model(args.model)
    cleaned = show_cleaning(args.text)
    probabilities = show_model(model, cleaned)
    show_decision(probabilities, args.text, args.flag, args.review)

    title("6. Which words drove it (removed, or alone)")
    _, pairs = word_importance(model, cleaned)
    for word, score in pairs:
        print(f"  {score:+.3f}  {word}")

    show_baseline(cleaned, int(probabilities.argmax()))
    show_metric(args.model)


if __name__ == "__main__":
    main()
