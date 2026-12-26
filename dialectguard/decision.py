"""Turn probabilities into an action. Used by the demo and the walk-through.   Owner: Abdallah"""
from .config import LABELS


def decide(probabilities, review_below: float, sensitivity: float) -> str:
    """clean, offensive, hate, or review.

    A message is flagged once P(offensive)+P(hate) reaches `sensitivity`.
    Unsure cases go to a human instead of being decided automatically.
    """
    harmful = float(probabilities[1] + probabilities[2])
    label = ("clean" if harmful < sensitivity
             else LABELS[1 + int(probabilities[2] > probabilities[1])])
    confidence = 1 - harmful if label == "clean" else harmful
    return "review" if confidence < review_below else label
