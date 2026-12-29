"""Turn probabilities into an action. Used by the demo and the walk-through.   Owner: Abdallah"""
from .config import LABELS


def decide(probabilities, review_below: float, sensitivity: float) -> str:
    """clean, offensive, hate, or review.

    A message is flagged once P(offensive)+P(hate) reaches `sensitivity`.
    Unsure cases go to a human instead of being decided automatically.
    """
    # The two harmful classes added together.
    harmful = float(probabilities[1] + probabilities[2])
    # Under the level it is clean; otherwise the larger of the two harmful classes.
    label = ("clean" if harmful < sensitivity
             else LABELS[1 + int(probabilities[2] > probabilities[1])])
    # How sure we are of that answer.
    confidence = 1 - harmful if label == "clean" else harmful
    return "review" if confidence < review_below else label
