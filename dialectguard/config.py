"""Shared paths, labels and model names. Everyone imports from here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
GAMING_DIR = ROOT / "gaming_test"

LABELS = ["clean", "offensive", "hate"]
LABEL2ID = {name: i for i, name in enumerate(LABELS)}

# One dialect group per source dataset. MPOLD is held out completely:
# it is only used to test how models cope with a platform they never saw.
DIALECTS = ["mixed", "egyptian", "levantine", "tunisian"]
DIALECT2ID = {name: i for i, name in enumerate(DIALECTS)}

SEED = 42
MAX_LENGTH = 96

TRANSFORMERS = {
    "marbert": "UBC-NLP/MARBERTv2",
    "arabert": "aubmindlab/bert-base-arabertv02-twitter",
    "camelbert": "CAMeL-Lab/bert-base-arabic-camelbert-da",
}
