"""Shared paths, labels and model names. Everyone imports from here.   Owner: Adel, Khaled, Abdallah"""
from pathlib import Path

# The project folder; every other path starts from it.
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
GAMING_DIR = ROOT / "gaming_test"

# The three answers of the system. The position in the list is the class number.
LABELS = ["clean", "offensive", "hate"]
LABEL2ID = {name: i for i, name in enumerate(LABELS)}

# One dialect group per source dataset. MPOLD is held out completely:
# it is only used to test how models cope with a platform they never saw.
DIALECTS = ["mixed", "egyptian", "levantine", "tunisian"]
DIALECT2ID = {name: i for i, name in enumerate(DIALECTS)}

# SEED makes a run repeatable; MAX_LENGTH is the message limit in tokens.
SEED = 42
MAX_LENGTH = 96

# Short name used in commands -> model name on Hugging Face.
TRANSFORMERS = {
    "marbert": "UBC-NLP/MARBERTv2",
    "arabert": "aubmindlab/bert-base-arabertv02-twitter",
    "camelbert": "CAMeL-Lab/bert-base-arabic-camelbert-da",
}
