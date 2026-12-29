"""The models, behind one interface.   Owner: Adel

Every model offers `predict_proba(list_of_texts) -> array [n, 3]`, so the
evaluation, explanations and demo do not care which kind they are using.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import torch
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

from .config import DIALECTS, LABELS, MODELS_DIR
from .preprocess import normalize


class Classifier(nn.Module):
    """Arabic BERT encoder + toxicity head + optional dialect head."""

    def __init__(self, encoder, multitask: bool = False, dropout: float = 0.1):
        super().__init__()
        self.encoder = encoder
        hidden = encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        # One linear layer turns the 768 numbers into three scores.
        self.label_head = nn.Linear(hidden, len(LABELS))
        self.dialect_head = nn.Linear(hidden, len(DIALECTS)) if multitask else None

    # input_ids are the tokens; attention_mask marks the padding to ignore.
    def forward(self, input_ids, attention_mask, **_):
        output = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        first = self.dropout(output.last_hidden_state[:, 0])   # the [CLS] vector
        dialect = self.dialect_head(first) if self.dialect_head else None
        return self.label_head(first), dialect


# Use the GPU if there is one.
def device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


# A fine-tuned BERT loaded from models/<name>/.
class TransformerModel:
    def __init__(self, folder, on: str | None = None):
        folder = Path(folder)
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        self.name = folder.name
        self.max_length = meta["max_length"]
        self.device = on or device()
        self.tokenizer = AutoTokenizer.from_pretrained(folder)
        encoder = AutoModel.from_config(AutoConfig.from_pretrained(folder),
                                        add_pooling_layer=False)
        self.net = Classifier(encoder, meta["multitask"])
        self.net.load_state_dict(torch.load(folder / "weights.pt", map_location="cpu",
                                            weights_only=True))
        self.net.to(self.device).eval()

    # Text in, probabilities out: clean -> tokens -> model -> softmax.
    @torch.inference_mode()
    def predict_proba(self, texts, batch_size: int = 64) -> np.ndarray:
        cleaned = [normalize(t) for t in texts]
        rows = []
        for start in range(0, len(cleaned), batch_size):
            batch = self.tokenizer(cleaned[start:start + batch_size], padding=True,
                                   truncation=True, max_length=self.max_length,
                                   return_tensors="pt").to(self.device)
            logits, _ = self.net(**batch)
            rows.append(logits.float().softmax(-1).cpu().numpy())
        return np.concatenate(rows) if rows else np.empty((0, len(LABELS)))


# A saved TF-IDF baseline, used in the same way as the BERT models.
class BaselineModel:
    def __init__(self, path):
        path = Path(path)
        self.name = path.stem
        self.pipeline = joblib.load(path)

    def predict_proba(self, texts) -> np.ndarray:
        return self.pipeline.predict_proba([normalize(t) for t in texts])


# Names of all trained models found in models/.
def available_models() -> list[str]:
    if not MODELS_DIR.exists():
        return []
    # meta.json is written last, so a model still in training is not listed.
    names = [p.name for p in MODELS_DIR.iterdir() if (p / "meta.json").exists()]
    names += [p.stem for p in MODELS_DIR.glob("*.joblib")]
    return sorted(names)


def load_model(name: str, on: str | None = None):
    """Load a trained model by its name in the models/ folder.

    Only load .joblib files you created yourself: that format can run code.
    """
    if (MODELS_DIR / name / "meta.json").exists():
        return TransformerModel(MODELS_DIR / name, on)
    if (MODELS_DIR / f"{name}.joblib").exists():
        return BaselineModel(MODELS_DIR / f"{name}.joblib")
    raise FileNotFoundError(f"No model '{name}'. Available: {available_models()}")
