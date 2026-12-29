"""Time to judge one chat message, on GPU and on CPU.   Owner: Adel

    python -m dialectguard.speed marbert small_distilled svm
"""
import json
import sys
import time

import numpy as np
import torch

from .config import MODELS_DIR, RESULTS_DIR
from .evaluate import load_split
from .models import TransformerModel, load_model


# Size of the saved model file in megabytes.
def size_mb(name: str) -> float:
    path = MODELS_DIR / name / "weights.pt"
    if not path.exists():
        path = MODELS_DIR / f"{name}.joblib"
    return path.stat().st_size / 1e6


# Time one message at a time, the way a live chat sends them.
def latency(model, texts) -> dict:
    model.predict_proba(texts[:5])  # warm-up
    times = []
    for text in texts:
        started = time.perf_counter()
        model.predict_proba([text])
        times.append((time.perf_counter() - started) * 1000)
    # The median is the usual time; p95 shows the slow cases.
    return {"median_ms": float(np.median(times)),
            "p95_ms": float(np.percentile(times, 95))}


def main(names) -> None:
    # The same 200 test messages for every model.
    texts = load_split("test")["raw"].sample(200, random_state=0).tolist()
    result = {}
    for name in names:
        entry = {"size_mb": round(size_mb(name), 1)}
        model = load_model(name)
        if isinstance(model, TransformerModel):
            if model.device == "cuda":
                entry["gpu"] = latency(model, texts)
                model = load_model(name, on="cpu")
            entry["cpu"] = latency(model, texts)
            # int8 weights: a common way to shrink a model for CPU servers
            model.net = torch.ao.quantization.quantize_dynamic(
                model.net, {torch.nn.Linear}, dtype=torch.qint8)
            entry["cpu_int8"] = latency(model, texts)
        else:
            entry["cpu"] = latency(model, texts)
        result[name] = entry
        print(name, entry)
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "speed.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:] or ["svm"])
