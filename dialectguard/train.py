"""Fine-tune an Arabic BERT.   Owner: Adel

    python -m dialectguard.train --model marbert --name marbert
    python -m dialectguard.train --model marbert --name marbert_focal --loss focal
    python -m dialectguard.train --model marbert --name marbert_multitask --multitask
    python -m dialectguard.train --model marbert --name lodo_egyptian --leave-out egyptian
    python -m dialectguard.train --model marbert --name marbert_small --layers 4 --teacher marbert

On a GPU with less than 8 GB add --batch 16.
"""
import argparse
import json
import math
import os
import random
import time

# Stops transformers fetching a second, unused copy of the weights.
os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from .augment import augment
from .config import (DIALECT2ID, DIALECTS, LABELS, MAX_LENGTH, MODELS_DIR, SEED,
                     TRANSFORMERS)
from .evaluate import load_split, report
from .franco import franco_copies
from .models import Classifier, TransformerModel, device


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_loader(frame, tokenizer, batch_size, shuffle):
    rows = list(zip(frame["text"].tolist(), frame["label"].tolist(),
                    [DIALECT2ID.get(d, 0) for d in frame["dialect"]]))

    def collate(batch):
        texts, labels, dialects = zip(*batch)
        encoded = tokenizer(list(texts), padding=True, truncation=True,
                            max_length=MAX_LENGTH, return_tensors="pt")
        return encoded, torch.tensor(labels), torch.tensor(dialects)

    return DataLoader(rows, batch_size=batch_size, shuffle=shuffle, collate_fn=collate)


def toxicity_loss(logits, labels, kind, weights):
    if kind == "plain":
        return F.cross_entropy(logits, labels)
    if kind == "weighted":
        return F.cross_entropy(logits, labels, weight=weights)
    # focal: down-weights the examples the model already gets right
    per_example = F.cross_entropy(logits, labels, reduction="none")
    return ((1 - torch.exp(-per_example)) ** 2 * per_example).mean()


@torch.inference_mode()
def dev_score(net, loader, on) -> float:
    net.eval()
    truth, predicted = [], []
    for encoded, labels, _ in loader:
        with torch.autocast(on, dtype=torch.bfloat16, enabled=on == "cuda"):
            logits, _ = net(**encoded.to(on))
        truth += labels.tolist()
        predicted += logits.argmax(-1).tolist()
    return float(f1_score(truth, predicted, average="macro"))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="marbert",
                        help=f"one of {list(TRANSFORMERS)}, or a model id/folder")
    parser.add_argument("--name", help="folder under models/ (default: --model)")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--loss", choices=["plain", "weighted", "focal"], default="weighted")
    parser.add_argument("--multitask", action="store_true", help="also predict dialect")
    parser.add_argument("--augment", action="store_true", help="add chat-style copies")
    parser.add_argument("--franco", action="store_true", help="add Franco-Arabic copies")
    parser.add_argument("--leave-out", choices=DIALECTS, help="hide one dialect in training")
    parser.add_argument("--layers", type=int, help="keep only the first N encoder layers")
    parser.add_argument("--teacher", help="distil from this trained model")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)

    set_seed(args.seed)
    on = device()
    name = args.name or args.model
    source = TRANSFORMERS.get(args.model, args.model)

    train_set, dev_set = load_split("train"), load_split("dev")
    if args.leave_out:
        train_set = train_set[train_set["dialect"] != args.leave_out]
        dev_set = dev_set[dev_set["dialect"] != args.leave_out]
    if args.augment:
        train_set = pd.concat([train_set, augment(train_set, seed=args.seed)],
                              ignore_index=True)

    if args.franco:
        train_set = pd.concat([train_set, franco_copies(train_set, seed=args.seed)],
                              ignore_index=True)

    tokenizer = AutoTokenizer.from_pretrained(source)
    encoder = AutoModel.from_pretrained(source, add_pooling_layer=False)
    if args.layers:
        encoder.encoder.layer = encoder.encoder.layer[:args.layers]
        encoder.config.num_hidden_layers = args.layers
    net = Classifier(encoder.float(), args.multitask).to(on)

    teacher = None
    if args.teacher:
        teacher = TransformerModel(MODELS_DIR / args.teacher, on).net

    loader = make_loader(train_set, tokenizer, args.batch, shuffle=True)
    dev_loader = make_loader(dev_set, tokenizer, 64, shuffle=False)
    counts = np.bincount(train_set["label"], minlength=len(LABELS))
    weights = torch.tensor(counts.sum() / (len(LABELS) * np.maximum(counts, 1)),
                           dtype=torch.float32, device=on)

    no_decay = ("bias", "LayerNorm.weight")
    optimizer = torch.optim.AdamW([
        {"params": [p for n, p in net.named_parameters() if not n.endswith(no_decay)],
         "weight_decay": 0.01},
        {"params": [p for n, p in net.named_parameters() if n.endswith(no_decay)],
         "weight_decay": 0.0},
    ], lr=args.lr)
    steps = len(loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, math.ceil(steps * 0.1), steps)

    folder = MODELS_DIR / name
    folder.mkdir(parents=True, exist_ok=True)
    print(f"{name}: {len(train_set)} training messages on {on}")
    best, history, started = -1.0, [], time.time()
    for epoch in range(1, args.epochs + 1):
        net.train()
        total = 0.0
        for encoded, labels, dialects in loader:
            encoded, labels = encoded.to(on), labels.to(on)
            with torch.autocast(on, dtype=torch.bfloat16, enabled=on == "cuda"):
                logits, dialect_logits = net(**encoded)
                loss = toxicity_loss(logits.float(), labels, args.loss, weights)
                if dialect_logits is not None:
                    loss = loss + 0.3 * F.cross_entropy(dialect_logits.float(), dialects.to(on))
                if teacher is not None:
                    with torch.no_grad():
                        target, _ = teacher(**encoded)
                    distil = F.kl_div(F.log_softmax(logits.float() / 2, -1),
                                      F.softmax(target.float() / 2, -1),
                                      reduction="batchmean") * 4
                    loss = 0.5 * loss + 0.5 * distil
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            total += loss.item()
        score = dev_score(net, dev_loader, on)
        history.append({"epoch": epoch, "loss": total / len(loader), "dev_macro_f1": score})
        print(f"  epoch {epoch}: loss {total / len(loader):.4f}  dev macro-F1 {score:.4f}",
              flush=True)
        if score > best:  # keep the best epoch, judged on dev (never on test)
            best = score
            torch.save(net.state_dict(), folder / "weights.pt")

    encoder.config.save_pretrained(folder)
    tokenizer.save_pretrained(folder)
    (folder / "meta.json").write_text(json.dumps(
        {"base": source, "multitask": args.multitask, "max_length": MAX_LENGTH}),
        encoding="utf-8")
    settings = {**vars(args), "name": name, "train_size": len(train_set),
                "seconds": round(time.time() - started)}
    del net, teacher
    torch.cuda.empty_cache()
    report(TransformerModel(folder, on), name, {"settings": settings, "history": history})


if __name__ == "__main__":
    main()
