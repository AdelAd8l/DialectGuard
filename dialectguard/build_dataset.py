"""Turn the five raw datasets into one clean benchmark.   Owner: Khaled

    python -m dialectguard.build_dataset

Writes data/processed/{train,dev,test,external}.csv (and gaming.csv once the
team has labelled gaming_test/) plus summary.json.

Label mapping to clean / offensive / hate
    OSACT 2022   NOT_OFF -> clean | OFF -> offensive | HS1..HS6 -> hate
    Egyptian     Neutral -> clean | Offensive -> offensive
                 Sexism, Religious Discrimination, Racism -> hate
    L-HSAB,      normal -> clean | abusive -> offensive | hate -> hate
    T-HSAB
    MPOLD        Non-Offensive -> clean | Offensive -> offensive | HS -> hate
"""
import csv
import json

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

from .config import GAMING_DIR, LABEL2ID, LABELS, PROCESSED_DIR, RAW_DIR, SEED
from .preprocess import dedup_key, normalize

NEAR_DUPLICATE = 0.9  # cosine similarity of character 3-5 grams
_THREE_WAY = {"normal": "clean", "abusive": "offensive", "hate": "hate"}


# A text file as a list of its non-empty lines.
def _lines(name):
    text = (RAW_DIR / name).read_text(encoding="utf-8-sig")
    return [line.rstrip("\r") for line in text.split("\n") if line.strip()]


# Every dataset gets the same four columns, so they can be joined.
def _frame(texts, labels, dialect, source):
    return pd.DataFrame({"raw": list(texts), "label_name": list(labels),
                         "dialect": dialect, "source": source})


# OSACT has two label columns; hate wins over offensive.
def _osact_label(offensive, hate):
    if hate.startswith("HS"):
        return "hate"
    return "offensive" if offensive == "OFF" else "clean"


# OSACT has official train, dev and test files.
def load_osact():
    splits = {}
    for split in ("train", "dev"):
        rows = [line.split("\t") for line in _lines(f"osact_{split}.txt")]
        splits[split] = _frame([r[1] for r in rows],
                               [_osact_label(r[2], r[3]) for r in rows], "mixed", "osact")
    texts = [line.split("\t")[1] for line in _lines("osact_test.txt")]
    # The test labels are in separate files, in the same order as the texts.
    offensive, hate = _lines("osact_test_offensive.txt"), _lines("osact_test_hate.txt")
    assert len(texts) == len(offensive) == len(hate), "OSACT test files do not line up"
    splits["test"] = _frame(texts, map(_osact_label, offensive, hate), "mixed", "osact")
    return splits


# `stratify` keeps the share of each class the same in both parts.
def _split(frame, test_size, seed=SEED):
    return train_test_split(frame, test_size=test_size, random_state=seed,
                            stratify=frame["label_name"])


# The Egyptian set has train and test; we take 10% of train as dev.
def load_egyptian():
    mapping = {"neutral": "clean", "offensive": "offensive", "sexism": "hate",
               "religious discrimination": "hate", "racism": "hate"}
    splits = {}
    for split in ("train", "test"):
        data = pd.read_parquet(RAW_DIR / f"egyptian_{split}.parquet")
        labels = data["label"].str.strip().str.lower().map(mapping)
        assert labels.notna().all(), f"unknown label: {sorted(data['label'].unique())}"
        splits[split] = _frame(data["text"], labels, "egyptian", "egyptian")
    splits["train"], splits["dev"] = _split(splits["train"], 0.1)
    return splits


def _random_splits(frame):
    """80/10/10 for datasets without official splits; copies removed first."""
    frame = drop_conflicts(frame)
    train, rest = _split(frame, 0.2)
    dev, test = _split(rest, 0.5)
    return {"train": train, "dev": dev, "test": test}


# The Levantine set has no official split.
def load_lhsab():
    data = pd.read_csv(RAW_DIR / "lhsab.tsv", sep="\t", encoding="utf-8-sig")
    data = data[data["Class"].isin(_THREE_WAY)]
    return _random_splits(_frame(data["Tweet"], data["Class"].map(_THREE_WAY),
                                 "levantine", "lhsab"))


# The Tunisian set has no official split either.
def load_thsab():
    data = pd.read_excel(RAW_DIR / "thsab.xlsx", header=None, names=["text", "label"])
    data = data[data["label"].isin(_THREE_WAY)]
    return _random_splits(_frame(data["text"], data["label"].map(_THREE_WAY),
                                 "tunisian", "thsab"))


# MPOLD is only used to test on platforms the model never saw.
def load_mpold():
    data = pd.read_excel(RAW_DIR / "mpold.xlsx")
    kind = data["Vulgar:V/HateSpeech:HS/None:-"].astype(str).str.strip()
    offensive = data["Majority_Label"] == "Offensive"
    labels = np.where(~offensive, "clean", np.where(kind == "HS", "hate", "offensive"))
    frame = _frame(data["Comment"], labels, "", "mpold")
    frame["dialect"] = data["Platform"].str.lower().to_numpy()  # scores per platform
    return frame


# text = cleaned message the model reads; key = letters only, to find copies.
def add_columns(frame):
    frame = frame.copy()
    frame["raw"] = frame["raw"].astype(str)
    frame["text"] = frame["raw"].map(normalize)
    frame["key"] = frame["raw"].map(dedup_key)
    return frame[frame["text"] != ""]


def drop_conflicts(frame):
    """Remove copies; drop a text entirely if its copies disagree on the label."""
    frame = add_columns(frame) if "key" not in frame else frame
    agreeing = frame.groupby("key")["label_name"].transform("nunique") == 1
    return frame[agreeing].drop_duplicates("key")


def remove_leaks(frame, reference):
    """Drop rows of `frame` that are copies or near-copies of rows in `reference`."""
    # First the exact copies.
    frame = frame[~frame["key"].isin(set(reference["key"]))]
    # Then near copies: compare groups of 3 to 5 characters with every known message.
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
    known = vectorizer.fit_transform(reference["text"])
    rows = vectorizer.transform(frame["text"])
    # How close is each row to its nearest known message? Done in blocks to save memory.
    closest = np.concatenate([
        (rows[i:i + 1000] @ known.T).max(axis=1).toarray().ravel()
        for i in range(0, rows.shape[0], 1000)])
    return frame[closest < NEAR_DUPLICATE]


def load_gaming():
    """Team-labelled game-chat messages, if the labelling has been done."""
    path = GAMING_DIR / "gold.csv"
    if not path.exists():
        return None
    data = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)
    data = data[data["label"].isin(LABELS)]
    if data.empty:
        return None
    return add_columns(_frame(data["message"], data["label"], "gaming", "gaming"))


# Load everything, remove leaks, write the CSV files.
def main() -> None:
    sources = {"osact": load_osact(), "egyptian": load_egyptian(),
               "lhsab": load_lhsab(), "thsab": load_thsab()}
    merged = {}
    for split in ("train", "dev", "test"):
        parts = [add_columns(s[split]) for s in sources.values()]
        merged[split] = pd.concat(parts, ignore_index=True)
    merged["external"] = add_columns(load_mpold()).drop_duplicates("key")

    # The test sets stay as published; train and dev give way to them.
    held_out = pd.concat([merged["test"], merged["external"]], ignore_index=True)
    # Remember the sizes, to report how many rows were removed.
    before = {name: len(merged[name]) for name in ("train", "dev")}
    merged["dev"] = remove_leaks(drop_conflicts(merged["dev"]), held_out)
    merged["train"] = remove_leaks(drop_conflicts(merged["train"]),
                                   pd.concat([held_out, merged["dev"]], ignore_index=True))
    gaming = load_gaming()
    if gaming is not None:
        merged["gaming"] = gaming

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    summary = {"removed_as_copies_or_conflicts":
               {name: before[name] - len(merged[name]) for name in before}}
    columns = ["text", "raw", "label", "label_name", "dialect", "source"]
    for name, frame in merged.items():
        # Labels as numbers for training: clean=0, offensive=1, hate=2.
        frame = frame.assign(label=frame["label_name"].map(LABEL2ID))
        frame[columns].to_csv(PROCESSED_DIR / f"{name}.csv", index=False,
                              encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
        table = pd.crosstab(frame["dialect"], frame["label_name"])
        summary[name] = {"total": len(frame),
                         "by_dialect": table.to_dict(orient="index")}
        print(f"\n{name}: {len(frame)} messages\n{table}")
    (PROCESSED_DIR / "summary.json").write_text(json.dumps(summary, indent=2),
                                                encoding="utf-8")
    print("\nremoved:", summary["removed_as_copies_or_conflicts"])


if __name__ == "__main__":
    main()
