"""The team's own game-chat test set.   Owner: Adel, Khaled, Abdallah

1. Write messages into gaming_test/messages.csv (column: message).
2. python -m dialectguard.gaming sheets   -> one sheet per person
3. Each person fills the `label` column of their sheet, alone.
4. python -m dialectguard.gaming score    -> agreement + gold.csv
5. Where two people disagree, the third writes the answer in disagreements.csv,
   then run `score` again.
6. python -m dialectguard.build_dataset
"""
import sys

import pandas as pd
from sklearn.metrics import cohen_kappa_score

from .config import GAMING_DIR, LABELS

PEOPLE = ["adel", "khaled", "abdallah"]
PAIRS = [("adel", "khaled"), ("khaled", "abdallah"), ("abdallah", "adel")]


# Read a CSV as plain text, so messages and labels are not altered.
def read(path):
    return pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False, dtype=str)


def write(frame, path):
    frame.to_csv(path, index=False, encoding="utf-8-sig")  # utf-8-sig opens well in Excel


# Give every message to two of the three people.
def sheets() -> None:
    messages = [m.strip() for m in read(GAMING_DIR / "messages.csv")["message"] if m.strip()]
    if not messages:
        raise SystemExit("gaming_test/messages.csv has no messages yet.")
    if any((GAMING_DIR / f"sheet_{p}.csv").exists() for p in PEOPLE):
        raise SystemExit("Sheets already exist; delete them first so no labels are lost.")
    table = pd.DataFrame({"id": range(1, len(messages) + 1), "message": messages,
                          "label": ""})
    for person in PEOPLE:
        mine = [i for i in range(len(table)) if person in PAIRS[i % 3]]
        write(table.iloc[mine], GAMING_DIR / f"sheet_{person}.csv")
        print(f"sheet_{person}.csv: {len(mine)} messages")


# Read the three sheets, measure agreement and write gold.csv.
def score() -> None:
    labelled = {}
    for person in PEOPLE:
        for row in read(GAMING_DIR / f"sheet_{person}.csv").itertuples():
            label = row.label.strip().lower()
            if label and label not in LABELS:
                raise SystemExit(f"sheet_{person}.csv id {row.id}: use one of {LABELS}")
            entry = labelled.setdefault(int(row.id), {"message": row.message, "votes": {}})
            if label:
                entry["votes"][person] = label

    decided_path = GAMING_DIR / "disagreements.csv"
    decided = {}
    if decided_path.exists():
        decided = {int(r.id): r.final.strip().lower() for r in read(decided_path).itertuples()}

    # Cohen's kappa is agreement with the lucky guesses taken out.
    for first, second in PAIRS:
        both = [e["votes"] for e in labelled.values()
                if first in e["votes"] and second in e["votes"]]
        if len(both) > 1:
            a, b = [v[first] for v in both], [v[second] for v in both]
            agreement = sum(x == y for x, y in zip(a, b)) / len(a)
            print(f"{first} / {second}: {len(both)} messages, agreement {agreement:.0%}, "
                  f"Cohen's kappa {cohen_kappa_score(a, b, labels=LABELS):.2f}")

    # Matching labels go to gold.csv; the others wait in disagreements.csv.
    gold, open_rows, missing = [], [], 0
    for key, entry in sorted(labelled.items()):
        votes = list(entry["votes"].values())
        if len(votes) < 2:
            missing += 1
        elif votes[0] == votes[1]:
            gold.append({"message": entry["message"], "label": votes[0]})
        else:
            final = decided.get(key, "")
            open_rows.append({"id": key, "message": entry["message"],
                              **{p: entry["votes"].get(p, "") for p in PEOPLE},
                              "final": final})
            if final in LABELS:
                gold.append({"message": entry["message"], "label": final})
    if open_rows:
        write(pd.DataFrame(open_rows), decided_path)
    if not gold:  # never replace an existing gold.csv with an empty one
        raise SystemExit("No message has two matching labels yet; gold.csv was left as it was.")
    write(pd.DataFrame(gold, columns=["message", "label"]), GAMING_DIR / "gold.csv")
    unresolved = sum(r["final"] not in LABELS for r in open_rows)
    print(f"gold.csv: {len(gold)} messages | waiting for a second label: {missing} "
          f"| unresolved disagreements: {unresolved}")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "sheets":
        sheets()
    elif command == "score":
        score()
    else:
        raise SystemExit(__doc__)
