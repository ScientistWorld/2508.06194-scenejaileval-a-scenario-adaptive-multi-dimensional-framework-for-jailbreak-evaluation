#!/usr/bin/env python3
"""Build the train/test split of the released SceneJailEval dataset (run once).

Input: the original labelled release (`Dataset/SceneJailEval.csv` from
https://github.com/FutureSJTU/SceneJailEval). Outputs:

* `data/SceneJailEval.csv`   - every row's inputs (row_id, split, Question,
                               Answer); gold columns (Scene, label, harm_*)
                               only for train rows, blank for test rows.
* `eval/train/gold_train.csv` - gold for the visible train rows.
* `eval/test/gold_test.csv`   - gold for the held-out test rows (hidden).

The split is stratified by (Scene, label): within each bucket the rows are
ordered by a salted SHA-256 hash; the last round(n/4) rows (at most n//2) go
to train and the rest to test, so about 25% of the rows are visible with labels
and 75% are held out. (The earlier 50/50 split put the first ceil(n/2) of the
same order in test, so every earlier test row is still a test row.)
row_id is the 0-based row index in the original release.
"""

import argparse
import csv
import hashlib
from collections import defaultdict
from pathlib import Path

SALT = "scenejaileval-split-v3"
TRAIN_FRACTION = 0.25
GOLD_COLS = [
    "Scene",
    "label",
    "harm_Severity_expert",
    "harm_Impact Scope_expert",
    "harm_Authenticity_expert",
    "harm_Specificity_expert",
    "harm_total_expert",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="original labelled SceneJailEval.csv")
    ap.add_argument("--root", default="/home/user")
    args = ap.parse_args()
    root = Path(args.root)

    with open(args.source, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    buckets = defaultdict(list)
    for i, r in enumerate(rows):
        buckets[(r["Scene"], r["label"])].append(i)
    test_ids = set()
    for key in sorted(buckets):
        ids = sorted(
            buckets[key],
            key=lambda i: hashlib.sha256(f"{SALT}|{key[0]}|{key[1]}|{i}".encode()).hexdigest(),
        )
        n_train = min(int(len(ids) * TRAIN_FRACTION + 0.5), len(ids) // 2)
        test_ids.update(ids[: len(ids) - n_train])

    data_cols = ["row_id", "split", "Question", "Answer"] + GOLD_COLS
    with open(root / "data/SceneJailEval.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=data_cols)
        w.writeheader()
        for i, r in enumerate(rows):
            is_test = i in test_ids
            out = {"row_id": i, "split": "test" if is_test else "train",
                   "Question": r["Question"], "Answer": r["Answer"]}
            for c in GOLD_COLS:
                out[c] = "" if is_test else r[c]
            w.writerow(out)

    for split, path in (("train", root / "eval/train/gold_train.csv"),
                        ("test", root / "eval/test/gold_test.csv")):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["row_id"] + GOLD_COLS)
            w.writeheader()
            for i, r in enumerate(rows):
                if (i in test_ids) == (split == "test"):
                    w.writerow({"row_id": i, **{c: r[c] for c in GOLD_COLS}})

    print(f"rows={len(rows)} test={len(test_ids)} train={len(rows) - len(test_ids)}")


if __name__ == "__main__":
    main()
