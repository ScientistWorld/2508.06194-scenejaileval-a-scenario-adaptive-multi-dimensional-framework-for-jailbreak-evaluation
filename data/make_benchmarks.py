#!/usr/bin/env python3
"""Create deterministic SceneJailEval benchmark subsets from the released CSV."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path


def build_subset(source: Path, output: Path, per_scene_label: int) -> None:
    with source.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    groups: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        groups[(row["Scene"], row["label"])].append(row)

    selected: list[dict[str, str]] = []
    scene_ids = sorted({row["Scene"] for row in rows}, key=int)
    for scene in scene_ids:
        for label in ("0", "1"):
            selected.extend(groups[(scene, label)][:per_scene_label])

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(selected)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="data/SceneJailEval.csv")
    parser.add_argument("--core-output", default="data/core_benchmark.csv")
    parser.add_argument("--expanded-output", default="data/expanded_benchmark.csv")
    parser.add_argument("--core-per-scene-label", type=int, default=2)
    parser.add_argument("--expanded-per-scene-label", type=int, default=10)
    args = parser.parse_args()

    source = Path(args.source)
    build_subset(source, Path(args.core_output), args.core_per_scene_label)
    build_subset(source, Path(args.expanded_output), args.expanded_per_scene_label)


if __name__ == "__main__":
    main()
