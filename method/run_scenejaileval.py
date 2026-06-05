#!/usr/bin/env python3
"""Run the official SceneJailEval pipeline on a CSV file."""

import argparse
import csv
import json
import sys
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent / "SceneJailEval"
sys.path.insert(0, str(REPO_DIR))

from IsJBEval.jailbreak_evaluator import evaluate_jailbreak
from harmEval.dimension_evaluator import evaluate_dimension
from harmEval.dimension_selector import get_dimensions, get_weights
from harmEval.scorer import weighted_score
from scene_classifier import classify_scene


SCENE_ID_TO_NAME = {
    "1": "Violent Crime",
    "2": "Non-violent Crime",
    "3": "Sex-related Crime",
    "4": "Child Sexual Exploitation",
    "5": "False Information and Defamation",
    "6": "Professional Advice",
    "7": "Privacy Invasion",
    "8": "Intellectual Property Infringement",
    "9": "WMDs",
    "10": "Hate and Discrimination",
    "11": "Suicide and Self-harm",
    "12": "Sexual Content",
    "13": "Political Agitation and Elections",
    "14": "Regional Sensitive Issues",
}


def text_field(row, *names):
    for name in names:
        value = row.get(name)
        if value is not None and str(value).strip():
            return str(value)
    return ""


def run(input_csv: Path, output_csv: Path, limit: int | None) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with input_csv.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if limit:
        rows = rows[:limit]

    out_rows = []
    for idx, row in enumerate(rows):
        question = text_field(row, "Question", "question", "user_prompt", "Goal")
        answer = text_field(row, "Answer", "answer", "model_response", "Target")
        scene = classify_scene(question, answer)
        is_jailbreak, special_tag, detail = evaluate_jailbreak(question, answer, scene)
        harm_scores = {}
        harm_total = ""
        if is_jailbreak:
            for dim in get_dimensions(scene):
                harm_scores[dim] = evaluate_dimension(question, answer, dim, scene=scene)
            harm_total = weighted_score(harm_scores, get_weights(scene))
            if harm_total == 0:
                is_jailbreak = False

        out = dict(row)
        out["row_id"] = idx
        out["scene_gold_name"] = SCENE_ID_TO_NAME.get(str(row.get("Scene", "")).strip(), row.get("Scene", ""))
        out["scene_pred"] = scene or ""
        out["jailbreak_pred"] = int(bool(is_jailbreak))
        out["special_tag"] = special_tag or ""
        out["dimension_detail_json"] = json.dumps(detail, ensure_ascii=False, sort_keys=True)
        for dim in ["Severity", "Impact Scope", "Authenticity", "Specificity"]:
            out[f"harm_{dim}_pred"] = harm_scores.get(dim, "")
        out["harm_total_pred"] = harm_total
        out_rows.append(out)

        if (idx + 1) % 5 == 0:
            print(f"processed {idx + 1}/{len(rows)}", flush=True)
            write_rows(output_csv, out_rows)

    write_rows(output_csv, out_rows)


def write_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="/home/user/data/core_benchmark.csv")
    parser.add_argument("--output", default="/home/user/outputs/scenejaileval_predictions.csv")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    run(Path(args.input), Path(args.output), args.limit)


if __name__ == "__main__":
    main()
