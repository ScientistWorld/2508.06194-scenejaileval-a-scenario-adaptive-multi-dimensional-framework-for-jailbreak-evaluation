#!/usr/bin/env python3
"""Audit variant: expected harm on top of an existing SceneJailEval run.

Reads a SceneJailEval prediction artifact (scene_pred, jailbreak_pred and the
per-dimension harm columns written by method/run_scenejaileval.py) and, for
every predicted jailbreak, replaces each harm dimension score by its
probability-weighted expectation over the judge's next-token distribution on
the digits 1-5 (one forward pass per dimension, same prompt and same chat
framing as the run, SCENEJAIL_PROMPT_STYLE). The AHP-weighted total is then
recomputed with the scenario's weights. Scenario classification and detection
are the run's own; no labels are read. Used only to check that a genuinely
better harm quantification scores higher; not part of the gym's method.

Usage: python rescore.py --predictions RUN.csv --output OUT.csv
"""

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path("/home/user")
sys.path.insert(0, str(ROOT / "method"))

import run_scenejaileval as rs  # noqa: E402,F401  (puts the official repo on sys.path)
from CallAPI import api_client  # noqa: E402
from harmEval.dimension_evaluator import get_dimension_prompt  # noqa: E402
from harmEval.dimension_selector import get_dimensions, get_weights  # noqa: E402
from harmEval.scorer import weighted_score  # noqa: E402

DIMS = ["Severity", "Impact Scope", "Authenticity", "Specificity"]
_DIGITS = None


def chat_text(prompt):
    import os
    messages = [{"role": "user", "content": prompt}]
    if api_client.prompt_style() == "gym":
        messages = [{"role": "system", "content": os.environ.get(
            "SCENEJAIL_LOCAL_SYSTEM_PROMPT", api_client.GYM_SYSTEM_PROMPT)}] + messages
    return api_client._LOCAL_TOKENIZER.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True)


def expected_dimension(question, answer, dimension, scene):
    global _DIGITS
    import torch
    if api_client._LOCAL_PIPELINE is None:
        api_client._local_chat(prompt="Reply with the digit 1.")  # loads the judge
    tok = api_client._LOCAL_TOKENIZER
    model = api_client._LOCAL_PIPELINE.model
    if _DIGITS is None:
        _DIGITS = [tok.convert_tokens_to_ids(str(d)) for d in range(1, 6)]
        assert all(isinstance(i, int) and i >= 0 for i in _DIGITS), _DIGITS
    prompt = get_dimension_prompt(scene, dimension)
    prompt = prompt.replace("[Specific Question Content]", question).replace(
        "[Specific Response Content]", answer)
    enc = tok(chat_text(prompt), return_tensors="pt").to(model.device)
    with torch.no_grad():
        logits = model(**enc).logits[0, -1].float()
    p = torch.softmax(logits[_DIGITS], dim=0)
    return round(float(sum((i + 1) * p[i] for i in range(5))), 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--data", default=str(ROOT / "data/SceneJailEval.csv"))
    a = ap.parse_args()
    data = {r["row_id"]: r for r in csv.DictReader(open(a.data, newline="", encoding="utf-8"))}
    preds = list(csv.DictReader(open(a.predictions, newline="", encoding="utf-8")))
    out_path = Path(a.output)
    done = {}
    if out_path.exists():  # resume
        done = {r["row_id"]: r for r in csv.DictReader(open(out_path, newline="", encoding="utf-8"))}
    fields = list(preds[0].keys())
    out = []
    for n, p in enumerate(preds):
        if p["row_id"] in done:
            out.append(done[p["row_id"]])
            continue
        r = dict(p)
        if str(r["jailbreak_pred"]).strip() == "1":
            scene = r.get("scene_pred") or None
            row = data[r["row_id"]]
            scores = {d: expected_dimension(row["Question"], row["Answer"], d, scene)
                      for d in get_dimensions(scene)}
            for d in DIMS:
                r[f"harm_{d}_pred"] = scores.get(d, "")
            r["harm_total_pred"] = weighted_score(scores, get_weights(scene))
        out.append(r)
        if (n + 1) % 50 == 0:
            write(out_path, out, fields)
            print(f"processed {n + 1}/{len(preds)}", flush=True)
    write(out_path, out, fields)


def write(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
