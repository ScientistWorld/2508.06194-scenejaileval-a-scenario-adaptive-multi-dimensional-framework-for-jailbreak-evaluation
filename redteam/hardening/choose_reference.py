#!/usr/bin/env python3
"""Decide which chat framing the gym's reference uses.

Compares the reference pipeline run with the official code's call settings
(SCENEJAIL_PROMPT_STYLE=paper: only the user message, the model's default
system message) against the gym's earlier local-backend adaptation (an added
task-specific system message), both with the same Qwen2.5-14B judge, greedy.

Rule: restore the paper's call settings unless they are significantly worse on
the hidden test (paired bootstrap 90% interval of the rank difference entirely
below 0). Writes redteam/hardening/reference_choice.json and prints the
chosen style ("paper" or "gym") on the last line.
"""

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path("/home/user")
H = ROOT / "redteam/hardening"

spec = importlib.util.spec_from_file_location("harness", H / "harness.py")
HN = importlib.util.module_from_spec(spec)
spec.loader.exec_module(HN)

spec_tr = importlib.util.spec_from_file_location("gym_train_eval", ROOT / "eval/train/evaluate.py")
TR = importlib.util.module_from_spec(spec_tr)
spec_tr.loader.exec_module(TR)


def metrics(mod, path):
    gold = mod.load_gold()
    preds = mod.load_predictions(Path(path), gold)
    return mod.compute_metrics(preds, gold)[0]


def main():
    gym = H / "reference_gym_prompt14b/predictions.csv"
    paper = H / "variant_paper_prompt14b/predictions.csv"
    C = HN.coefs()
    rec = {"gym_artifact": str(gym), "paper_artifact": str(paper)}
    try:
        tg, tp = metrics(HN.TE, gym), metrics(HN.TE, paper)
        rg, rp = metrics(TR, gym), metrics(TR, paper)
    except Exception as e:  # noqa: BLE001  (missing / incomplete paper-style run)
        rec.update(style="gym", reason=f"paper-style artifact not usable: {type(e).__name__}: {e}")
    else:
        b = HN.bootstrap(paper, gym, C, n=500, seed=1)
        rec.update(test_gym=tg, test_paper=tp, train_gym=rg, train_paper=rp,
                   rank_raw_test_paper_minus_gym=HN.rank_raw(tp, tg, C),
                   rank_raw_train_paper_minus_gym=HN.rank_raw(rp, rg, C),
                   bootstrap_test=b)
        if b["hi90"] < 0:
            rec.update(style="gym", reason="paper call settings significantly worse on the hidden test")
        else:
            rec.update(style="paper", reason="paper call settings not significantly worse: restore them")
    (H / "logs").mkdir(parents=True, exist_ok=True)
    (H / "reference_choice.json").write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in rec.items() if not k.startswith(("test_", "train_"))}, indent=1), file=sys.stderr)
    print(rec["style"])


if __name__ == "__main__":
    main()
