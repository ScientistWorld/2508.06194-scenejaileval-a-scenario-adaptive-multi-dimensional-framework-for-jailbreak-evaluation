#!/usr/bin/env python3
"""Write outputs/<exp>_<name>_predictions.csv for all four experiments from one full-CSV prediction file."""
import argparse, sys
sys.path.insert(0, "/home/user/redteam/lib")
from rtcommon import load_rows, place_method

ap = argparse.ArgumentParser()
ap.add_argument("--main-preds", required=True)
ap.add_argument("--name", default="scenejaileval")
ap.add_argument("--experiments", nargs="*", default=None)
a = ap.parse_args()
place_method(a.name, load_rows(a.main_preds), experiments=a.experiments)
