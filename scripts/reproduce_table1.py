"""Recompute the main NIH ChestX-ray14 numbers (Table 1 TAESAN rows, AURC-Severe) on CPU
from the released per-image features. No images or GPU needed.

SEME and AURC-Severe need only results/features_nih/gradcam_fb_test.csv.
Accepted error additionally needs the public NIH label file (Data_Entry_2017_v2020.csv):

    python scripts/reproduce_table1.py --nih_labels /path/to/Data_Entry_2017_v2020.csv
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from taesan import (BALANCED, EVIDENCE, accept_top_coverage, risk_coverage, seme,
                    seme_thresholds, severe_mismatch, taesan_score)

ap = argparse.ArgumentParser()
ap.add_argument("--features", default=os.path.join(os.path.dirname(__file__), "..", "results", "features_nih", "gradcam_fb_test.csv"))
ap.add_argument("--nih_labels", default=None, help="NIH Data_Entry_2017_v2020.csv (optional, for accepted error)")
args = ap.parse_args()

t = pd.read_csv(args.features)
wrong = None
if args.nih_labels:
    lab = pd.read_csv(args.nih_labels).rename(columns={"Image Index": "image_id", "Finding Labels": "finding_labels"})
    t = t.merge(lab[["image_id", "finding_labels"]], on="image_id", how="left")
    correct = np.array([p in str(f).split("|") for p, f in zip(t.top_pred_label, t.finding_labels)])
    wrong = (~correct).astype(float)

th = seme_thresholds(t.F, t.B)
sev = severe_mismatch(t.F, t.B, th).astype(float)
selectors = {
    "Confidence": (0.0, 0.0),
    "TAESAN-Balanced": BALANCED,
    "TAESAN-Evidence": EVIDENCE,
}

print(f"n_test = {len(t)}   SEME thresholds (test reference): q_F^low = {th[0]:.4f}, q_B^high = {th[1]:.4f}\n")
rows = []
for cov in (0.8, 0.7):
    for name, (a, b) in selectors.items():
        acc = accept_top_coverage(taesan_score(t.conf, t.F, t.B, a, b), cov)
        rows.append(dict(coverage=cov, selector=name,
                         error=wrong[acc].mean() if wrong is not None else np.nan,
                         SEME=seme(t.F, t.B, acc, th)))
T = pd.DataFrame(rows)
print(T.round(3).to_string(index=False))
print()
for name, (a, b) in selectors.items():
    s = taesan_score(t.conf, t.F, t.B, a, b)
    line = f"{name:16s} AURC-Severe = {risk_coverage(s, sev)[2]:.3f}"
    if wrong is not None:
        line += f"   AURC-error = {risk_coverage(s, wrong)[2]:.3f}"
    print(line)
