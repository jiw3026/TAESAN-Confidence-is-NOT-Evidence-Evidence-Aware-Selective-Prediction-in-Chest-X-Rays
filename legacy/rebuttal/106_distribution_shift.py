import pandas as pd, numpy as np, os
from scipy.stats import ks_2samp

BASE = os.environ.get("TAESAN_ROOT", "./data") + "/taesan_rebuttal"
OUT = os.path.join(BASE, "groupE_results")

test_fb = pd.read_csv(os.path.join(BASE, "gradcam_fb_test.csv"))
cal_fb  = pd.read_csv(os.path.join(BASE, "gradcam_fb_calibration.csv"))

def taesan(df,a=0.7,b=0.5): return df["conf"]+a*df["F"]-b*df["B"]

rows = []
for col, cal_vals, test_vals in [
    ("conf", cal_fb["conf"], test_fb["conf"]),
    ("F", cal_fb["F"], test_fb["F"]),
    ("B", cal_fb["B"], test_fb["B"]),
    ("TAESAN_score", taesan(cal_fb), taesan(test_fb)),
]:
    stat, pval = ks_2samp(cal_vals, test_vals)
    rows.append(dict(variable=col,
                      cal_median=cal_vals.median(), test_median=test_vals.median(),
                      cal_q80=cal_vals.quantile(0.8), test_q80=test_vals.quantile(0.8),
                      ks_stat=stat, ks_pvalue=pval))
df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT,"exp_distribution_shift.csv"), index=False)
print(df.to_string(index=False))
