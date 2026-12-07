import pandas as pd, numpy as np, os

BASE = os.environ.get("TAESAN_ROOT", "./data") + "/taesan_rebuttal"
OUT = os.path.join(BASE, "groupE_results")

full_df = pd.read_pickle(os.path.join(BASE, "full_meta.pkl"))
test_fb = pd.read_csv(os.path.join(BASE, "gradcam_fb_test.csv"))
cal_fb  = pd.read_csv(os.path.join(BASE, "gradcam_fb_calibration.csv"))
test = full_df[full_df.split=="test"].merge(test_fb, on="image_id", how="inner")
test["gt_top_label"] = test.apply(lambda r: r["top_pred_label"] if r[f"gt_{r['top_pred_label']}"]==1 else "WRONG", axis=1)
test["correct"] = (test["gt_top_label"]!="WRONG").astype(int)

q_F_low = cal_fb["F"].quantile(0.20); q_B_high = cal_fb["B"].quantile(0.80)

rng = np.random.default_rng(2)
test_shuf = test.copy()
test_shuf["F"] = rng.permutation(test_shuf["F"].values)
test_shuf["B"] = rng.permutation(test_shuf["B"].values)
cal_shuf = cal_fb.copy()
cal_shuf["F"] = rng.permutation(cal_shuf["F"].values)
cal_shuf["B"] = rng.permutation(cal_shuf["B"].values)

noise_scale_F = cal_fb["F"].std()
test_noise = test.copy()
test_noise["F"] = rng.normal(0, noise_scale_F, size=len(test))
cal_noise = cal_fb.copy()
cal_noise["F"] = rng.normal(0, noise_scale_F, size=len(cal_fb))

def taesan(df,a=0.7,b=0.5): return df["conf"]+a*df["F"]-b*df["B"]

rows = []
for c in [0.7,0.8]:
    # Confidence
    tau = np.quantile(cal_fb["conf"],1-c); acc = test["conf"]>=tau
    rows.append(dict(control="Confidence",target_cov=c,error=1-test.loc[acc,"correct"].mean(),
                      seme=((test["F"]<=q_F_low)|(test["B"]>=q_B_high))[acc].mean()))
    # TAESAN
    tau = np.quantile(taesan(cal_fb),1-c); acc = taesan(test)>=tau
    rows.append(dict(control="TAESAN",target_cov=c,error=1-test.loc[acc,"correct"].mean(),
                      seme=((test["F"]<=q_F_low)|(test["B"]>=q_B_high))[acc].mean()))
    # Shuffled
    tau = np.quantile(taesan(cal_shuf),1-c); acc = taesan(test_shuf)>=tau
    rows.append(dict(control="TAESAN-Shuffled",target_cov=c,error=1-test.loc[acc,"correct"].mean(),
                      seme=((test["F"]<=q_F_low)|(test["B"]>=q_B_high))[acc].mean()))
    # Noise
    tau = np.quantile(taesan(cal_noise),1-c); acc = taesan(test_noise)>=tau
    rows.append(dict(control="TAESAN-Noise",target_cov=c,error=1-test.loc[acc,"correct"].mean(),
                      seme=((test["F"]<=q_F_low)|(test["B"]>=q_B_high))[acc].mean()))

df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT,"exp28_final.csv"), index=False)
print(df.to_string(index=False))
