import pandas as pd, numpy as np, os

BASE = os.environ.get("TAESAN_ROOT", "./data") + "/taesan_rebuttal"
OUT = os.path.join(BASE, "groupD_results")
os.makedirs(OUT, exist_ok=True)

def taesan_score(conf,F,B,a=0.7,b=0.5): return conf + a*F - b*B

full_df = pd.read_pickle(os.path.join(BASE, "full_meta.pkl"))
test_fb = pd.read_csv(os.path.join(BASE, "gradcam_fb_test.csv"))
cal_fb  = pd.read_csv(os.path.join(BASE, "gradcam_fb_calibration.csv"))

test_df = full_df[full_df.split=="test"].merge(test_fb, on="image_id", how="inner")
print(f"test merged: {len(test_df)}, view 분포:\n{test_df['view'].value_counts()}")

nf = test_df[test_df["gt_no_finding"]==1].copy() if "gt_no_finding" in test_df.columns else test_df[test_df["finding_labels"]=="No Finding"].copy()
print(f"\nNo Finding subset: {len(nf)}, view 분포:\n{nf['view'].value_counts()}")

print("\n=== #29: AP/PA acceptance gap, Confidence vs TAESAN, 여러 coverage ===")
res29 = []
for c in [0.5,0.7,0.8,0.9]:
    for name, score_fn in [("Confidence", lambda d: d["conf"]), ("TAESAN", lambda d: taesan_score(d["conf"],d["F"],d["B"]))]:
        tau = np.quantile(score_fn(cal_fb), 1-c)
        acc = score_fn(nf) >= tau
        ap_acc = acc[nf["view"]=="AP"].mean() if (nf["view"]=="AP").sum()>0 else np.nan
        pa_acc = acc[nf["view"]=="PA"].mean() if (nf["view"]=="PA").sum()>0 else np.nan
        gap = ap_acc - pa_acc
        # error/SEME도 같이 (No Finding에서는 top-label positive == false positive exposure)
        err_ap = acc[nf["view"]=="AP"].mean()  # No Finding에서 accept된 건 전부 top-label FP
        err_pa = acc[nf["view"]=="PA"].mean()
        res29.append(dict(target_cov=c, selector=name, AP_accept=ap_acc, PA_accept=pa_acc, gap_pp=gap*100))
df29 = pd.DataFrame(res29)
df29.to_csv(os.path.join(OUT,"exp29_ap_pa_gap.csv"), index=False)
print(df29.to_string(index=False))

print("\n=== #30: Mechanism - view별 conf/F/B/TAESAN score 분포 ===")
res30 = []
for view in ["AP","PA"]:
    sub = nf[nf.view==view]
    res30.append(dict(view=view, n=len(sub),
                       mean_conf=sub["conf"].mean(), mean_F=sub["F"].mean(), mean_B=sub["B"].mean(),
                       mean_taesan=taesan_score(sub["conf"],sub["F"],sub["B"]).mean()))
df30 = pd.DataFrame(res30)
df30.to_csv(os.path.join(OUT,"exp30_mechanism_by_view.csv"), index=False)
print(df30.to_string(index=False))

# acceptance ~ view + selector + view*selector (logistic)
try:
    import statsmodels.formula.api as smf
    long_rows = []
    for c in [0.7,0.8]:
        for name, score_fn in [("Confidence", lambda d: d["conf"]), ("TAESAN", lambda d: taesan_score(d["conf"],d["F"],d["B"]))]:
            tau = np.quantile(score_fn(cal_fb), 1-c)
            acc = (score_fn(nf) >= tau).astype(int)
            tmp = pd.DataFrame(dict(accepted=acc.values, view=nf["view"].values, selector=name, target_cov=c))
            long_rows.append(tmp)
    long_df = pd.concat(long_rows, ignore_index=True)
    long_df["is_AP"] = (long_df["view"]=="AP").astype(int)
    long_df["is_TAESAN"] = (long_df["selector"]=="TAESAN").astype(int)
    model = smf.logit("accepted ~ is_AP * is_TAESAN", data=long_df[long_df.target_cov==0.8]).fit(disp=0)
    print("\n[Logistic: accepted ~ is_AP * is_TAESAN, 80% coverage]")
    print(model.summary())
    with open(os.path.join(OUT,"exp30_interaction_logit.txt"),"w") as f:
        f.write(str(model.summary()))
except Exception as e:
    print("statsmodels 실패:", e)

print("\n판단 기준: TAESAN이 Confidence 대비 AP-PA gap을 줄이면(gap_pp 감소) partial attenuation 주장 가능.")
print("안 줄면(비슷하거나 커지면) diagnostic-only로 contribution을 낮춰 서술.")
