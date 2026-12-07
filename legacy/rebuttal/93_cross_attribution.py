import pandas as pd, numpy as np, os

BASE = os.environ.get("TAESAN_ROOT", "./data") + "/taesan_rebuttal"
OUT = os.path.join(BASE, "groupD_results")
os.makedirs(OUT, exist_ok=True)

full_df = pd.read_pickle(os.path.join(BASE, "full_meta.pkl"))
gc_test = pd.read_csv(os.path.join(BASE,"gradcam_fb_test.csv"))
gc_cal  = pd.read_csv(os.path.join(BASE,"gradcam_fb_calibration.csv"))
hr_test = pd.read_csv(os.path.join(BASE,"hirescam_fb_test_sub5000.csv"))
hr_cal  = pd.read_csv(os.path.join(BASE,"hirescam_fb_cal_sub3000.csv"))

# 동일 image_id 교집합만 사용 (matched subset)
test_common = set(hr_test["image_id"]) & set(gc_test["image_id"])
cal_common  = set(hr_cal["image_id"]) & set(gc_cal["image_id"])
print(f"Matched test: {len(test_common)}, cal: {len(cal_common)}")

gt_cols = [c for c in full_df.columns if c.startswith("gt_")]
meta = full_df[["image_id"]+gt_cols]

def prep(df, common):
    d = df[df.image_id.isin(common)].merge(meta, on="image_id", how="left")
    d["correct"] = d.apply(lambda r: int(r.get(f"gt_{r['top_pred_label']}",0)==1), axis=1)
    return d.sort_values("image_id").reset_index(drop=True)

gc_test_m = prep(gc_test, test_common); gc_cal_m = prep(gc_cal, cal_common)
hr_test_m = prep(hr_test, test_common); hr_cal_m = prep(hr_cal, cal_common)
assert (gc_test_m.image_id.values == hr_test_m.image_id.values).all(), "정렬 불일치"

def taesan_score(conf,F,B,a=0.7,b=0.5): return conf + a*F - b*B

print("\n=== Same-subset Grad-CAM vs HiResCAM 직접 비교 ===")
res_direct = []
for attr_name, test_m, cal_m in [("Grad-CAM", gc_test_m, gc_cal_m), ("HiResCAM", hr_test_m, hr_cal_m)]:
    qF, qB = np.quantile(cal_m["F"],0.20), np.quantile(cal_m["B"],0.80)
    for name, score_fn in [("Confidence", lambda d: d["conf"]), ("TAESAN", lambda d: taesan_score(d["conf"],d["F"],d["B"]))]:
        for c in [0.7,0.8]:
            tau = np.quantile(score_fn(cal_m), 1-c)
            acc = score_fn(test_m) >= tau
            err = 1-test_m.loc[acc,"correct"].mean()
            mismatch = ((test_m["F"]<=qF)|(test_m["B"]>=qB))
            seme = mismatch[acc].mean()
            res_direct.append(dict(attribution=attr_name, selector=name, target_cov=c,
                                     actual_cov=acc.mean(), error=err, seme=seme, n=int(acc.sum())))
df_direct = pd.DataFrame(res_direct)
df_direct.to_csv(os.path.join(OUT,"exp_samesubset_gradcam_vs_hirescam.csv"), index=False)
print(df_direct.to_string(index=False))

print("\n=== Cross-attribution: 선택 attribution ≠ 평가 attribution ===")
res_cross = []
qF_gc, qB_gc = np.quantile(gc_cal_m["F"],0.20), np.quantile(gc_cal_m["B"],0.80)
qF_hr, qB_hr = np.quantile(hr_cal_m["F"],0.20), np.quantile(hr_cal_m["B"],0.80)

for sel_name, sel_cal, sel_test in [("Selected-by-GradCAM", gc_cal_m, gc_test_m), ("Selected-by-HiResCAM", hr_cal_m, hr_test_m)]:
    tau = np.quantile(taesan_score(sel_cal["conf"],sel_cal["F"],sel_cal["B"]), 0.2)  # 80% cov
    acc = taesan_score(sel_test["conf"],sel_test["F"],sel_test["B"]) >= tau
    for eval_name, eval_test, qF, qB in [("Eval-by-GradCAM", gc_test_m, qF_gc, qB_gc), ("Eval-by-HiResCAM", hr_test_m, qF_hr, qB_hr)]:
        mismatch = ((eval_test["F"]<=qF)|(eval_test["B"]>=qB))
        seme = mismatch[acc].mean()
        err = 1 - sel_test.loc[acc,"correct"].mean()
        res_cross.append(dict(selection_attr=sel_name, eval_attr=eval_name, n_accepted=int(acc.sum()), error=err, seme=seme))
df_cross = pd.DataFrame(res_cross)
df_cross.to_csv(os.path.join(OUT,"exp23_cross_attribution.csv"), index=False)
print(df_cross.to_string(index=False))

print(f"\n완료. 결과: {OUT}/exp_samesubset_gradcam_vs_hirescam.csv, exp23_cross_attribution.csv")
