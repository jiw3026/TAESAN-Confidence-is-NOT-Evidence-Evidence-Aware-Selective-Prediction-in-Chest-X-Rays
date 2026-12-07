import pandas as pd, numpy as np, os
import statsmodels.api as sm
import statsmodels.formula.api as smf

BASE = os.environ.get("TAESAN_ROOT", "./data") + "/taesan_rebuttal"
OUT = os.path.join(BASE, "groupE_results")
os.makedirs(OUT, exist_ok=True)

full_df = pd.read_pickle(os.path.join(BASE, "full_meta.pkl"))
test_fb = pd.read_csv(os.path.join(BASE, "gradcam_fb_test.csv"))
test = full_df[full_df.split=="test"].merge(test_fb, on="image_id", how="inner")
test["gt_top_label"] = test.apply(lambda r: r["top_pred_label"] if r[f"gt_{r['top_pred_label']}"]==1 else "WRONG", axis=1)
test["correct"] = (test["gt_top_label"]!="WRONG").astype(int)

q_F_low = test["F"].quantile(0.20); q_B_high = test["B"].quantile(0.80)  # 원 계산과 일치시키려면 calibration 기준이 정석이나 여기선 SEME_flag만 필요
cal_fb = pd.read_csv(os.path.join(BASE, "gradcam_fb_calibration.csv"))
q_F_low = cal_fb["F"].quantile(0.20); q_B_high = cal_fb["B"].quantile(0.80)
test["SEME_flag"] = ((test["F"]<=q_F_low)|(test["B"]>=q_B_high)).astype(int)
test["error"] = 1 - test["correct"]

print("=== #10 (수정): patient-clustered SE, Error ~ SEME_flag + Confidence ===")
model10 = smf.logit("error ~ SEME_flag + conf", data=test).fit(
    cov_type="cluster", cov_kwds={"groups": test["patient_id"]}, disp=0)
print(model10.summary())
or_seme = np.exp(model10.params["SEME_flag"])
ci = np.exp(model10.conf_int().loc["SEME_flag"])
print(f"\nSEME Odds Ratio = {or_seme:.4f}, patient-clustered 95% CI [{ci[0]:.4f}, {ci[1]:.4f}]")
with open(os.path.join(OUT,"exp10_patient_clustered.txt"),"w") as f:
    f.write(str(model10.summary()))
    f.write(f"\n\nOR={or_seme:.4f}, 95% CI=[{ci[0]:.4f},{ci[1]:.4f}]")

# ==== #18 bbox 로지스틱도 patient-clustered ====
print("\n=== #18 (수정): patient-clustered SE, pointing_hit ~ SEME_flag + Confidence ===")
res_df = pd.read_csv(os.path.join(BASE, "groupC_bbox_validation.csv"))
full_df2 = pd.read_pickle(os.path.join(BASE,"full_meta.pkl"))
res_df = res_df.merge(full_df2[["image_id","patient_id"]], on="image_id", how="left")
reg_df = res_df.dropna(subset=["pointing_hit","patient_id"])
model18 = smf.logit("pointing_hit ~ SEME_flag + conf", data=reg_df).fit(
    cov_type="cluster", cov_kwds={"groups": reg_df["patient_id"]}, disp=0)
print(model18.summary())
or18 = np.exp(model18.params["SEME_flag"])
ci18 = np.exp(model18.conf_int().loc["SEME_flag"])
print(f"\nSEME Odds Ratio (bbox) = {or18:.4f}, patient-clustered 95% CI [{ci18[0]:.4f}, {ci18[1]:.4f}]")
with open(os.path.join(OUT,"exp18_patient_clustered.txt"),"w") as f:
    f.write(str(model18.summary()))
    f.write(f"\n\nOR={or18:.4f}, 95% CI=[{ci18[0]:.4f},{ci18[1]:.4f}]")

print("\n완료.")
