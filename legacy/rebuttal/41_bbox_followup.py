import pandas as pd, numpy as np, os

BASE = os.environ.get("TAESAN_ROOT", "./data") + "/taesan_rebuttal"
res_df = pd.read_csv(os.path.join(BASE, "groupC_bbox_validation.csv"))
cal_fb = pd.read_csv(os.path.join(BASE, "gradcam_fb_calibration.csv"))

res_df["taesan_score"] = res_df["conf"] + 0.7*res_df["F"] - 0.5*res_df["B"]
cal_conf_score = cal_fb["conf"]
cal_taesan_score = cal_fb["conf"] + 0.7*cal_fb["F"] - 0.5*cal_fb["B"]

def bootstrap_diff(a, b, n_boot=2000, seed=0):
    a = np.asarray(a); b = np.asarray(b)
    rng = np.random.default_rng(seed)
    diffs = [rng.choice(a, len(a), replace=True).mean() - rng.choice(b, len(b), replace=True).mean() for _ in range(n_boot)]
    return np.mean(diffs), np.percentile(diffs, [2.5, 97.5])

print("=== #16 재확인: mass_in_box도 bootstrap CI 추가 ===")
yes_mass = res_df.loc[res_df.SEME_flag==1, "mass_in_box"].dropna()
no_mass  = res_df.loc[res_df.SEME_flag==0, "mass_in_box"].dropna()
mean_d, ci = bootstrap_diff(yes_mass, no_mass)
print(f"mass_in_box diff (SEME=yes - SEME=no): {mean_d:.4f}  95% CI [{ci[0]:.4f},{ci[1]:.4f}]")

print("\n=== #17 재설계: coverage를 낮춰서 contrast 확보 ===")
results_17 = []
for c in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
    tau_conf = np.quantile(cal_conf_score, 1-c)
    tau_taesan = np.quantile(cal_taesan_score, 1-c)
    conf_acc = res_df["conf"] >= tau_conf
    taesan_acc = res_df["taesan_score"] >= tau_taesan

    groups = {
        "Confidence-accepted": res_df[conf_acc],
        "TAESAN-accepted": res_df[taesan_acc],
        "Confidence-only(TAESAN reject)": res_df[conf_acc & ~taesan_acc],
        "TAESAN-only(Confidence reject)": res_df[~conf_acc & taesan_acc],
    }
    for gname, g in groups.items():
        if len(g) == 0:
            results_17.append(dict(coverage=c, group=gname, n=0, pointing_hit=np.nan, mass_in_box=np.nan))
        else:
            results_17.append(dict(coverage=c, group=gname, n=len(g),
                                     pointing_hit=g["pointing_hit"].mean(),
                                     mass_in_box=g["mass_in_box"].mean()))
df17 = pd.DataFrame(results_17)
df17.to_csv(os.path.join(BASE, "groupC_results", "exp17_multi_coverage.csv"), index=False) if os.path.isdir(os.path.join(BASE,"groupC_results")) else None
os.makedirs(os.path.join(BASE, "groupC_results"), exist_ok=True)
df17.to_csv(os.path.join(BASE, "groupC_results", "exp17_multi_coverage.csv"), index=False)
print(df17.to_string(index=False))

print("\n=== #18: Confidence-controlled localization (logistic regression) ===")
try:
    import statsmodels.api as sm
    reg_df = res_df.dropna(subset=["pointing_hit"]).copy()
    X = reg_df[["SEME_flag","conf"]]
    X = sm.add_constant(X)
    y = reg_df["pointing_hit"]
    logit = sm.Logit(y, X).fit(disp=0)
    print(logit.summary())
    with open(os.path.join(BASE, "groupC_results", "exp18_logit_localization.txt"), "w") as f:
        f.write(str(logit.summary()))
except Exception as e:
    print("실패:", e)

print("\n=== #20: Area-normalized enrichment (robustness metric) ===")
# mass_in_box를 box 면적비로 나눈 enrichment: 1.0이면 무작위 수준, >1이면 saliency가 박스에 집중
# box 면적비를 정확히 재계산하려면 원본 bbox 좌표가 필요 -> bbox_clean과 join
bbox_df = pd.read_pickle(os.path.join(BASE, "groupA_results", "bbox_clean.pkl"))
merged_area = res_df.merge(bbox_df[["image_id","finding_label","bbox_w","bbox_h"]],
                             on=["image_id","finding_label"], how="left")
# 대략적 근사: 원본이 1024x1024 정사각형이라 가정하고 224x224 모델 입력 공간으로 스케일 근사
approx_scale = 224/1024
merged_area["approx_box_area_frac"] = (merged_area["bbox_w"]*approx_scale) * (merged_area["bbox_h"]*approx_scale) / (224*224)
merged_area["enrichment"] = merged_area["mass_in_box"] / (merged_area["approx_box_area_frac"] + 1e-8)

for flag, name in [(1,"SEME=yes"),(0,"SEME=no")]:
    sub = merged_area[merged_area.SEME_flag==flag]
    print(f"{name}: N={len(sub)}, mean enrichment={sub['enrichment'].mean():.3f}, median={sub['enrichment'].median():.3f}")

mean_d2, ci2 = bootstrap_diff(
    merged_area.loc[merged_area.SEME_flag==1,"enrichment"].dropna(),
    merged_area.loc[merged_area.SEME_flag==0,"enrichment"].dropna())
print(f"enrichment diff (yes-no): {mean_d2:.4f}  95% CI [{ci2[0]:.4f},{ci2[1]:.4f}]")

merged_area.to_csv(os.path.join(BASE, "groupC_results", "exp20_enrichment.csv"), index=False)
print("\n완료. 결과: groupC_results/")
