import pandas as pd, numpy as np, os

BASE = os.environ.get("TAESAN_ROOT", "./data") + "/taesan_rebuttal"
OUT = os.path.join(BASE, "groupD_results")
os.makedirs(OUT, exist_ok=True)

CLASSES = ["Atelectasis","Cardiomegaly","Consolidation","Edema","Effusion",
           "Emphysema","Fibrosis","Hernia","Infiltration","Mass","Nodule",
           "Pleural_Thickening","Pneumonia","Pneumothorax"]

def taesan_score(conf, F, B, alpha=0.7, beta=0.5):
    return conf + alpha*F - beta*B

# ===================== #34/#35 MIMIC 확장 평가 =====================
print("="*60)
print("#34/#35: MIMIC 확장 평가 (zero-shot + internal calibration)")
print("="*60)

mimic = pd.read_csv(os.path.join(BASE, "mimic_extended_fb.csv"))
print(f"전체: {len(mimic)}장, view 분포:\n{mimic['view'].value_counts()}")

full_df = pd.read_pickle(os.path.join(BASE, "full_meta.pkl"))
nih_cal = pd.read_csv(os.path.join(BASE, "gradcam_fb_calibration.csv"))

SHARED = ["Atelectasis","Cardiomegaly","Consolidation","Edema","Effusion","Pneumonia","Pneumothorax"]
def correct_flag(row):
    return int(row.get(f"gt_{row['top_pred_label']}", 0) == 1) if row["top_pred_label"] in SHARED else np.nan
mimic["correct"] = mimic.apply(correct_flag, axis=1)
mimic_eval = mimic.dropna(subset=["correct"]).copy()
print(f"\nSHARED class 예측만 남긴 eligible: {len(mimic_eval)}")

# #34: zero-shot (NIH calibration 그대로 고정)
q_F_low_nih = np.quantile(nih_cal["F"], 0.20)
q_B_high_nih = np.quantile(nih_cal["B"], 0.80)
res34 = []
for c in [0.7, 0.8]:
    for name, alpha, beta in [("Confidence",0,0), ("TAESAN-Balanced",0.7,0.5)]:
        if name=="Confidence":
            tau = np.quantile(nih_cal["conf"], 1-c)
            score = mimic_eval["conf"]
        else:
            tau = np.quantile(taesan_score(nih_cal["conf"],nih_cal["F"],nih_cal["B"],alpha,beta), 1-c)
            score = taesan_score(mimic_eval["conf"],mimic_eval["F"],mimic_eval["B"],alpha,beta)
        accepted = score >= tau
        if accepted.sum()==0: continue
        err = 1 - mimic_eval.loc[accepted,"correct"].mean()
        mismatch = ((mimic_eval["F"]<=q_F_low_nih)|(mimic_eval["B"]>=q_B_high_nih))
        seme = mismatch[accepted].mean()
        res34.append(dict(protocol="zero-shot(NIH-cal-fixed)", target_cov=c, selector=name,
                           actual_cov=accepted.mean(), error=err, seme=seme, n=int(accepted.sum())))
df34 = pd.DataFrame(res34)
df34.to_csv(os.path.join(OUT,"exp34_mimic_zeroshot.csv"), index=False)
print("\n#34 Zero-shot:\n", df34)

# #35: MIMIC 내부 calibration/test 분리 (patient-disjoint 근사: dicom별로 랜덤 분리, subject_id 있으면 그 기준)
rng = np.random.default_rng(0)
ids = mimic_eval["dicom_id"].values.copy()
rng.shuffle(ids)
n_cal = int(len(ids)*0.4)
mimic_cal_ids = set(ids[:n_cal])
m_cal = mimic_eval[mimic_eval.dicom_id.isin(mimic_cal_ids)]
m_test = mimic_eval[~mimic_eval.dicom_id.isin(mimic_cal_ids)]
print(f"\nMIMIC internal cal={len(m_cal)}, test={len(m_test)}")

q_F_low_m = np.quantile(m_cal["F"], 0.20)
q_B_high_m = np.quantile(m_cal["B"], 0.80)
res35 = []
for c in [0.7,0.8]:
    for name, alpha, beta in [("Confidence",0,0), ("TAESAN-Balanced",0.7,0.5)]:
        if name=="Confidence":
            tau = np.quantile(m_cal["conf"], 1-c)
            score = m_test["conf"]
        else:
            tau = np.quantile(taesan_score(m_cal["conf"],m_cal["F"],m_cal["B"],alpha,beta), 1-c)
            score = taesan_score(m_test["conf"],m_test["F"],m_test["B"],alpha,beta)
        accepted = score >= tau
        if accepted.sum()==0: continue
        err = 1 - m_test.loc[accepted,"correct"].mean()
        mismatch = ((m_test["F"]<=q_F_low_m)|(m_test["B"]>=q_B_high_m))
        seme = mismatch[accepted].mean()
        res35.append(dict(protocol="MIMIC-internal-calibration", target_cov=c, selector=name,
                           actual_cov=accepted.mean(), error=err, seme=seme, n=int(accepted.sum())))
df35 = pd.DataFrame(res35)
df35.to_csv(os.path.join(OUT,"exp35_mimic_internal_cal.csv"), index=False)
print("\n#35 MIMIC internal calibration:\n", df35)

# ===================== #21 HiResCAM Full Replication =====================
print("\n"+"="*60)
print("#21: HiResCAM replication")
print("="*60)
hires_test = pd.read_csv(os.path.join(BASE, "hirescam_fb_test_sub5000.csv"))
hires_cal  = pd.read_csv(os.path.join(BASE, "hirescam_fb_cal_sub3000.csv"))

hires_test_m = hires_test.merge(full_df[["image_id"]+[f"gt_{c}" for c in CLASSES]], on="image_id", how="left")
hires_test_m["correct"] = hires_test_m.apply(lambda r: int(r.get(f"gt_{r['top_pred_label']}",0)==1), axis=1)

q_F_low_h = np.quantile(hires_cal["F"], 0.20)
q_B_high_h = np.quantile(hires_cal["B"], 0.80)
res21 = []
for c in [0.7,0.8]:
    for name, alpha, beta in [("Confidence",0,0), ("TAESAN-Balanced(HiResCAM,fixed-ab)",0.7,0.5)]:
        if name=="Confidence":
            tau = np.quantile(hires_cal["conf"], 1-c)
            score = hires_test_m["conf"]
        else:
            tau = np.quantile(taesan_score(hires_cal["conf"],hires_cal["F"],hires_cal["B"],alpha,beta), 1-c)
            score = taesan_score(hires_test_m["conf"],hires_test_m["F"],hires_test_m["B"],alpha,beta)
        accepted = score >= tau
        err = 1 - hires_test_m.loc[accepted,"correct"].mean()
        mismatch = ((hires_test_m["F"]<=q_F_low_h)|(hires_test_m["B"]>=q_B_high_h))
        seme = mismatch[accepted].mean()
        res21.append(dict(attribution="HiResCAM", target_cov=c, selector=name, error=err, seme=seme))
df21 = pd.DataFrame(res21)
df21.to_csv(os.path.join(OUT,"exp21_hirescam.csv"), index=False)
print(df21)

# Grad-CAM vs HiResCAM F/B 상관관계 (같은 서브샘플로 비교하려면 image_id 교집합 필요)
gradcam_test = pd.read_csv(os.path.join(BASE, "gradcam_fb_test.csv"))
common = hires_test.merge(gradcam_test, on="image_id", suffixes=("_hires","_gradcam"))
if len(common) > 10:
    corr_F = common["F_hires"].corr(common["F_gradcam"], method="spearman")
    corr_B = common["B_hires"].corr(common["B_gradcam"], method="spearman")
    print(f"\nGrad-CAM vs HiResCAM Spearman corr: F={corr_F:.3f}, B={corr_B:.3f} (N={len(common)})")
    with open(os.path.join(OUT,"exp22_attribution_correlation.txt"),"w") as f:
        f.write(f"Spearman F: {corr_F:.4f}\nSpearman B: {corr_B:.4f}\nN={len(common)}\n")

# ===================== #24/#25 Border/Deletion Robustness =====================
print("\n"+"="*60)
print("#24/#25: Border width & deletion ratio robustness")
print("="*60)
bd = pd.read_csv(os.path.join(BASE, "border_deletion_robustness_raw.csv"))
bd_m = bd.merge(full_df[["image_id"]+[f"gt_{c}" for c in CLASSES]], on="image_id", how="left")
bd_m["correct"] = bd_m.apply(lambda r: int(r.get(f"gt_{r['top_pred_label']}",0)==1), axis=1)

# calibration에서 F(원본 15% border, 10% deletion) 기준 그대로 사용 (동일 서브샘플 아니므로 test 자체 20% quantile로 근사)
res24 = []
F_col_default = "F_del10"  # 원 논문 기본값
for w in [5,10,15,20,25]:
    B_col = f"B_w{w}"
    q_B = np.quantile(bd_m[B_col], 0.80)
    q_F = np.quantile(bd_m[F_col_default], 0.20)
    score = bd_m["conf"] + 0.7*bd_m[F_col_default] - 0.5*bd_m[B_col]
    tau = np.quantile(score, 0.2)  # 80% coverage 근사 (같은 population 기준)
    accepted = score >= tau
    err = 1 - bd_m.loc[accepted,"correct"].mean()
    mismatch = ((bd_m[F_col_default]<=q_F)|(bd_m[B_col]>=q_B))
    seme = mismatch[accepted].mean()
    res24.append(dict(border_width_pct=w, error=err, seme=seme))
df24 = pd.DataFrame(res24)
df24.to_csv(os.path.join(OUT,"exp24_border_width_robustness.csv"), index=False)
print("\n#24 Border width robustness (fixed alpha=0.7,beta=0.5, 80% cov approx):\n", df24)

res25 = []
B_col_default = "B_w15"
for d in [5,10,15,20,30]:
    F_col = f"F_del{d}"
    q_F = np.quantile(bd_m[F_col], 0.20)
    q_B = np.quantile(bd_m[B_col_default], 0.80)
    score = bd_m["conf"] + 0.7*bd_m[F_col] - 0.5*bd_m[B_col_default]
    tau = np.quantile(score, 0.2)
    accepted = score >= tau
    err = 1 - bd_m.loc[accepted,"correct"].mean()
    mismatch = ((bd_m[F_col]<=q_F)|(bd_m[B_col_default]>=q_B))
    seme = mismatch[accepted].mean()
    res25.append(dict(deletion_ratio_pct=d, error=err, seme=seme))
df25 = pd.DataFrame(res25)
df25.to_csv(os.path.join(OUT,"exp25_deletion_ratio_robustness.csv"), index=False)
print("\n#25 Deletion ratio robustness:\n", df25)

# Confidence baseline (border/deletion 무관 고정값) 비교용
conf_tau = np.quantile(bd_m["conf"], 0.2)
conf_acc = bd_m["conf"] >= conf_tau
conf_err = 1 - bd_m.loc[conf_acc,"correct"].mean()
q_F_ref = np.quantile(bd_m[F_col_default], 0.20)
q_B_ref = np.quantile(bd_m[B_col_default], 0.80)
conf_seme = ((bd_m[F_col_default]<=q_F_ref)|(bd_m[B_col_default]>=q_B_ref))[conf_acc].mean()
print(f"\nConfidence baseline (reference): error={conf_err:.4f}, seme={conf_seme:.4f}")

print("\n"+"="*60)
print("그룹 D 분석 전체 완료. 결과: groupD_results/")
print("="*60)
