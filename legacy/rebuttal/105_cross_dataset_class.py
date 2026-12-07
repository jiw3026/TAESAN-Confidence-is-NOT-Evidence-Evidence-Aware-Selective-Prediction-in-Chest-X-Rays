import pandas as pd, numpy as np, os

BASE = os.environ.get("TAESAN_ROOT", "./data") + "/taesan_rebuttal"
OUT = os.path.join(BASE, "groupE_results")

SHARED = ["Atelectasis","Cardiomegaly","Consolidation","Edema","Effusion","Pneumonia","Pneumothorax"]

full_df = pd.read_pickle(os.path.join(BASE, "full_meta.pkl"))
test_fb = pd.read_csv(os.path.join(BASE, "gradcam_fb_test.csv"))
nih = full_df[full_df.split=="test"].merge(test_fb, on="image_id", how="inner")
mimic = pd.read_csv(os.path.join(BASE, "mimic_shared_class_fixed_fb.csv"))
cal_fb = pd.read_csv(os.path.join(BASE, "gradcam_fb_calibration.csv"))

def taesan(conf,F,B,a=0.7,b=0.5): return conf+a*F-b*B
tau_conf_nih = np.quantile(cal_fb["conf"], 0.2)  # 80% cov
tau_taesan_nih = np.quantile(taesan(cal_fb["conf"],cal_fb["F"],cal_fb["B"]), 0.2)

# MIMIC은 자체 calibration(patient-disjoint) threshold 사용, seed 0 기준 하나로 대표
subjects = mimic["subject_id"].unique()
rng = np.random.default_rng(0); s=subjects.copy(); rng.shuffle(s)
cal_subj = set(s[:int(len(s)*0.4)])
m_cal = mimic[mimic.subject_id.isin(cal_subj)]
m_test = mimic[~mimic.subject_id.isin(cal_subj)]
tau_conf_mimic = np.quantile(m_cal["conf"], 0.2)
tau_taesan_mimic = np.quantile(taesan(m_cal["conf"],m_cal["F"],m_cal["B"]), 0.2)

rows = []
for cls in SHARED:
    # NIH
    sub_n = nih[nih["top_pred_label"]==cls]
    if len(sub_n)>0:
        conf_acc = sub_n["conf"]>=tau_conf_nih
        taesan_acc = taesan(sub_n["conf"],sub_n["F"],sub_n["B"])>=tau_taesan_nih
        rows.append(dict(dataset="NIH", cls=cls, n=len(sub_n),
                          conf_accept=conf_acc.mean(), taesan_accept=taesan_acc.mean(),
                          delta_accept_pp=(taesan_acc.mean()-conf_acc.mean())*100))
    # MIMIC
    sub_m = m_test[m_test["top_pred_label"]==cls]
    if len(sub_m)>0:
        conf_acc = sub_m["conf"]>=tau_conf_mimic
        taesan_acc = taesan(sub_m["conf"],sub_m["F"],sub_m["B"])>=tau_taesan_mimic
        rows.append(dict(dataset="MIMIC", cls=cls, n=len(sub_m),
                          conf_accept=conf_acc.mean(), taesan_accept=taesan_acc.mean(),
                          delta_accept_pp=(taesan_acc.mean()-conf_acc.mean())*100))

df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT,"exp37_cross_dataset_class.csv"), index=False)
print(df.to_string(index=False))
print(f"\nNIH 최대|최소 delta: {df[df.dataset=='NIH']['delta_accept_pp'].max():.2f} / {df[df.dataset=='NIH']['delta_accept_pp'].min():.2f}")
print(f"MIMIC 최대|최소 delta: {df[df.dataset=='MIMIC']['delta_accept_pp'].max():.2f} / {df[df.dataset=='MIMIC']['delta_accept_pp'].min():.2f}")
