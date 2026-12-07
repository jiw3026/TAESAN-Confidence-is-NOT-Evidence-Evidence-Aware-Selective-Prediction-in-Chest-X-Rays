import pandas as pd, numpy as np, os, json
from itertools import product

BASE = os.environ.get("TAESAN_ROOT", "./data") + "/taesan_rebuttal"
OUT = os.path.join(BASE, "groupB_results")
os.makedirs(OUT, exist_ok=True)

full_df = pd.read_pickle(os.path.join(BASE, "full_meta.pkl"))
CLASSES = ["Atelectasis","Cardiomegaly","Consolidation","Edema","Effusion",
           "Emphysema","Fibrosis","Hernia","Infiltration","Mass","Nodule",
           "Pleural_Thickening","Pneumonia","Pneumothorax"]

test_fb = pd.read_csv(os.path.join(BASE, "gradcam_fb_test.csv"))
cal_fb  = pd.read_csv(os.path.join(BASE, "gradcam_fb_calibration.csv"))

test_df = full_df[full_df.split=="test"].reset_index(drop=True)
cal_df  = full_df[full_df.split=="calibration"].reset_index(drop=True)

test = test_df.merge(test_fb, on="image_id", how="inner")
cal  = cal_df.merge(cal_fb, on="image_id", how="inner")
print(f"test merged: {len(test)}, cal merged: {len(cal)}")

test["gt_top_label"] = test.apply(lambda r: r["top_pred_label"] if r[f"gt_{r['top_pred_label']}"]==1 else "WRONG", axis=1)
cal["gt_top_label"]  = cal.apply(lambda r: r["top_pred_label"] if r[f"gt_{r['top_pred_label']}"]==1 else "WRONG", axis=1)
test["correct"] = (test["gt_top_label"] != "WRONG").astype(int)
cal["correct"]  = (cal["gt_top_label"] != "WRONG").astype(int)

def taesan_score(df, alpha, beta):
    return df["conf"] + alpha*df["F"] - beta*df["B"]

def patient_bootstrap(df_a, df_b, value_fn, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    patients_a = df_a["patient_id"].unique()
    idx_a = {p: df_a.index[df_a.patient_id==p].tolist() for p in patients_a}
    stats = []
    for _ in range(n_boot):
        samp_p = rng.choice(patients_a, size=len(patients_a), replace=True)
        rows = []
        for p in samp_p:
            rows.extend(idx_a[p])
        stats.append(value_fn(df_a.loc[rows]))
    return np.percentile(stats, [2.5,97.5]), np.mean(stats)

SELECTORS = {
    "Confidence": lambda df: df["conf"],
    "TAESAN-Balanced": lambda df: taesan_score(df, 0.7, 0.5),
    "TAESAN-Evidence": lambda df: taesan_score(df, 1.0, 0.5),
}

# ===== #1 Strict Calibration-only Main Evaluation =====
print("\n=== #1 Calibration-only ===")
q_F_low  = np.quantile(cal["F"], 0.20)
q_B_high = np.quantile(cal["B"], 0.80)
results_1 = []
for c in [0.5,0.7,0.8,0.9]:
    for name, score_fn in SELECTORS.items():
        s_cal = score_fn(cal)
        tau = np.quantile(s_cal, 1-c)
        s_test = score_fn(test)
        accepted = s_test >= tau
        actual_cov = accepted.mean()
        err = 1 - test.loc[accepted, "correct"].mean()
        mismatch = ((test["F"]<=q_F_low)|(test["B"]>=q_B_high))
        seme = mismatch[accepted].mean()
        results_1.append(dict(target_cov=c, selector=name, actual_cov=actual_cov, error=err, seme=seme, n_accepted=int(accepted.sum())))
df1 = pd.DataFrame(results_1)
df1.to_csv(os.path.join(OUT,"exp01_calibration_only.csv"), index=False)
print(df1)

# ===== #2 Nested Calibration Leakage Check =====
print("\n=== #2 Nested calibration (cal-tune / cal-threshold split) ===")
rng = np.random.default_rng(1)
cal_patients = cal["patient_id"].unique()
rng.shuffle(cal_patients)
half = len(cal_patients)//2
tune_patients = set(cal_patients[:half])
thresh_patients = set(cal_patients[half:])
cal_tune = cal[cal.patient_id.isin(tune_patients)]
cal_thresh = cal[cal.patient_id.isin(thresh_patients)]

q_F_low2  = np.quantile(cal_thresh["F"], 0.20)
q_B_high2 = np.quantile(cal_thresh["B"], 0.80)
results_2 = []
for c in [0.7,0.8]:
    for name, score_fn in SELECTORS.items():
        tau = np.quantile(score_fn(cal_thresh), 1-c)
        accepted = score_fn(test) >= tau
        err = 1 - test.loc[accepted,"correct"].mean()
        mismatch = ((test["F"]<=q_F_low2)|(test["B"]>=q_B_high2))
        seme = mismatch[accepted].mean()
        results_2.append(dict(target_cov=c, selector=name, actual_cov=accepted.mean(), error=err, seme=seme))
df2 = pd.DataFrame(results_2)
df2.to_csv(os.path.join(OUT,"exp02_nested_calibration.csv"), index=False)
print(df2)

# ===== #3 Calibration-fixed Full Risk-Coverage =====
print("\n=== #3 Full risk-coverage curve ===")
results_3 = []
for c in np.arange(0.1,1.01,0.1):
    for name, score_fn in SELECTORS.items():
        tau = np.quantile(score_fn(cal), 1-c)
        accepted = score_fn(test) >= tau
        if accepted.sum()==0: continue
        err = 1 - test.loc[accepted,"correct"].mean()
        mismatch = ((test["F"]<=q_F_low)|(test["B"]>=q_B_high))
        seme = mismatch[accepted].mean()
        cem = ((test["F"]<0)|(test["B"]>0.3))[accepted].mean()
        results_3.append(dict(target_cov=round(c,2), selector=name, actual_cov=accepted.mean(), error=err, seme=seme, cem=cem))
df3 = pd.DataFrame(results_3)
df3.to_csv(os.path.join(OUT,"exp03_full_risk_coverage.csv"), index=False)

aurc_severe = df3.groupby("selector").apply(lambda g: np.trapz(g.sort_values("actual_cov")["seme"], g.sort_values("actual_cov")["actual_cov"]))
print("AURC-Severe:", aurc_severe.to_dict())

# ===== #4 SEME Threshold Sensitivity =====
print("\n=== #4 SEME threshold sensitivity ===")
results_4 = []
for qf_pct, qb_pct in product([10,15,20,25,30],[10,15,20,25,30]):
    qf = np.quantile(cal["F"], qf_pct/100)
    qb = np.quantile(cal["B"], 1-qb_pct/100)
    for c in [0.7,0.8]:
        for name, score_fn in SELECTORS.items():
            tau = np.quantile(score_fn(cal), 1-c)
            accepted = score_fn(test) >= tau
            mismatch = ((test["F"]<=qf)|(test["B"]>=qb))
            seme = mismatch[accepted].mean()
            results_4.append(dict(qf_pct=qf_pct, qb_pct=qb_pct, target_cov=c, selector=name, seme=seme))
df4 = pd.DataFrame(results_4)
df4.to_csv(os.path.join(OUT,"exp04_seme_threshold_sensitivity.csv"), index=False)

# ===== #5 Weight Sensitivity =====
print("\n=== #5 Weight sensitivity grid ===")
results_5 = []
for alpha, beta in product([0.0,0.1,0.3,0.5,0.7,1.0],[0.0,0.05,0.1,0.3,0.5]):
    for c in [0.7,0.8]:
        tau = np.quantile(taesan_score(cal,alpha,beta), 1-c)
        accepted = taesan_score(test,alpha,beta) >= tau
        err = 1 - test.loc[accepted,"correct"].mean()
        mismatch = ((test["F"]<=q_F_low)|(test["B"]>=q_B_high))
        seme = mismatch[accepted].mean()
        results_5.append(dict(alpha=alpha,beta=beta,target_cov=c,error=err,seme=seme))
df5 = pd.DataFrame(results_5)
df5.to_csv(os.path.join(OUT,"exp05_weight_sensitivity.csv"), index=False)

# ===== #6 Component Ablation =====
print("\n=== #6 Component ablation ===")
def score_component(df, kind):
    if kind=="conf_only": return df["conf"]
    if kind=="conf+F": return df["conf"] + 0.7*df["F"]
    if kind=="conf-B": return df["conf"] - 0.5*df["B"]
    if kind=="conf+F-B": return df["conf"] + 0.7*df["F"] - 0.5*df["B"]
    if kind=="F_only": return df["F"]
    if kind=="negB_only": return -df["B"]
    if kind=="F-B": return df["F"] - df["B"]
    if kind=="delta_top_only": return df["delta_top"]
results_6 = []
for kind in ["conf_only","conf+F","conf-B","conf+F-B","F_only","negB_only","F-B","delta_top_only"]:
    for c in [0.7,0.8]:
        tau = np.quantile(score_component(cal,kind), 1-c)
        accepted = score_component(test,kind) >= tau
        if accepted.sum()==0: continue
        err = 1 - test.loc[accepted,"correct"].mean()
        mismatch = ((test["F"]<=q_F_low)|(test["B"]>=q_B_high))
        seme = mismatch[accepted].mean()
        results_6.append(dict(component=kind,target_cov=c,error=err,seme=seme))
df6 = pd.DataFrame(results_6)
df6.to_csv(os.path.join(OUT,"exp06_component_ablation.csv"), index=False)

# ===== #7/#8 All-class GT / Predicted-conditioned =====
print("\n=== #7/#8 Class-conditioned ===")
global_tau = {name: np.quantile(score_fn(cal), 0.2) for name, score_fn in SELECTORS.items()}  # 80% cov 기준
results_7, results_8 = [], []
for cls in CLASSES + ["No Finding" if "gt_no_finding" in test.columns else None]:
    if cls is None: continue
    gt_col = "gt_no_finding" if cls=="No Finding" else f"gt_{cls}"
    if gt_col not in test.columns: continue
    for axis, mask in [("gt", test[gt_col]==1), ("pred", test["top_pred_label"]==cls)]:
        sub = test[mask]
        if len(sub)==0: continue
        for name, score_fn in SELECTORS.items():
            acc = score_fn(sub) >= global_tau[name]
            if acc.sum()==0: continue
            err = 1 - sub.loc[acc,"correct"].mean()
            mismatch = ((sub["F"]<=q_F_low)|(sub["B"]>=q_B_high))
            seme = mismatch[acc].mean()
            cem = ((sub["F"]<0)|(sub["B"]>0.3))[acc].mean()
            row = dict(cls=cls, axis=axis, selector=name, n=len(sub), accept_rate=acc.mean(), error=err, seme=seme, cem=cem)
            (results_7 if axis=="gt" else results_8).append(row)
pd.DataFrame(results_7).to_csv(os.path.join(OUT,"exp07_gt_conditioned.csv"), index=False)
pd.DataFrame(results_8).to_csv(os.path.join(OUT,"exp08_pred_conditioned.csv"), index=False)

# ===== #9 Class-specific Border Bias =====
print("\n=== #9 Border bias by class ===")
results_9 = []
conf_acc = test[SELECTORS["Confidence"](test) >= global_tau["Confidence"]]
taesan_acc = test[SELECTORS["TAESAN-Balanced"](test) >= global_tau["TAESAN-Balanced"]]
taesan_rejected = test[SELECTORS["TAESAN-Balanced"](test) < global_tau["TAESAN-Balanced"]]
for cls in CLASSES:
    gt_col = f"gt_{cls}"
    if gt_col not in test.columns: continue
    b_conf_acc = conf_acc.loc[conf_acc[gt_col]==1, "B"]
    b_taesan_rej = taesan_rejected.loc[taesan_rejected[gt_col]==1, "B"]
    results_9.append(dict(cls=cls,
                           n_conf_acc=len(b_conf_acc), mean_B_conf_acc=b_conf_acc.mean(),
                           n_taesan_rej=len(b_taesan_rej), mean_B_taesan_rej=b_taesan_rej.mean()))
pd.DataFrame(results_9).to_csv(os.path.join(OUT,"exp09_border_bias_by_class.csv"), index=False)

# ===== #10 SEME <-> Error association =====
print("\n=== #10 SEME-error association ===")
test["SEME_flag"] = ((test["F"]<=q_F_low)|(test["B"]>=q_B_high)).astype(int)
res10 = []
res10.append(dict(group="all", seme_err=1-test.loc[test.SEME_flag==1,"correct"].mean(),
                   nonseme_err=1-test.loc[test.SEME_flag==0,"correct"].mean()))
top20 = test[test["conf"]>=test["conf"].quantile(0.8)]
res10.append(dict(group="top20pct_conf", seme_err=1-top20.loc[top20.SEME_flag==1,"correct"].mean(),
                   nonseme_err=1-top20.loc[top20.SEME_flag==0,"correct"].mean()))
test["conf_decile"] = pd.qcut(test["conf"], 10, labels=False, duplicates="drop")
for d in sorted(test["conf_decile"].dropna().unique()):
    sub = test[test.conf_decile==d]
    e1 = 1-sub.loc[sub.SEME_flag==1,"correct"].mean() if (sub.SEME_flag==1).sum()>0 else np.nan
    e0 = 1-sub.loc[sub.SEME_flag==0,"correct"].mean() if (sub.SEME_flag==0).sum()>0 else np.nan
    res10.append(dict(group=f"decile_{int(d)}", seme_err=e1, nonseme_err=e0))
pd.DataFrame(res10).to_csv(os.path.join(OUT,"exp10_seme_error_assoc.csv"), index=False)

try:
    import statsmodels.api as sm
    X = test[["SEME_flag","conf"]].copy()
    X = sm.add_constant(X)
    y = 1 - test["correct"]
    logit = sm.Logit(y, X).fit(disp=0)
    with open(os.path.join(OUT,"exp10_logit_summary.txt"),"w") as f:
        f.write(str(logit.summary()))
    print(logit.summary())
except Exception as e:
    print("statsmodels 없음/실패:", e)

# ===== #11 Continuous F/B <-> Error =====
print("\n=== #11 Continuous F/B regression ===")
try:
    import statsmodels.api as sm
    X = test[["conf","F","B"]].copy()
    X = sm.add_constant(X)
    y = 1 - test["correct"]
    logit2 = sm.Logit(y, X).fit(disp=0)
    with open(os.path.join(OUT,"exp11_continuous_fb_logit.txt"),"w") as f:
        f.write(str(logit2.summary()))
    print(logit2.summary())
except Exception as e:
    print("statsmodels 없음/실패:", e)

# ===== #12 Matched/Stratified Confidence Analysis =====
print("\n=== #12 Confidence-matched SEME comparison ===")
res12 = []
for d in sorted(test["conf_decile"].dropna().unique()):
    sub = test[test.conf_decile==d]
    s_yes = sub[sub.SEME_flag==1]
    s_no  = sub[sub.SEME_flag==0]
    res12.append(dict(decile=int(d), n_yes=len(s_yes), n_no=len(s_no),
                       err_yes=1-s_yes["correct"].mean() if len(s_yes)>0 else np.nan,
                       err_no=1-s_no["correct"].mean() if len(s_no)>0 else np.nan))
pd.DataFrame(res12).to_csv(os.path.join(OUT,"exp12_matched_confidence.csv"), index=False)

# ===== #13 Multi-label Endpoint Evaluation =====
print("\n=== #13 Multi-label metrics ===")
from sklearn.metrics import hamming_loss, f1_score, brier_score_loss
def multilabel_metrics(sub):
    gt_cols = [f"gt_{c}" for c in CLASSES]
    y_true = sub[gt_cols].values
    # top-label만 1-hot으로 근사 (원 확률 전체 저장 안했으므로 top_pred만 사용)
    y_pred_top = np.zeros_like(y_true)
    for i, lbl in enumerate(sub["top_pred_label"]):
        j = CLASSES.index(lbl)
        y_pred_top[i,j] = 1
    hl = hamming_loss(y_true, y_pred_top)
    f1_micro = f1_score(y_true, y_pred_top, average="micro", zero_division=0)
    f1_macro = f1_score(y_true, y_pred_top, average="macro", zero_division=0)
    return hl, f1_micro, f1_macro

res13 = []
for c in [0.7,0.8]:
    for name, score_fn in SELECTORS.items():
        tau = np.quantile(score_fn(cal), 1-c)
        accepted = test[score_fn(test) >= tau]
        hl, f1mi, f1ma = multilabel_metrics(accepted)
        res13.append(dict(target_cov=c, selector=name, hamming_loss=hl, f1_micro=f1mi, f1_macro=f1ma))
pd.DataFrame(res13).to_csv(os.path.join(OUT,"exp13_multilabel_metrics.csv"), index=False)

# ===== #14 Error Decomposition =====
print("\n=== #14 Error decomposition ===")
res14 = []
for name, score_fn in SELECTORS.items():
    tau = np.quantile(score_fn(cal), 0.2)  # 80% cov
    acc = test[score_fn(test) >= tau]
    for key, mask in [
        ("No Finding", acc.get("gt_no_finding", pd.Series(0,index=acc.index))==1),
        ("Pathology-positive", acc.get("gt_no_finding", pd.Series(0,index=acc.index))==0),
        ("view_PA", acc.get("view", pd.Series("",index=acc.index))=="PA"),
        ("view_AP", acc.get("view", pd.Series("",index=acc.index))=="AP"),
    ]:
        sub = acc[mask]
        if len(sub)==0: continue
        res14.append(dict(selector=name, group=key, n=len(sub), error=1-sub["correct"].mean()))
pd.DataFrame(res14).to_csv(os.path.join(OUT,"exp14_error_decomposition.csv"), index=False)

# ===== #28 Null/Negative Controls =====
print("\n=== #28 Null controls (shuffled/random/noise) ===")
rng2 = np.random.default_rng(2)
test_shuf = test.copy()
test_shuf["F"] = rng2.permutation(test_shuf["F"].values)
test_shuf["B"] = rng2.permutation(test_shuf["B"].values)
cal_shuf = cal.copy()
cal_shuf["F"] = rng2.permutation(cal_shuf["F"].values)
cal_shuf["B"] = rng2.permutation(cal_shuf["B"].values)

res28 = []
for c in [0.7,0.8]:
    tau = np.quantile(taesan_score(cal_shuf,0.7,0.5), 1-c)
    accepted = taesan_score(test_shuf,0.7,0.5) >= tau
    err = 1 - test.loc[accepted,"correct"].mean()
    mismatch = ((test["F"]<=q_F_low)|(test["B"]>=q_B_high))
    seme = mismatch[accepted].mean()
    res28.append(dict(control="TAESAN-Shuffled", target_cov=c, error=err, seme=seme))

    noise = rng2.normal(0, test["F"].std(), size=len(test))
    tau2 = np.quantile(cal["conf"] + 0.7*rng2.normal(0,cal["F"].std(),len(cal)) - 0.5*cal["B"], 1-c)
    score_noise = test["conf"] + 0.7*noise - 0.5*test["B"]
    accepted2 = score_noise >= tau2
    err2 = 1 - test.loc[accepted2,"correct"].mean()
    seme2 = mismatch[accepted2].mean()
    res28.append(dict(control="TAESAN-Noise", target_cov=c, error=err2, seme=seme2))
pd.DataFrame(res28).to_csv(os.path.join(OUT,"exp28_null_controls.csv"), index=False)

# ===== #38 Selection-set Composition =====
print("\n=== #38 Selection-set composition ===")
conf_mask = SELECTORS["Confidence"](test) >= global_tau["Confidence"]
taesan_mask = SELECTORS["TAESAN-Balanced"](test) >= global_tau["TAESAN-Balanced"]
groups = {
    "both_accepted": conf_mask & taesan_mask,
    "both_rejected": (~conf_mask) & (~taesan_mask),
    "confidence_only": conf_mask & (~taesan_mask),
    "taesan_only": (~conf_mask) & taesan_mask,
}
res38 = []
for gname, mask in groups.items():
    sub = test[mask]
    if len(sub)==0: continue
    res38.append(dict(group=gname, n=len(sub), mean_conf=sub["conf"].mean(),
                       error=1-sub["correct"].mean(), mean_F=sub["F"].mean(), mean_B=sub["B"].mean()))
pd.DataFrame(res38).to_csv(os.path.join(OUT,"exp38_selection_composition.csv"), index=False)

# ===== #40 Calibration Threshold Stability =====
print("\n=== #40 Calibration threshold stability (bootstrap) ===")
cal_patients_all = cal["patient_id"].unique()
idx_map = {p: cal.index[cal.patient_id==p].tolist() for p in cal_patients_all}
rng3 = np.random.default_rng(3)
qf_boot, qb_boot, tau_boot = [], [], []
for _ in range(500):
    samp_p = rng3.choice(cal_patients_all, size=len(cal_patients_all), replace=True)
    rows = []
    for p in samp_p: rows.extend(idx_map[p])
    sub = cal.loc[rows]
    qf_boot.append(np.quantile(sub["F"],0.2))
    qb_boot.append(np.quantile(sub["B"],0.8))
    tau_boot.append(np.quantile(taesan_score(sub,0.7,0.5), 0.2))
res40 = dict(qf_mean=np.mean(qf_boot), qf_std=np.std(qf_boot),
             qb_mean=np.mean(qb_boot), qb_std=np.std(qb_boot),
             tau_mean=np.mean(tau_boot), tau_std=np.std(tau_boot))
with open(os.path.join(OUT,"exp40_threshold_stability.json"),"w") as f:
    json.dump(res40, f, indent=2)
print(res40)

# ===== #41 Small-calibration-size Sensitivity =====
print("\n=== #41 Small calibration size sensitivity ===")
res41 = []
for frac in [0.25,0.5,0.75,1.0]:
    n_p = int(len(cal_patients_all)*frac)
    sub_p = rng3.choice(cal_patients_all, size=n_p, replace=False)
    sub_cal = cal[cal.patient_id.isin(sub_p)]
    for c in [0.7,0.8]:
        tau = np.quantile(taesan_score(sub_cal,0.7,0.5), 1-c)
        accepted = taesan_score(test,0.7,0.5) >= tau
        err = 1 - test.loc[accepted,"correct"].mean()
        mismatch = ((test["F"]<=q_F_low)|(test["B"]>=q_B_high))
        seme = mismatch[accepted].mean()
        res41.append(dict(cal_frac=frac, target_cov=c, actual_cov=accepted.mean(), error=err, seme=seme))
pd.DataFrame(res41).to_csv(os.path.join(OUT,"exp41_small_calibration.csv"), index=False)

print("\n=== 그룹 B 전체 완료. 결과: groupB_results/ ===")
