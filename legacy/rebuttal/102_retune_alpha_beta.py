import pandas as pd, numpy as np, os
from itertools import product

BASE = os.environ.get("TAESAN_ROOT", "./data") + "/taesan_rebuttal"
OUT = os.path.join(BASE, "groupE_results")
os.makedirs(OUT, exist_ok=True)

ALPHA_GRID = [0.0,0.1,0.3,0.5,0.7,1.0]
BETA_GRID  = [0.0,0.05,0.1,0.3,0.5]

def taesan_score(conf,F,B,a,b): return conf + a*F - b*B

def select_weights(cal_df, alpha_grid=ALPHA_GRID, beta_grid=BETA_GRID, target_cov=0.8):
    """원 논문과 동일한 balanced constraint: max ΔSEME s.t. ΔError>=0, calibration split 내에서 자체 평가."""
    conf_tau = np.quantile(cal_df["conf"], 1-target_cov)
    conf_acc = cal_df["conf"] >= conf_tau
    qF = np.quantile(cal_df["F"], 0.20); qB = np.quantile(cal_df["B"], 0.80)
    conf_err = 1 - cal_df.loc[conf_acc,"correct"].mean() if "correct" in cal_df.columns else np.nan
    conf_seme = ((cal_df["F"]<=qF)|(cal_df["B"]>=qB))[conf_acc].mean()

    best = None
    for a, b in product(alpha_grid, beta_grid):
        score = taesan_score(cal_df["conf"],cal_df["F"],cal_df["B"],a,b)
        tau = np.quantile(score, 1-target_cov)
        acc = score >= tau
        if acc.sum()==0: continue
        err = 1 - cal_df.loc[acc,"correct"].mean() if "correct" in cal_df.columns else np.nan
        seme = ((cal_df["F"]<=qF)|(cal_df["B"]>=qB))[acc].mean()
        d_seme = conf_seme - seme
        d_err = conf_err - err if not np.isnan(conf_err) else 0  # correct 없으면 error 제약 skip
        if not np.isnan(d_err) and d_err < -0.001:  # error 악화 허용 안 함(작은 허용치)
            continue
        if best is None or d_seme > best["d_seme"]:
            best = dict(alpha=a, beta=b, d_seme=d_seme, cal_err=err, cal_seme=seme)
    if best is None:  # 제약 만족하는 조합 없으면 SEME 최대감소 조합으로 폴백(Evidence 버전과 동일 취지)
        results = []
        for a,b in product(alpha_grid, beta_grid):
            score = taesan_score(cal_df["conf"],cal_df["F"],cal_df["B"],a,b)
            tau = np.quantile(score, 1-target_cov)
            acc = score >= tau
            seme = ((cal_df["F"]<=qF)|(cal_df["B"]>=qB))[acc].mean()
            results.append((conf_seme-seme, a, b))
        d_seme, a, b = max(results)
        best = dict(alpha=a, beta=b, d_seme=d_seme, cal_err=np.nan, cal_seme=np.nan)
    return best, qF, qB

def evaluate_setting(name, test_path, cal_path, needs_correct_join=False, gt_cols=None):
    test = pd.read_csv(test_path)
    cal  = pd.read_csv(cal_path)
    if needs_correct_join:
        full_df = pd.read_pickle(os.path.join(BASE,"full_meta.pkl"))
        test = test.merge(full_df[["image_id"]+gt_cols], on="image_id", how="left")
        test["correct"] = test.apply(lambda r: int(r.get(f"gt_{r['top_pred_label']}",0)==1), axis=1)
        cal = cal.merge(full_df[["image_id"]+gt_cols], on="image_id", how="left")
        cal["correct"] = cal.apply(lambda r: int(r.get(f"gt_{r['top_pred_label']}",0)==1), axis=1)

    rows = []
    for target_cov in [0.7, 0.8]:
        best, qF, qB = select_weights(cal, target_cov=target_cov)
        # test에 적용 (calibration에서 선택된 alpha,beta로 재계산된 threshold)
        score_cal = taesan_score(cal["conf"],cal["F"],cal["B"],best["alpha"],best["beta"])
        tau = np.quantile(score_cal, 1-target_cov)
        score_test = taesan_score(test["conf"],test["F"],test["B"],best["alpha"],best["beta"])
        acc = score_test >= tau
        err = 1 - test.loc[acc,"correct"].mean()
        seme = ((test["F"]<=qF)|(test["B"]>=qB))[acc].mean()

        # Confidence baseline (fixed-transfer 비교용, 동일 target_cov)
        conf_tau = np.quantile(cal["conf"], 1-target_cov)
        conf_acc = test["conf"] >= conf_tau
        conf_err = 1 - test.loc[conf_acc,"correct"].mean()
        conf_seme = ((test["F"]<=qF)|(test["B"]>=qB))[conf_acc].mean()

        # Fixed-transfer(원래 DenseNet 값 0.7/0.5) 비교
        fixed_score_cal = taesan_score(cal["conf"],cal["F"],cal["B"],0.7,0.5)
        fixed_tau = np.quantile(fixed_score_cal, 1-target_cov)
        fixed_score_test = taesan_score(test["conf"],test["F"],test["B"],0.7,0.5)
        fixed_acc = fixed_score_test >= fixed_tau
        fixed_err = 1 - test.loc[fixed_acc,"correct"].mean()
        fixed_seme = ((test["F"]<=qF)|(test["B"]>=qB))[fixed_acc].mean()

        rows.append(dict(setting=name, target_cov=target_cov,
                          selected_alpha=best["alpha"], selected_beta=best["beta"],
                          confidence_error=conf_err, confidence_seme=conf_seme,
                          fixed_transfer_error=fixed_err, fixed_transfer_seme=fixed_seme,
                          fixed_transfer_derr=fixed_err-conf_err,
                          protocol_calibrated_error=err, protocol_calibrated_seme=seme,
                          protocol_calibrated_derr=err-conf_err,
                          n_accepted=int(acc.sum())))
    return pd.DataFrame(rows)

full_df = pd.read_pickle(os.path.join(BASE,"full_meta.pkl"))
gt_cols = [c for c in full_df.columns if c.startswith("gt_")]

all_results = []

print("=== 1) ResNet50 + Grad-CAM (NIH) ===")
df = evaluate_setting("ResNet50+GradCAM(NIH)",
    os.path.join(BASE,"resnet50_fb_test_sub5000.csv"),
    os.path.join(BASE,"resnet50_fb_cal_sub3000.csv"))
print(df.to_string(index=False)); all_results.append(df)

print("\n=== 2) DenseNet + HiResCAM (NIH) ===")
df = evaluate_setting("DenseNet+HiResCAM(NIH)",
    os.path.join(BASE,"hirescam_fb_test_sub5000.csv"),
    os.path.join(BASE,"hirescam_fb_cal_sub3000.csv"),
    needs_correct_join=True, gt_cols=gt_cols)
print(df.to_string(index=False)); all_results.append(df)

print("\n=== 3) DenseNet + Grad-CAM++ (NIH) ===")
df = evaluate_setting("DenseNet+GradCAM++(NIH)",
    os.path.join(BASE,"gradcampp_fb_test_sub5000.csv"),
    os.path.join(BASE,"gradcampp_fb_cal_sub3000.csv"),
    needs_correct_join=True, gt_cols=gt_cols)
print(df.to_string(index=False)); all_results.append(df)

# MIMIC 계열: patient-disjoint 별도 처리 (5 seed 평균)
def evaluate_mimic(name, csv_path):
    mimic = pd.read_csv(csv_path)
    subjects = mimic["subject_id"].unique()
    rows = []
    for seed in range(5):
        rng = np.random.default_rng(seed)
        subj_shuf = subjects.copy(); rng.shuffle(subj_shuf)
        n_cal = int(len(subj_shuf)*0.4)
        cal_subj = set(subj_shuf[:n_cal])
        m_cal = mimic[mimic.subject_id.isin(cal_subj)]
        m_test = mimic[~mimic.subject_id.isin(cal_subj)]
        for target_cov in [0.7,0.8]:
            best, qF, qB = select_weights(m_cal, target_cov=target_cov)
            score_cal = taesan_score(m_cal["conf"],m_cal["F"],m_cal["B"],best["alpha"],best["beta"])
            tau = np.quantile(score_cal, 1-target_cov)
            score_test = taesan_score(m_test["conf"],m_test["F"],m_test["B"],best["alpha"],best["beta"])
            acc = score_test >= tau
            err = 1 - m_test.loc[acc,"correct"].mean()
            seme = ((m_test["F"]<=qF)|(m_test["B"]>=qB))[acc].mean()

            conf_tau = np.quantile(m_cal["conf"], 1-target_cov)
            conf_acc = m_test["conf"] >= conf_tau
            conf_err = 1 - m_test.loc[conf_acc,"correct"].mean()
            conf_seme = ((m_test["F"]<=qF)|(m_test["B"]>=qB))[conf_acc].mean()

            fixed_score_cal = taesan_score(m_cal["conf"],m_cal["F"],m_cal["B"],0.7,0.5)
            fixed_tau = np.quantile(fixed_score_cal, 1-target_cov)
            fixed_score_test = taesan_score(m_test["conf"],m_test["F"],m_test["B"],0.7,0.5)
            fixed_acc = fixed_score_test >= fixed_tau
            fixed_err = 1 - m_test.loc[fixed_acc,"correct"].mean()
            fixed_seme = ((m_test["F"]<=qF)|(m_test["B"]>=qB))[fixed_acc].mean()

            rows.append(dict(setting=name, seed=seed, target_cov=target_cov,
                              selected_alpha=best["alpha"], selected_beta=best["beta"],
                              confidence_error=conf_err, confidence_seme=conf_seme,
                              fixed_transfer_error=fixed_err, fixed_transfer_seme=fixed_seme,
                              fixed_transfer_derr=fixed_err-conf_err,
                              protocol_calibrated_error=err, protocol_calibrated_seme=seme,
                              protocol_calibrated_derr=err-conf_err))
    return pd.DataFrame(rows)

print("\n=== 4) MIMIC + HiResCAM (patient-disjoint, 5 seed) ===")
df_mh = evaluate_mimic("MIMIC+HiResCAM", os.path.join(BASE,"mimic_hirescam_fixed_fb.csv"))
summary_mh = df_mh.groupby("target_cov")[["confidence_error","confidence_seme","fixed_transfer_error","fixed_transfer_seme","protocol_calibrated_error","protocol_calibrated_seme"]].mean()
print(summary_mh)
all_results.append(df_mh)

print("\n=== 5) MIMIC + Grad-CAM (patient-disjoint, 5 seed, 참고용 재확인) ===")
df_mg = evaluate_mimic("MIMIC+GradCAM", os.path.join(BASE,"mimic_shared_class_fixed_fb.csv"))
summary_mg = df_mg.groupby("target_cov")[["confidence_error","confidence_seme","fixed_transfer_error","fixed_transfer_seme","protocol_calibrated_error","protocol_calibrated_seme"]].mean()
print(summary_mg)
all_results.append(df_mg)

pd.concat(all_results, ignore_index=True).to_csv(os.path.join(OUT,"exp_alpha_beta_retuning_all.csv"), index=False)
print(f"\n완료. 저장: {OUT}/exp_alpha_beta_retuning_all.csv")
print("\n핵심 확인 포인트: protocol_calibrated_derr가 fixed_transfer_derr보다 0에 가까워지는지 (error cost 회복 여부)")
