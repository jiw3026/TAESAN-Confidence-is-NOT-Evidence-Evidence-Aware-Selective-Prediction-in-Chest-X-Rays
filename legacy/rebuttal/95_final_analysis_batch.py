import pandas as pd, numpy as np, os

BASE = os.environ.get("TAESAN_ROOT", "./data") + "/taesan_rebuttal"
OUT = os.path.join(BASE, "groupD_results")
os.makedirs(OUT, exist_ok=True)

def taesan_score(conf,F,B,a=0.7,b=0.5): return conf + a*F - b*B

def bootstrap_ci(values, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    v = np.asarray(values)
    boots = [rng.choice(v, len(v), replace=True).mean() for _ in range(n_boot)]
    return np.mean(boots), np.percentile(boots, [2.5,97.5])

# ============ #34/#35 재수정: MIMIC shared-class + patient-disjoint (다중 seed) ============
print("="*60, "\n#34/#35 (수정): MIMIC shared-class + patient-disjoint\n", "="*60)
mimic = pd.read_csv(os.path.join(BASE, "mimic_shared_class_fixed_fb.csv"))
print(f"전체 평가 대상: {len(mimic)} (필터링 없음)")
print(f"고유 subject_id: {mimic['subject_id'].nunique()}")

# zero-shot (NIH calibration 고정) - diagnostic으로만
nih_cal = pd.read_csv(os.path.join(BASE, "gradcam_fb_calibration.csv"))
qF_nih, qB_nih = np.quantile(nih_cal["F"],0.20), np.quantile(nih_cal["B"],0.80)
res_zeroshot = []
for c in [0.7,0.8]:
    for name in ["Confidence","TAESAN"]:
        if name=="Confidence":
            tau = np.quantile(nih_cal["conf"],1-c); score = mimic["conf"]
        else:
            tau = np.quantile(taesan_score(nih_cal["conf"],nih_cal["F"],nih_cal["B"]),1-c)
            score = taesan_score(mimic["conf"],mimic["F"],mimic["B"])
        acc = score>=tau
        err = 1-mimic.loc[acc,"correct"].mean()
        seme = ((mimic["F"]<=qF_nih)|(mimic["B"]>=qB_nih))[acc].mean()
        res_zeroshot.append(dict(target_cov=c, selector=name, actual_cov=acc.mean(), error=err, seme=seme, n=int(acc.sum())))
pd.DataFrame(res_zeroshot).to_csv(os.path.join(OUT,"exp34_zeroshot_fixed.csv"), index=False)
print("\n[Diagnostic] Zero-shot (NIH-cal-fixed):")
print(pd.DataFrame(res_zeroshot).to_string(index=False))

# patient-disjoint internal calibration, 다중 seed
print("\n[Main] MIMIC patient-disjoint internal calibration (5 seeds):")
subjects = mimic["subject_id"].unique()
all_seed_results = []
for seed in range(5):
    rng = np.random.default_rng(seed)
    subj_shuf = subjects.copy(); rng.shuffle(subj_shuf)
    n_cal_subj = int(len(subj_shuf)*0.4)
    cal_subj = set(subj_shuf[:n_cal_subj])
    m_cal = mimic[mimic.subject_id.isin(cal_subj)]
    m_test = mimic[~mimic.subject_id.isin(cal_subj)]
    overlap = set(m_cal.subject_id) & set(m_test.subject_id)
    qF, qB = np.quantile(m_cal["F"],0.20), np.quantile(m_cal["B"],0.80)
    for c in [0.7,0.8]:
        for name in ["Confidence","TAESAN"]:
            if name=="Confidence":
                tau = np.quantile(m_cal["conf"],1-c); score = m_test["conf"]
            else:
                tau = np.quantile(taesan_score(m_cal["conf"],m_cal["F"],m_cal["B"]),1-c)
                score = taesan_score(m_test["conf"],m_test["F"],m_test["B"])
            acc = score>=tau
            if acc.sum()==0: continue
            err = 1-m_test.loc[acc,"correct"].mean()
            seme = ((m_test["F"]<=qF)|(m_test["B"]>=qB))[acc].mean()
            all_seed_results.append(dict(seed=seed, n_cal_patients=len(cal_subj), n_test_patients=len(subj_shuf)-len(cal_subj),
                                           patient_overlap=len(overlap), target_cov=c, selector=name,
                                           actual_cov=acc.mean(), error=err, seme=seme, n=int(acc.sum())))
df_seeds = pd.DataFrame(all_seed_results)
df_seeds.to_csv(os.path.join(OUT,"exp35_patient_disjoint_multiseed.csv"), index=False)
print(df_seeds.to_string(index=False))

print("\n[Summary across seeds] mean ± std:")
summary = df_seeds.groupby(["target_cov","selector"])[["actual_cov","error","seme"]].agg(["mean","std"])
print(summary)

# ============ #24/#25 재수정: Border/deletion calibration-fixed ============
print("\n"+"="*60, "\n#24/#25 (수정): Border/deletion calibration-fixed\n", "="*60)
bd_test = pd.read_csv(os.path.join(BASE, "border_deletion_robustness_raw.csv"))
bd_cal  = pd.read_csv(os.path.join(BASE, "border_deletion_robustness_calibration.csv"))
full_df = pd.read_pickle(os.path.join(BASE, "full_meta.pkl"))
gt_cols = [c for c in full_df.columns if c.startswith("gt_")]
bd_test_m = bd_test.merge(full_df[["image_id"]+gt_cols], on="image_id", how="left")
bd_test_m["correct"] = bd_test_m.apply(lambda r: int(r.get(f"gt_{r['top_pred_label']}",0)==1), axis=1)

print("\n[Border width robustness, calibration-fixed, alpha=0.7 beta=0.5 fixed]:")
res24 = []
F_default = "F_del10"
for w in [5,10,15,20,25]:
    B_col = f"B_w{w}"
    qF_cal, qB_cal = np.quantile(bd_cal[F_default],0.20), np.quantile(bd_cal[B_col],0.80)
    for c in [0.7,0.8]:
        for name in ["Confidence","TAESAN"]:
            if name=="Confidence":
                tau = np.quantile(bd_cal["conf"],1-c); score_test = bd_test_m["conf"]
            else:
                score_cal = bd_cal["conf"]+0.7*bd_cal[F_default]-0.5*bd_cal[B_col]
                tau = np.quantile(score_cal, 1-c)
                score_test = bd_test_m["conf"]+0.7*bd_test_m[F_default]-0.5*bd_test_m[B_col]
            acc = score_test >= tau
            if acc.sum()==0: continue
            err = 1-bd_test_m.loc[acc,"correct"].mean()
            seme = ((bd_test_m[F_default]<=qF_cal)|(bd_test_m[B_col]>=qB_cal))[acc].mean()
            res24.append(dict(border_width_pct=w, target_cov=c, selector=name, actual_cov=acc.mean(), error=err, seme=seme))
df24 = pd.DataFrame(res24)
df24.to_csv(os.path.join(OUT,"exp24_border_calibration_fixed.csv"), index=False)
print(df24.to_string(index=False))

print("\n[Deletion ratio robustness, calibration-fixed]:")
res25 = []
B_default = "B_w15"
for d in [5,10,15,20,30]:
    F_col = f"F_del{d}"
    qF_cal, qB_cal = np.quantile(bd_cal[F_col],0.20), np.quantile(bd_cal[B_default],0.80)
    for c in [0.7,0.8]:
        for name in ["Confidence","TAESAN"]:
            if name=="Confidence":
                tau = np.quantile(bd_cal["conf"],1-c); score_test = bd_test_m["conf"]
            else:
                score_cal = bd_cal["conf"]+0.7*bd_cal[F_col]-0.5*bd_cal[B_default]
                tau = np.quantile(score_cal, 1-c)
                score_test = bd_test_m["conf"]+0.7*bd_test_m[F_col]-0.5*bd_test_m[B_default]
            acc = score_test >= tau
            if acc.sum()==0: continue
            err = 1-bd_test_m.loc[acc,"correct"].mean()
            seme = ((bd_test_m[F_col]<=qF_cal)|(bd_test_m[B_default]>=qB_cal))[acc].mean()
            res25.append(dict(deletion_pct=d, target_cov=c, selector=name, actual_cov=acc.mean(), error=err, seme=seme))
df25 = pd.DataFrame(res25)
df25.to_csv(os.path.join(OUT,"exp25_deletion_calibration_fixed.csv"), index=False)
print(df25.to_string(index=False))

# ============ #31 재수정: ResNet50 calibration-fixed TAESAN 평가 ============
print("\n"+"="*60, "\n#31 (수정): ResNet50 calibration-fixed TAESAN 평가\n", "="*60)
rn_test = pd.read_csv(os.path.join(BASE, "resnet50_fb_test_sub5000.csv"))
rn_cal  = pd.read_csv(os.path.join(BASE, "resnet50_fb_cal_sub3000.csv"))
qF_rn, qB_rn = np.quantile(rn_cal["F"],0.20), np.quantile(rn_cal["B"],0.80)
res31 = []
for c in [0.7,0.8]:
    for name in ["Confidence","TAESAN"]:
        if name=="Confidence":
            tau = np.quantile(rn_cal["conf"],1-c); score = rn_test["conf"]
        else:
            tau = np.quantile(taesan_score(rn_cal["conf"],rn_cal["F"],rn_cal["B"]),1-c)
            score = taesan_score(rn_test["conf"],rn_test["F"],rn_test["B"])
        acc = score>=tau
        err = 1-rn_test.loc[acc,"correct"].mean()
        seme = ((rn_test["F"]<=qF_rn)|(rn_test["B"]>=qB_rn))[acc].mean()
        res31.append(dict(backbone="ResNet50", target_cov=c, selector=name, actual_cov=acc.mean(), error=err, seme=seme, n=int(acc.sum())))
df31 = pd.DataFrame(res31)
df31.to_csv(os.path.join(OUT,"exp31_resnet50_taesan.csv"), index=False)
print(df31.to_string(index=False))

# ============ #22 Grad-CAM++ ============
print("\n"+"="*60, "\n#22: Grad-CAM++ replication\n", "="*60)
if os.path.exists(os.path.join(BASE,"gradcampp_fb_test_sub5000.csv")):
    gpp_test = pd.read_csv(os.path.join(BASE, "gradcampp_fb_test_sub5000.csv"))
    gpp_cal  = pd.read_csv(os.path.join(BASE, "gradcampp_fb_cal_sub3000.csv"))
    gpp_test_m = gpp_test.merge(full_df[["image_id"]+gt_cols], on="image_id", how="left")
    gpp_test_m["correct"] = gpp_test_m.apply(lambda r: int(r.get(f"gt_{r['top_pred_label']}",0)==1), axis=1)
    qF_g, qB_g = np.quantile(gpp_cal["F"],0.20), np.quantile(gpp_cal["B"],0.80)
    res22 = []
    for c in [0.7,0.8]:
        for name in ["Confidence","TAESAN"]:
            if name=="Confidence":
                tau = np.quantile(gpp_cal["conf"],1-c); score = gpp_test_m["conf"]
            else:
                tau = np.quantile(taesan_score(gpp_cal["conf"],gpp_cal["F"],gpp_cal["B"]),1-c)
                score = taesan_score(gpp_test_m["conf"],gpp_test_m["F"],gpp_test_m["B"])
            acc = score>=tau
            err = 1-gpp_test_m.loc[acc,"correct"].mean()
            seme = ((gpp_test_m["F"]<=qF_g)|(gpp_test_m["B"]>=qB_g))[acc].mean()
            res22.append(dict(attribution="Grad-CAM++", target_cov=c, selector=name, error=err, seme=seme))
    pd.DataFrame(res22).to_csv(os.path.join(OUT,"exp22_gradcampp.csv"), index=False)
    print(pd.DataFrame(res22).to_string(index=False))
else:
    print("[스킵] gradcampp_fb_test_sub5000.csv 없음")

# ============ #26/#27 Random deletion seed / occlusion baseline robustness ============
print("\n"+"="*60, "\n#26/#27: Random deletion seed & occlusion baseline\n", "="*60)
if os.path.exists(os.path.join(BASE,"random_occlusion_robustness_raw.csv")):
    ro = pd.read_csv(os.path.join(BASE, "random_occlusion_robustness_raw.csv"))
    print("\n[#26] Random deletion seed variance (5 seeds):")
    seed_cols = [f"F_randseed{s}" for s in range(5)]
    print(ro[seed_cols].describe())
    per_image_std = ro[seed_cols].std(axis=1)
    print(f"\nPer-image F std across random seeds: mean={per_image_std.mean():.4f}, median={per_image_std.median():.4f}")
    rank_corrs = []
    for s1 in range(5):
        for s2 in range(s1+1,5):
            rank_corrs.append(ro[f"F_randseed{s1}"].corr(ro[f"F_randseed{s2}"], method="spearman"))
    print(f"Pairwise Spearman corr between seeds: mean={np.mean(rank_corrs):.4f}")

    print("\n[#27] Occlusion baseline (zero/mean/blur) comparison:")
    occ_cols = ["F_occ_zero","F_occ_mean","F_occ_blur"]
    print(ro[occ_cols].describe())
    for c1,c2 in [("F_occ_zero","F_occ_mean"),("F_occ_zero","F_occ_blur"),("F_occ_mean","F_occ_blur")]:
        corr = ro[c1].corr(ro[c2], method="spearman")
        print(f"  {c1} vs {c2}: Spearman={corr:.4f}")
    ro.to_csv(os.path.join(OUT,"exp26_27_random_occlusion.csv"), index=False)
else:
    print("[스킵] random_occlusion_robustness_raw.csv 없음")

# ============ #36 MIMIC HiResCAM ============
print("\n"+"="*60, "\n#36: MIMIC attribution robustness (HiResCAM)\n", "="*60)
if os.path.exists(os.path.join(BASE,"mimic_hirescam_fb.csv")):
    mh = pd.read_csv(os.path.join(BASE, "mimic_hirescam_fb.csv"))
    SHARED = ["Atelectasis","Cardiomegaly","Consolidation","Edema","Effusion","Pneumonia","Pneumothorax"]
    mh["correct"] = mh.apply(lambda r: int(r.get(f"gt_{r['top_pred_label']}",0)==1) if r["top_pred_label"] in SHARED else np.nan, axis=1)
    mh_eval = mh.dropna(subset=["correct"])
    print(f"MIMIC HiResCAM eligible (원래 top-pred 방식, 참고용): {len(mh_eval)}/{len(mh)}")
    print("주의: 이 파일은 shared-class 재정의 이전 버전 top-prediction 방식으로 계산됨 - 참고용 diagnostic만")
    mh_eval.to_csv(os.path.join(OUT,"exp36_mimic_hirescam_diagnostic.csv"), index=False)
else:
    print("[스킵] mimic_hirescam_fb.csv 없음")

print("\n"+"="*60, "\n전체 분석 완료. 결과: groupD_results/\n", "="*60)
