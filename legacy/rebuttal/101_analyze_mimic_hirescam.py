import pandas as pd, numpy as np, os

BASE = os.environ.get("TAESAN_ROOT", "./data") + "/taesan_rebuttal"
OUT = os.path.join(BASE, "groupD_results")

def taesan_score(conf,F,B,a=0.7,b=0.5): return conf + a*F - b*B

mh = pd.read_csv(os.path.join(BASE, "mimic_hirescam_fixed_fb.csv"))
print(f"전체: {len(mh)}, 고유 subject_id: {mh['subject_id'].nunique()}")

print("\n=== #36: MIMIC + HiResCAM, patient-disjoint calibration (5 seeds) ===")
subjects = mh["subject_id"].unique()
all_res = []
for seed in range(5):
    rng = np.random.default_rng(seed)
    subj_shuf = subjects.copy(); rng.shuffle(subj_shuf)
    n_cal = int(len(subj_shuf)*0.4)
    cal_subj = set(subj_shuf[:n_cal])
    m_cal = mh[mh.subject_id.isin(cal_subj)]
    m_test = mh[~mh.subject_id.isin(cal_subj)]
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
            all_res.append(dict(seed=seed, target_cov=c, selector=name,
                                  actual_cov=acc.mean(), error=err, seme=seme, n=int(acc.sum())))
df = pd.DataFrame(all_res)
df.to_csv(os.path.join(OUT,"exp36_mimic_hirescam_patient_disjoint.csv"), index=False)
print(df.to_string(index=False))

print("\n[Summary across seeds] mean ± std:")
summary = df.groupby(["target_cov","selector"])[["actual_cov","error","seme"]].agg(["mean","std"])
print(summary)
