import pandas as pd, numpy as np, os

BASE = os.environ.get("TAESAN_ROOT", "./data") + "/taesan_rebuttal"
OUT = os.path.join(BASE, "groupE_results")

def taesan(conf,F,B,a=0.7,b=0.5): return conf+a*F-b*B

rows = []
for name, test_path, cal_path in [
    ("EfficientNet-B0", "efficientnet_fb_test_sub5000.csv", "efficientnet_fb_cal_sub3000.csv"),
    ("DenseNet-seed123", "seed123_fb_test_sub5000.csv", "seed123_fb_cal_sub3000.csv"),
    ("DenseNet-seed777", "seed777_fb_test_sub5000.csv", "seed777_fb_cal_sub3000.csv"),
]:
    test = pd.read_csv(os.path.join(BASE, test_path))
    cal  = pd.read_csv(os.path.join(BASE, cal_path))
    qF, qB = np.quantile(cal["F"],0.20), np.quantile(cal["B"],0.80)
    for c in [0.7,0.8]:
        for sel in ["Confidence","TAESAN"]:
            if sel=="Confidence":
                tau = np.quantile(cal["conf"],1-c); score = test["conf"]
            else:
                tau = np.quantile(taesan(cal["conf"],cal["F"],cal["B"]),1-c)
                score = taesan(test["conf"],test["F"],test["B"])
            acc = score>=tau
            err = 1-test.loc[acc,"correct"].mean()
            seme = ((test["F"]<=qF)|(test["B"]>=qB))[acc].mean()
            rows.append(dict(model=name, target_cov=c, selector=sel,
                              actual_cov=acc.mean(), error=err, seme=seme, n=int(acc.sum())))

df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT,"exp32_33_efficientnet_seeds.csv"), index=False)
print(df.to_string(index=False))

print("\n=== Confidence 대비 TAESAN 변화(pp) 요약 ===")
piv_err = df.pivot_table(index=["model","target_cov"], columns="selector", values="error")
piv_seme = df.pivot_table(index=["model","target_cov"], columns="selector", values="seme")
summary = pd.DataFrame({
    "derr_pp": (piv_err["TAESAN"]-piv_err["Confidence"])*100,
    "dseme_pp": (piv_seme["TAESAN"]-piv_seme["Confidence"])*100,
})
print(summary)
summary.to_csv(os.path.join(OUT,"exp32_33_summary.csv"))
