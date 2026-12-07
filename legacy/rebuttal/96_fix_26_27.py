import pandas as pd, numpy as np, os

BASE = os.environ.get("TAESAN_ROOT", "./data") + "/taesan_rebuttal"
OUT = os.path.join(BASE, "groupD_results")
os.makedirs(OUT, exist_ok=True)

ro = pd.read_csv(os.path.join(BASE, "random_occlusion_robustness_raw.csv"))
print(f"전체 {len(ro)}행")
print(ro.head())

print("\n=== #26: Random deletion seed variance (5 seeds, 이미 집계됨) ===")
print(ro[["F_randseed_mean","F_randseed_std"]].describe())
print(f"\n평균적인 seed 간 변동성(std): mean={ro['F_randseed_std'].mean():.4f}, median={ro['F_randseed_std'].median():.4f}")
# F 자체의 스케일 대비 seed variability 비율
f_scale = ro["F_randseed_mean"].std()
print(f"F 자체의 전체 분산(std): {f_scale:.4f}")
print(f"Seed-induced noise / F 분산 비율: {ro['F_randseed_std'].mean()/f_scale:.4f} (낮을수록 seed에 안정적)")

print("\n=== #27: Occlusion baseline (zero/mean/blur) 비교 ===")
occ_cols = ["F_fill_zero","F_fill_mean","F_fill_blur"]
print(ro[occ_cols].describe())
for c1,c2 in [("F_fill_zero","F_fill_mean"),("F_fill_zero","F_fill_blur"),("F_fill_mean","F_fill_blur")]:
    corr = ro[c1].corr(ro[c2], method="spearman")
    diff_mean = (ro[c1]-ro[c2]).mean()
    print(f"  {c1} vs {c2}: Spearman={corr:.4f}, mean diff={diff_mean:.4f}")

ro.to_csv(os.path.join(OUT,"exp26_27_random_occlusion_final.csv"), index=False)
print(f"\n저장: {OUT}/exp26_27_random_occlusion_final.csv")
print("\n완료.")
