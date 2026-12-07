import pandas as pd, numpy as np, os

BASE = os.environ.get("TAESAN_ROOT", "./data") + "/taesan_rebuttal"
ro = pd.read_csv(os.path.join(BASE, "random_occlusion_robustness_raw.csv"))

# Law of total variance: Var(F) = E[Var(F|image)] + Var(E[F|image])
# within-image variance = 각 이미지의 5-seed 분산의 평균 (F_randseed_std가 SD이므로 제곱)
within_var = (ro["F_randseed_std"]**2).mean()
# between-image variance = 이미지별 평균 F(F_randseed_mean)의 전체 분산
between_var = ro["F_randseed_mean"].var(ddof=1)
total_var_approx = within_var + between_var

frac_seed = within_var / total_var_approx

print(f"Within-image variance (seed-induced, mean of per-image seed-variance): {within_var:.6f}")
print(f"Between-image variance (variance of per-image mean F):                 {between_var:.6f}")
print(f"Total variance (within+between):                                       {total_var_approx:.6f}")
print(f"\n분산 기준: seed로 인한 분산 비율 = {frac_seed:.4f} ({frac_seed*100:.1f}%)")

# 참고용: scale(SD) 기준 비율도 같이 제시 (해석 다름을 명시)
scale_ratio = ro["F_randseed_std"].mean() / ro["F_randseed_mean"].std()
print(f"\n[참고, scale 기준] mean(within-image SD) / SD(between-image mean) = {scale_ratio:.4f}")
print("-> 이건 variance decomposition이 아니라 '표준편차 스케일 비교'이므로 rebuttal에서 '분산의 X%'로 쓰면 안 됨")
print("-> 정확한 표현은 위 '분산 기준' 값을 사용")
