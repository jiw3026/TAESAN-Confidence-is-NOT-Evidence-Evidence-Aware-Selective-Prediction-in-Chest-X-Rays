import pandas as pd, numpy as np, os
from scipy.stats import spearmanr, kendalltau

BASE = os.environ.get("TAESAN_ROOT", "./data") + "/taesan_rebuttal"
OUT = os.path.join(BASE, "groupD_results")
os.makedirs(OUT, exist_ok=True)

def taesan_score(conf,F,B,a=0.7,b=0.5): return conf + a*F - b*B

def top_k_jaccard(score_a, score_b, frac=0.8):
    n = len(score_a)
    k = int(n*frac)
    top_a = set(np.argsort(-score_a.values)[:k])
    top_b = set(np.argsort(-score_b.values)[:k])
    return len(top_a & top_b) / len(top_a | top_b)

print("=== #39-1: Border width 변화에 따른 ranking stability ===")
bd = pd.read_csv(os.path.join(BASE, "border_deletion_robustness_raw.csv"))
F_default = "F_del10"
res1 = []
widths = [5,10,15,20,25]
for i in range(len(widths)):
    for j in range(i+1, len(widths)):
        s_i = taesan_score(bd["conf"], bd[F_default], bd[f"B_w{widths[i]}"])
        s_j = taesan_score(bd["conf"], bd[F_default], bd[f"B_w{widths[j]}"])
        rho, _ = spearmanr(s_i, s_j)
        tau, _ = kendalltau(s_i, s_j)
        jac = top_k_jaccard(s_i, s_j, 0.8)
        res1.append(dict(w1=widths[i], w2=widths[j], spearman=rho, kendall=tau, jaccard_top80=jac))
df1 = pd.DataFrame(res1)
print(df1.to_string(index=False))
print(f"평균 Spearman: {df1['spearman'].mean():.4f}, 평균 Jaccard(top80%): {df1['jaccard_top80'].mean():.4f}")

print("\n=== #39-2: Deletion ratio 변화에 따른 ranking stability ===")
B_default = "B_w15"
res2 = []
dels = [5,10,15,20,30]
for i in range(len(dels)):
    for j in range(i+1, len(dels)):
        s_i = taesan_score(bd["conf"], bd[f"F_del{dels[i]}"], bd[B_default])
        s_j = taesan_score(bd["conf"], bd[f"F_del{dels[j]}"], bd[B_default])
        rho, _ = spearmanr(s_i, s_j)
        jac = top_k_jaccard(s_i, s_j, 0.8)
        res2.append(dict(d1=dels[i], d2=dels[j], spearman=rho, jaccard_top80=jac))
df2 = pd.DataFrame(res2)
print(df2.to_string(index=False))
print(f"평균 Spearman: {df2['spearman'].mean():.4f}, 평균 Jaccard(top80%): {df2['jaccard_top80'].mean():.4f}")

print("\n=== #39-3: Attribution method 변화에 따른 ranking stability (matched subset) ===")
gc_test = pd.read_csv(os.path.join(BASE,"gradcam_fb_test.csv"))
hr_test = pd.read_csv(os.path.join(BASE,"hirescam_fb_test_sub5000.csv"))
gp_test = pd.read_csv(os.path.join(BASE,"gradcampp_fb_test_sub5000.csv"))

common = set(gc_test.image_id) & set(hr_test.image_id) & set(gp_test.image_id)
gc_m = gc_test[gc_test.image_id.isin(common)].sort_values("image_id").reset_index(drop=True)
hr_m = hr_test[hr_test.image_id.isin(common)].sort_values("image_id").reset_index(drop=True)
gp_m = gp_test[gp_test.image_id.isin(common)].sort_values("image_id").reset_index(drop=True)
print(f"3-way matched subset: {len(common)}")

s_gc = taesan_score(gc_m["conf"], gc_m["F"], gc_m["B"])
s_hr = taesan_score(hr_m["conf"], hr_m["F"], hr_m["B"])
s_gp = taesan_score(gp_m["conf"], gp_m["F"], gp_m["B"])

res3 = []
for name1, s1 in [("GradCAM",s_gc),("HiResCAM",s_hr),("GradCAM++",s_gp)]:
    for name2, s2 in [("GradCAM",s_gc),("HiResCAM",s_hr),("GradCAM++",s_gp)]:
        if name1 < name2:
            rho, _ = spearmanr(s1, s2)
            jac = top_k_jaccard(s1, s2, 0.8)
            res3.append(dict(attr1=name1, attr2=name2, spearman=rho, jaccard_top80=jac))
df3 = pd.DataFrame(res3)
print(df3.to_string(index=False))

print("\n=== #39-4: Random deletion seed 변화에 따른 ranking stability ===")
ro = pd.read_csv(os.path.join(BASE, "random_occlusion_robustness_raw.csv"))
# F_randseed_mean/std만 있어서 개별 seed 재현 불가 -> mean 기준 vs mean+-std로 근사 비교
s_center = taesan_score(ro["conf"], ro["F_randseed_mean"], np.nan)  # B 없음, F만으로 근사
print("주의: 개별 seed의 F가 저장 안 되어 있어 정확한 pairwise 비교는 불가.")
print(f"F_randseed_std/F_randseed_mean 비율(변동계수) 평균: {(ro['F_randseed_std']/ro['F_randseed_mean'].abs()).replace([np.inf,-np.inf],np.nan).mean():.4f}")
print("(exp97의 분산분해 결과가 이 항목의 핵심 근거로 대체됨)")

# 결과 저장
df1.to_csv(os.path.join(OUT,"exp39_border_stability.csv"), index=False)
df2.to_csv(os.path.join(OUT,"exp39_deletion_stability.csv"), index=False)
df3.to_csv(os.path.join(OUT,"exp39_attribution_stability.csv"), index=False)
print(f"\n완료. 결과: {OUT}/exp39_*.csv")
