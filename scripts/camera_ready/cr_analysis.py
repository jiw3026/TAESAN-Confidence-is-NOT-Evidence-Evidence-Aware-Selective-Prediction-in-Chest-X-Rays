import os, json, glob, traceback, warnings
import numpy as np, pandas as pd
from scipy import stats
warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

BASE = os.environ.get("TAESAN_ROOT", "./data") + "/taesan_rebuttal"
R = lambda f: os.path.join(BASE, f)
OUT = R("camera_ready"); FIG = os.path.join(OUT, "figs"); os.makedirs(FIG, exist_ok=True)
SUM = open(os.path.join(OUT, "SUMMARY.txt"), "w")
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); SUM.write(s + "\n"); SUM.flush()
def section(name):
    def deco(fn):
        def run():
            log("\n" + "=" * 78 + f"\n[{name}]\n" + "=" * 78)
            try: fn()
            except Exception: log("!! SECTION FAILED\n" + traceback.format_exc())
        return run
    return deco

NB = 2000; COVS = [0.7, 0.8]
GRID_A = [0.0, 0.1, 0.3, 0.5, 0.7, 1.0]; GRID_B = [0.0, 0.05, 0.1, 0.3, 0.5]
H = {}  # headline numbers

# ---------------- data ----------------
CLASSES = json.load(open(R("classes.json")))
meta = pd.read_pickle(R("full_meta.pkl"))
VIEW = [c for c in meta.columns if "view" in c.lower()][0]
GT = [f"gt_{c}" for c in CLASSES]
assert all(g in meta.columns for g in GT), "gt_ columns missing"
CIDX = {c: i for i, c in enumerate(CLASSES)}
log("meta cols:", meta.columns.tolist(), "| VIEW col:", VIEW)

def attach(df):
    if "correct" in df.columns: df = df.rename(columns={"correct": "correct_saved"})
    df = df.merge(meta[["image_id", "patient_id", VIEW, "finding_labels"] + GT], on="image_id", how="left")
    lab = df["top_pred_label"].astype(str).map(lambda l: l if l in CIDX else l.replace(" ", "_"))
    k = lab.map(CIDX)
    if k.isna().any(): log("WARN unmapped labels:", lab[k.isna()].unique()[:10])
    G = df[GT].values
    df["correct"] = G[np.arange(len(df)), k.fillna(0).astype(int).values].astype(float)
    df["pos_any"] = (G.sum(1) > 0).astype(int)
    df["is_nf"] = (df["finding_labels"].astype(str) == "No Finding").astype(int)
    df["is_ap"] = (df[VIEW].astype(str).str.upper() == "AP").astype(int)
    if "correct_saved" in df.columns:
        log(f"  correct vs saved agreement: {(df.correct == df.correct_saved).mean():.4f}")
    if df.patient_id.isna().any(): log("WARN rows without meta:", int(df.patient_id.isna().sum()))
    if "F" in df.columns and "B" in df.columns: df["cem"] = ((df.F < 0) | (df.B > 0.3)).astype(int)
    return df

def tscore(d, a, b): return d["conf"].values + a * d["F"].values - b * d["B"].values
def qthr(cal, pf=20, pb=20): return (np.quantile(cal.F, pf / 100), np.quantile(cal.B, 1 - pb / 100))
def semef(d, q): return ((d.F.values <= q[0]) | (d.B.values >= q[1])).astype(float)
def acc_topk(s, k):
    m = np.zeros(len(s), bool); m[np.argsort(-np.asarray(s), kind="stable")[:k]] = True; return m
def acc_eq(s, c): return acc_topk(s, int(round(c * len(s))))
def tau_of(s_cal, c): return np.quantile(s_cal, 1 - c)
def ev(m, d, sem):
    m = np.asarray(m, bool); n = int(m.sum())
    if n == 0: return dict(cov=0, n=0, err=np.nan, seme=np.nan, cem=np.nan)
    return dict(cov=m.mean(), n=n, err=1 - d["correct"].values[m].mean(), seme=sem[m].mean(),
                cem=d["cem"].values[m].mean() if "cem" in d.columns else np.nan)

def select_w(cal, c=0.8):
    q = qthr(cal); sem = semef(cal, q); cor = cal.correct.values
    m0 = acc_eq(cal.conf.values, c); e0 = 1 - cor[m0].mean(); s0 = sem[m0].mean()
    rows = []
    for a in GRID_A:
        for b in GRID_B:
            if a == 0 and b == 0: continue
            m = acc_eq(tscore(cal, a, b), c)
            rows.append(dict(alpha=a, beta=b, dErr=e0 - (1 - cor[m].mean()), dSEME=s0 - sem[m].mean()))
    Rw = pd.DataFrame(rows); key = ["dSEME", "alpha", "beta"]; asc = [False, True, True]
    ok = Rw[Rw.dErr >= -1e-12]
    bal = ok.sort_values(key, ascending=asc).iloc[0] if len(ok) else pd.Series(dict(alpha=0.0, beta=0.0))
    evi = Rw.sort_values(key, ascending=asc).iloc[0]
    return (float(bal.alpha), float(bal.beta)), (float(evi.alpha), float(evi.beta)), Rw, len(ok) > 0

def cboot(pid, nums, dens, B=NB, seed=0):
    codes = pd.factorize(pd.Series(pid))[0]; P = codes.max() + 1
    Ns = np.stack([np.bincount(codes, weights=np.asarray(n, float), minlength=P) for n in nums])
    Ds = np.stack([np.bincount(codes, weights=np.asarray(x, float), minlength=P) for x in dens])
    rng = np.random.default_rng(seed); out = np.empty((B, len(nums)))
    for i in range(0, B, 250):
        W = rng.multinomial(P, np.full(P, 1 / P), size=min(250, B - i)).astype(float)
        out[i:i + W.shape[0]] = (W @ Ns.T) / np.maximum(W @ Ds.T, 1e-12)
    return out
def ci(x): return np.nanpercentile(x, [2.5, 97.5])
def boot_delta(d, m_ref, m_new, sem, B=NB):
    mr, mn = np.asarray(m_ref, float), np.asarray(m_new, float); wr = 1 - d.correct.values
    bt = cboot(d.patient_id.values, [mr * wr, mn * wr, mr * sem, mn * sem], [mr, mn, mr, mn], B)
    pe = wr[mr > 0].mean() - wr[mn > 0].mean(); ps = sem[mr > 0].mean() - sem[mn > 0].mean()
    return pe, ci(bt[:, 0] - bt[:, 1]), ps, ci(bt[:, 2] - bt[:, 3])
def cluster_idx_boot(pid, B=1000, seed=0):
    codes = pd.factorize(pd.Series(pid))[0]; P = codes.max() + 1
    groups = [np.where(codes == p)[0] for p in range(P)]; rng = np.random.default_rng(seed)
    for _ in range(B): yield np.concatenate([groups[p] for p in rng.integers(0, P, P)])
def f4(x): return f"{x:+.4f}"

log("\n[LOAD] FINAL DenseNet121 Grad-CAM features")
test = attach(pd.read_csv(R("gradcam_fb_test.csv")))
cal = attach(pd.read_csv(R("gradcam_fb_calibration.csv")))
log(f"test={len(test)} imgs / {test.patient_id.nunique()} patients (AP={test.is_ap.sum()}, PA={len(test)-test.is_ap.sum()}) | "
    f"cal={len(cal)} imgs / {cal.patient_id.nunique()} patients  [원고 표기: cal 13,103 → 구 split]")
CAL_BAL, CAL_EVI, WGRID, has_bal = select_w(cal)
BAL, EVI = (0.7, 0.5), (1.0, 0.5)  # pre-specified in original study; NOT re-tuned on FINAL
Q_CAL, Q_TEST = qthr(cal), qthr(test)
WGRID.to_csv(os.path.join(OUT, "S0_weight_selection_on_cal.csv"), index=False)
log(f"[MAIN] pre-specified Balanced={BAL}, Evidence={EVI} | [SENS] re-selected on FINAL cal: Balanced={CAL_BAL} (constraint ok={has_bal}), Evidence={CAL_EVI}")
log(f"SEME thresholds: cal q_F={Q_CAL[0]:.4f} q_B={Q_CAL[1]:.4f} | test q_F={Q_TEST[0]:.4f} q_B={Q_TEST[1]:.4f}")
H.update(BAL=BAL, EVI=EVI, Q_CAL=Q_CAL, Q_TEST=Q_TEST)
CTX = {}

def build_selectors(d, c):
    from sklearn.linear_model import LogisticRegression
    def ent(x):
        p = np.clip(x.conf.values, 1e-6, 1 - 1e-6); return -(p * np.log(p) + (1 - p) * np.log(1 - p))
    S = {"Confidence": d.conf.values, "Top-label Entropy": -ent(d),
         "Regime-aware": d.groupby(VIEW)["conf"].rank(pct=True).values}
    feats = lambda x: np.c_[x.conf.values, ent(x), x.is_ap.values]
    S["RiskPred-conf"] = LogisticRegression(max_iter=2000).fit(feats(c), c.correct.values).predict_proba(feats(d))[:, 1]
    perm = np.random.default_rng(2).permutation(len(d))
    S["TAESAN-Shuffled"] = d.conf.values + BAL[0] * d.F.values[perm] - BAL[1] * d.B.values[perm]
    S["FaithGap-only†"] = d.F.values; S["Border-only†"] = -d.B.values
    S["DropTop-only†"] = d.delta_top.values; S["Evidence-only†"] = d.F.values - d.B.values
    S["TAESAN-Balanced"] = tscore(d, *BAL); S["TAESAN-Evidence"] = tscore(d, *EVI)
    S["TAESAN-Bal(cal-reselected)"] = tscore(d, *CAL_BAL); S["TAESAN-Evi(cal-reselected)"] = tscore(d, *CAL_EVI)
    return S

GRID_COV = np.round(np.arange(0.10, 1.0001, 0.01), 2)
def rc_curve(s, d, sem):
    o = np.argsort(-np.asarray(s), kind="stable"); cw = np.cumsum((1 - d.correct.values)[o]); cs = np.cumsum(sem[o])
    ks = np.maximum(1, np.round(GRID_COV * len(s)).astype(int)); return cw[ks - 1] / ks, cs[ks - 1] / ks

# ======================================================================
@section("S0  Protocol A (equal coverage): Table 1 / Fig 2 / Fig 3 / 5.3–5.7 재생성")
def s0():
    S = build_selectors(test, cal); CTX["S"] = S
    rows = []
    for qn, q in [("cal", Q_CAL), ("test", Q_TEST)]:
        sem = semef(test, q)
        for c in COVS:
            r0 = ev(acc_eq(S["Confidence"], c), test, sem)
            for name, s in S.items():
                r = ev(acc_eq(s, c), test, sem)
                rows.append(dict(seme_thr_src=qn, cov=c, method=name, n=r["n"], err=r["err"], dErr=r0["err"] - r["err"],
                                 seme=r["seme"], dSEME=r0["seme"] - r["seme"], cem=r["cem"]))
    T = pd.DataFrame(rows); T.to_csv(os.path.join(OUT, "S0_table1_equal_coverage.csv"), index=False); CTX["T"] = T
    log("부호 규약: dErr = Err(Conf) − Err(method), dSEME = SEME(Conf) − SEME(method)  (양수 = 개선)")
    log("원고(구 모델) @80: Conf .599/.325  Bal .598/.270  Evi .601/.265 | @70: Conf .568/.322  Bal .570/.261  Evi .574/.244")
    for qn in ["cal", "test"]:
        for c in COVS:
            sub = T[(T.seme_thr_src == qn) & (T["cov"] == c)][["method", "err", "dErr", "seme", "dSEME", "cem"]]
            log(f"\n-- Table 1 | SEME thresholds from {qn} | coverage {c:.0%} --\n" + sub.round(4).to_string(index=False))
    log("\n-- Patient-level bootstrap (2000) --")
    for qn, q in [("cal", Q_CAL), ("test", Q_TEST)]:
        sem = semef(test, q)
        for c in COVS:
            mc = acc_eq(S["Confidence"], c)
            for name in ["TAESAN-Balanced", "TAESAN-Evidence"]:
                pe, ce, ps, cs = boot_delta(test, mc, acc_eq(S[name], c), sem)
                log(f"[{qn}] @{c:.0%} {name:16s} vs Conf: dErr={f4(pe)} [{f4(ce[0])},{f4(ce[1])}]  dSEME={f4(ps)} [{f4(cs[0])},{f4(cs[1])}]")
                H[f"boot_{qn}_{int(c*100)}_{name}"] = dict(dErr=pe, dErr_ci=list(ce), dSEME=ps, dSEME_ci=list(cs))
            pe, ce, ps, cs = boot_delta(test, acc_eq(S["TAESAN-Shuffled"], c), acc_eq(S["TAESAN-Balanced"], c), sem)
            log(f"[{qn}] @{c:.0%} Balanced vs Shuffled: dSEME={f4(ps)} [{f4(cs[0])},{f4(cs[1])}]")
    sem = semef(test, Q_CAL); curves = {}
    log("\n-- AURC (coverage 0.10–1.00, SEME thr = cal) --")
    for name in ["Confidence", "TAESAN-Balanced", "TAESAN-Evidence", "TAESAN-Shuffled"]:
        e, s = rc_curve(S[name], test, sem); curves[name] = (e, s)
        log(f"{name:16s} AURC-error={e.mean():.4f}  AURC-Severe={s.mean():.4f}")
    CTX["curves"] = curves
    pd.DataFrame({"coverage": GRID_COV, **{f"{k}_err": v[0] for k, v in curves.items()},
                  **{f"{k}_seme": v[1] for k, v in curves.items()}}).to_csv(os.path.join(OUT, "S0_rc_curves.csv"), index=False)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for k, (e, s) in curves.items():
        ls = "--" if "Shuffled" in k else "-"; ax[0].plot(GRID_COV, e, ls, label=k); ax[1].plot(GRID_COV, s, ls, label=k)
    ax[0].set(xlabel="Coverage", ylabel="Accepted top-label error", title="(a) Error risk–coverage")
    ax[1].set(xlabel="Coverage", ylabel="SEME", title="(b) SEME risk–coverage"); ax[1].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "fig3_rc_curves.pdf")); plt.close()
    sub = T[(T.seme_thr_src == "cal") & (T["cov"] == 0.8)]
    fig, ax = plt.subplots(figsize=(5.4, 4.3))
    for _, r in sub.iterrows():
        n = r.method
        st = (dict(marker="*", s=180, c="tab:blue", edgecolor="k") if n.startswith("TAESAN-") and "Shuffled" not in n else
              dict(marker="x", s=70, c="tab:red") if "Shuffled" in n else
              dict(marker="^", s=55, c="tab:orange") if "†" in n else dict(marker="o", s=50, c="gray"))
        ax.scatter(r.err, r.seme, **st); ax.annotate(n, (r.err, r.seme), fontsize=7, xytext=(4, 3), textcoords="offset points")
    ax.set(xlabel="Accepted top-label error", ylabel="SEME", title="Error–SEME @80% equal coverage")
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "fig2_pareto80.pdf")); plt.close()
    log("\n-- Redundancy (5.6) --")
    log(f"r(conf,F)={np.corrcoef(test.conf, test.F)[0,1]:.3f}  r(conf,B)={np.corrcoef(test.conf, test.B)[0,1]:.3f}")
    for qn, q in [("cal", Q_CAL), ("test", Q_TEST)]:
        sm = semef(test, q); top = test.conf.values >= np.quantile(test.conf, 0.8)
        qs = pd.qcut(test.conf, 4, labels=False)
        log(f"[{qn}] top-conf quintile SEME={sm[top].mean():.3f} (n={top.sum()}) | quartile SEME Q1..Q4=" +
            " ".join(f"{sm[qs.values == i].mean():.3f}" for i in range(4)))
    log("\n-- Weight sensitivity (test, Protocol A @80, thr=cal) --")
    m0 = acc_eq(test.conf.values, 0.8); e0 = 1 - test.correct.values[m0].mean(); s0 = sem[m0].mean(); W = []
    for a in GRID_A:
        for b in GRID_B:
            if a == 0 and b == 0: continue
            m = acc_eq(tscore(test, a, b), 0.8)
            W.append(dict(alpha=a, beta=b, dErr=e0 - (1 - test.correct.values[m].mean()), dSEME=s0 - sem[m].mean()))
    W = pd.DataFrame(W); W.to_csv(os.path.join(OUT, "S0_weight_sensitivity_test.csv"), index=False)
    log(f"{(W.dSEME > 0).sum()}/{len(W)} non-identity configs reduce SEME; {((W.dErr >= 0) & (W.dSEME > 0)).sum()}/{len(W)} balanced"
        f"  (원고 '96.7% of 30'은 identity α=β=0 포함 → 표현 수정 필요)")
    log("\n-- SEME threshold sensitivity (Balanced @80, q from cal) --"); TS = []
    for pf in [10, 15, 20, 25, 30]:
        for pb in [10, 15, 20, 25, 30]:
            sm = semef(test, qthr(cal, pf, pb)); mb = acc_eq(S["TAESAN-Balanced"], 0.8)
            TS.append(dict(F_pct=pf, B_pct=pb, dSEME=sm[m0].mean() - sm[mb].mean()))
    TS = pd.DataFrame(TS); TS.to_csv(os.path.join(OUT, "S0_seme_threshold_sensitivity.csv"), index=False)
    log(f"{(TS.dSEME > 0).sum()}/25 positive; range [{TS.dSEME.min():.4f}, {TS.dSEME.max():.4f}]")
    log("\n-- Component ablation @80 --")
    for nm, (a, b) in [("conf+αF", (BAL[0], 0)), ("conf−βB", (0, BAL[1])), ("full", BAL)]:
        m = acc_eq(tscore(test, a, b), 0.8); r = ev(m, test, sem)
        log(f"{nm:8s} dErr={f4(e0 - r['err'])} dSEME={f4(s0 - r['seme'])}")
    mc, mb, ms = acc_eq(S["Confidence"], .8), acc_eq(S["TAESAN-Balanced"], .8), acc_eq(S["TAESAN-Shuffled"], .8)
    wrong = test.correct.values == 0; nC = mc.sum()
    a1 = (mc & ~mb & wrong & (sem > 0)).sum(); a2 = (mc & mb & ~wrong & (sem == 0)).sum(); a3 = (mc & ms & ~mb & wrong).sum()
    log(f"\n-- Category prevalence (among {nC} conf-accepted) -- TAESAN-rejected wrong severe: {a1} ({a1/nC:.1%}) | "
        f"both-accepted correct non-severe: {a2} ({a2/nC:.1%}) | shuffled-acc & TAESAN-rej wrong: {a3} ({a3/nC:.1%})")
s0()

# ======================================================================
@section("A3  Pathology-positive subset (high absolute error 방어)")
def a3():
    S = CTX["S"]; sem = semef(test, Q_CAL); rows = []
    log(f"test: pathology-positive={test.pos_any.sum()} ({test.pos_any.mean():.1%}), No Finding={test.is_nf.sum()}")
    for c in COVS:
        mc = acc_eq(S["Confidence"], c)
        for name in ["Confidence", "TAESAN-Balanced", "TAESAN-Evidence"]:
            m = acc_eq(S[name], c); pos = m & (test.pos_any.values == 1); nf = m & (test.is_nf.values == 1)
            rows.append(dict(cov=c, method=name, err_all=1 - test.correct.values[m].mean(),
                             err_pos=1 - test.correct.values[pos].mean(), seme_pos=sem[pos].mean(),
                             share_NoFinding_in_accepted=nf.sum() / m.sum(), n_pos_accepted=pos.sum()))
    D = pd.DataFrame(rows); D.to_csv(os.path.join(OUT, "A3_pathology_positive.csv"), index=False); log(D.round(4).to_string(index=False))
a3()

# ======================================================================
@section("AP/PA diagnostic (Fig 4)  — FINAL 기준 재생성 + TAESAN 적용 시 gap")
def apdx():
    S = CTX["S"]; nf = test.is_nf.values == 1; ap = test.is_ap.values == 1; d = test[nf]
    a = d.is_ap.values.astype(float)
    bt = cboot(d.patient_id.values, [d.conf.values * a, d.conf.values * (1 - a)], [a, 1 - a])
    gap = d.conf[a == 1].mean() - d.conf[a == 0].mean(); g = ci(bt[:, 0] - bt[:, 1])
    log(f"No Finding n={nf.sum()} (AP={int(a.sum())}, PA={int((1-a).sum())}) | mean conf AP={d.conf[a==1].mean():.3f} PA={d.conf[a==0].mean():.3f} "
        f"gap={gap:.4f} [{g[0]:.4f},{g[1]:.4f}]  [원고 0.057 [0.040,0.073]]")
    rows = []
    for c in [0.9, 0.8, 0.7, 0.5]:
        for name in ["Confidence", "TAESAN-Balanced"]:
            m = acc_eq(S[name], c)
            rows.append(dict(cov=c, selector=name, AP_NF_accept=m[nf & ap].mean(), PA_NF_accept=m[nf & ~ap].mean(),
                             gap=m[nf & ap].mean() - m[nf & ~ap].mean()))
    D = pd.DataFrame(rows); D.to_csv(os.path.join(OUT, "APPA_acceptance.csv"), index=False); log(D.round(4).to_string(index=False))
    m50 = acc_eq(S["Confidence"], 0.5)
    for v, mask in [("PA", nf & ~ap), ("AP", nf & ap)]:
        vc = test.loc[mask & m50, "top_pred_label"].value_counts(normalize=True).head(6)
        log(f"{v} accepted@50 NF top-pred classes: " + ", ".join(f"{k} {x:.1%}" for k, x in vc.items()))
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].hist(d.conf[a == 0], 50, alpha=.6, density=True, label="PA"); ax[0].hist(d.conf[a == 1], 50, alpha=.6, density=True, label="AP")
    ax[0].set(xlabel="Top-label confidence", title="(a) No Finding confidence by view"); ax[0].legend()
    cc = D[D.selector == "Confidence"]; x = np.arange(len(cc))
    ax[1].bar(x - .2, cc.PA_NF_accept, .4, label="PA"); ax[1].bar(x + .2, cc.AP_NF_accept, .4, label="AP")
    ax[1].set_xticks(x); ax[1].set_xticklabels([f"{c:.0%}" for c in cc["cov"]]); ax[1].set(title="(b) NF acceptance (Confidence)"); ax[1].legend()
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "fig4_appa.pdf")); plt.close()
apdx()

# ======================================================================
@section("S2  Protocol B (calibration-fixed) sweep 50–90% + matched-actual-coverage + drift 진단")
def s2():
    sem = semef(test, Q_CAL)
    scal = {"Confidence": cal.conf.values, "TAESAN-Balanced": tscore(cal, *BAL), "TAESAN-Evidence": tscore(cal, *EVI)}
    stst = {"Confidence": test.conf.values, "TAESAN-Balanced": tscore(test, *BAL), "TAESAN-Evidence": tscore(test, *EVI)}
    rows = []
    for c in [0.5, 0.6, 0.7, 0.8, 0.9]:
        for name in scal:
            m = stst[name] >= tau_of(scal[name], c); r = ev(m, test, sem)
            rm = ev(acc_topk(test.conf.values, int(m.sum())), test, sem)
            rows.append(dict(target=c, method=name, actual_cov=r["cov"], drift=r["cov"] - c, err=r["err"], seme=r["seme"],
                             conf_at_same_cov_err=rm["err"], conf_at_same_cov_seme=rm["seme"],
                             dErr_matched=rm["err"] - r["err"], dSEME_matched=rm["seme"] - r["seme"]))
    D = pd.DataFrame(rows); D.to_csv(os.path.join(OUT, "S2_calibration_fixed_sweep.csv"), index=False)
    log("dErr/dSEME_matched = Confidence(test에서 같은 실제 coverage로 top-k) − method  → coverage 차이 교란 제거")
    log(D.round(4).to_string(index=False))
    pids = cal.patient_id.unique().copy(); np.random.default_rng(1).shuffle(pids)
    tune = cal[cal.patient_id.isin(pids[:len(pids) // 2])]; thr = cal[~cal.patient_id.isin(pids[:len(pids) // 2])]
    b2, e2, _, _ = select_w(tune); q2 = qthr(thr); sem2 = semef(test, q2); rows = []
    for c in [0.7, 0.8]:
        mc = test.conf.values >= tau_of(thr.conf.values, c); mb = tscore(test, *b2) >= tau_of(tscore(thr, *b2), c)
        rc, rb = ev(mc, test, sem2), ev(mb, test, sem2); rm = ev(acc_topk(test.conf.values, int(mb.sum())), test, sem2)
        rows.append(dict(target=c, nested_alpha_beta=b2, conf_cov=rc["cov"], conf_err=rc["err"], conf_seme=rc["seme"],
                         taesan_cov=rb["cov"], taesan_err=rb["err"], taesan_seme=rb["seme"],
                         dErr_matched=rm["err"] - rb["err"], dSEME_matched=rm["seme"] - rb["seme"]))
    N = pd.DataFrame(rows); N.to_csv(os.path.join(OUT, "S2_nested.csv"), index=False); log("\n-- Nested --\n" + N.round(4).to_string(index=False))
    ks = stats.ks_2samp(cal.conf, test.conf)
    log(f"\n-- Drift diagnostics (cal vs test) -- mean conf {cal.conf.mean():.4f} vs {test.conf.mean():.4f} | KS D={ks.statistic:.4f} p={ks.pvalue:.2e} | "
        f"AP frac {cal.is_ap.mean():.3f} vs {test.is_ap.mean():.3f} | pos frac {cal.pos_any.mean():.3f} vs {test.pos_any.mean():.3f} | "
        f"NF frac {cal.is_nf.mean():.3f} vs {test.is_nf.mean():.3f}")
    p = R("groupB_results/exp01_calibration_only.csv")
    if os.path.exists(p): log("\n-- rebuttal exp01 (cross-check) --\n" + pd.read_csv(p).round(4).to_string(index=False))
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.8)); cv = CTX["curves"]
    for name, mk in [("Confidence", "o"), ("TAESAN-Balanced", "s")]:
        sub = D[D.method == name]; ax[0].plot(sub.target, sub.actual_cov, mk + "-", label=name)
        ax[1].plot(GRID_COV, cv[name][1], label=f"{name} (equal-coverage curve)")
        ax[1].scatter(sub.actual_cov, sub.seme, marker=mk, edgecolor="k", zorder=3, label=f"{name} (cal-fixed points)")
    ax[0].plot([.5, .9], [.5, .9], "k:", lw=1); ax[0].set(xlabel="Target coverage", ylabel="Actual test coverage", title="(a) Coverage drift")
    ax[0].legend(fontsize=7); ax[1].set(xlabel="Actual coverage", ylabel="SEME", title="(b) SEME vs actual coverage"); ax[1].legend(fontsize=6)
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "figS_calibration_fixed.pdf")); plt.close()
s2()

# ======================================================================
@section("S3  Class-conditioned (GT / predicted) @80% Protocol A, patient-bootstrap CI")
def s3():
    S = CTX["S"]; sem = semef(test, Q_CAL); mc = acc_eq(S["Confidence"], .8).astype(float); mb = acc_eq(S["TAESAN-Balanced"], .8).astype(float)
    out = []
    for kind in ["GT", "Pred"]:
        groups = [(c, test[f"gt_{c}"].values == 1) if kind == "GT" else (c, test.top_pred_label.values == c) for c in CLASSES]
        if kind == "GT": groups.append(("No Finding", test.is_nf.values == 1))
        for name, g in groups:
            g = g.astype(float)
            if g.sum() < 10: continue
            bt = cboot(test.patient_id.values, [mc * g, mb * g], [g, g], B=1000)
            dlt = bt[:, 1] - bt[:, 0]; ia, ib = (mc * g) > 0, (mb * g) > 0
            out.append(dict(kind=kind, cls=name, n=int(g.sum()), n_pat=test.patient_id[g > 0].nunique(),
                            acc_conf=mc[g > 0].mean(), acc_taesan=mb[g > 0].mean(), dAcc=mb[g > 0].mean() - mc[g > 0].mean(),
                            dAcc_lo=ci(dlt)[0], dAcc_hi=ci(dlt)[1],
                            err_conf=1 - test.correct.values[ia].mean(), err_taesan=1 - test.correct.values[ib].mean(),
                            seme_conf=sem[ia].mean(), seme_taesan=sem[ib].mean()))
    D = pd.DataFrame(out); D.to_csv(os.path.join(OUT, "S3_class_conditioned.csv"), index=False); log(D.round(4).to_string(index=False))
    flag = D[((D.dAcc_hi < -0.05) | (D.dAcc_lo > 0.05))]
    log(f"\n|ΔAcceptance| CI가 ±5pp를 완전히 벗어난 클래스: {len(flag)}" + ("" if flag.empty else "\n" + flag[["kind", "cls", "dAcc", "dAcc_lo", "dAcc_hi"]].round(3).to_string(index=False)))
    fig, ax = plt.subplots(1, 2, figsize=(10, 5), sharex=True)
    for i, kind in enumerate(["GT", "Pred"]):
        sub = D[D.kind == kind].reset_index(drop=True); y = np.arange(len(sub))
        ax[i].errorbar(sub.dAcc, y, xerr=[sub.dAcc - sub.dAcc_lo, sub.dAcc_hi - sub.dAcc], fmt="o", capsize=2)
        ax[i].axvline(0, c="k", lw=.8); ax[i].set_yticks(y); ax[i].set_yticklabels(sub.cls, fontsize=7)
        ax[i].set(title=f"{kind}-conditioned ΔAcceptance (TAESAN − Conf)", xlabel="Δ acceptance rate")
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "figS_class_forest.pdf")); plt.close()
s3()

# ======================================================================
@section("S1  Radiologist-box validation: SEME decomposition + attribution-free box-occlusion + continuous")
def s1():
    import statsmodels.formula.api as smf
    from sklearn.metrics import roc_auc_score
    gc = pd.read_csv(R("groupC_bbox_validation.csv")).merge(meta[["image_id", "patient_id"]], on="image_id", how="left")
    gc["F_flag"] = (gc.F <= Q_CAL[0]).astype(int); gc["B_flag"] = (gc.B >= Q_CAL[1]).astype(int)
    gc["SEME"] = ((gc.F_flag + gc.B_flag) > 0).astype(int)
    log(f"N={len(gc)} | patients={gc.patient_id.nunique()} | SEME+={gc.SEME.sum()} | agreement with saved SEME_flag={(gc.SEME == gc.SEME_flag).mean():.3f}")
    gc["group"] = np.select([(gc.F_flag == 1) & (gc.B_flag == 1), gc.F_flag == 1, gc.B_flag == 1], ["both", "F-only", "B-only"], "neither")
    gc["s_bal"] = gc.conf + BAL[0] * gc.F - BAL[1] * gc.B
    Fs, Bs = np.sort(cal.F.values), np.sort(cal.B.values)
    gc["sev"] = np.maximum(1 - np.searchsorted(Fs, gc.F.values, "right") / len(Fs), np.searchsorted(Bs, gc.B.values, "left") / len(Bs))
    log("group counts: " + gc.group.value_counts().to_dict().__str__())
    p = R("groupE_results/bbox_hirescam_validation.csv")
    if os.path.exists(p):
        hc = pd.read_csv(p); log("HiResCAM file cols:", hc.columns.tolist())
        mcol = [c for c in hc.columns if "mass" in c.lower()]; pcol = [c for c in hc.columns if "point" in c.lower()]
        keys = ["image_id"] + (["finding_label"] if "finding_label" in hc.columns else [])
        ren = {}
        if mcol: ren[mcol[0]] = "hires_mass"
        if pcol: ren[pcol[0]] = "hires_point"
        hc = hc[keys + list(ren)].drop_duplicates(keys).rename(columns=ren); gc = gc.merge(hc, on=keys, how="left")
    po = os.path.join(OUT, "cr_box_occlusion.csv")
    if os.path.exists(po):
        oc = pd.read_csv(po).drop_duplicates(["image_id", "finding_label"])
        log(f"box-occlusion rows={len(oc)} | preprocessing check max|p0-conf|={np.abs(oc.p0 - oc.conf_saved).max():.5f}")
        gc = gc.merge(oc[["image_id", "finding_label", "area_frac", "box_drop", "box_drop_rel", "rand_drop_mean", "box_sens", "box_pctile"]],
                      on=["image_id", "finding_label"], how="left")
        gc["enrich"] = gc.mass_in_box / gc.area_frac.clip(lower=1e-4)
    else: log("!! cr_box_occlusion.csv 없음 — attribution-free endpoint 생략")
    gc.to_csv(os.path.join(OUT, "S1_bbox_merged.csv"), index=False)
    EP = [e for e in ["mass_in_box", "pointing_hit", "hires_mass", "hires_point", "enrich", "box_sens", "box_drop_rel", "box_pctile"] if e in gc.columns]
    rows, drows = [], []
    for e in EP:
        d = gc.dropna(subset=[e]); y = d[e].values.astype(float); s = d.SEME.values.astype(float)
        bt = cboot(d.patient_id.values, [y * s, y * (1 - s)], [s, 1 - s]); dd = ci(bt[:, 0] - bt[:, 1])
        mw = stats.mannwhitneyu(y[s == 1], y[s == 0]).pvalue
        rows.append(dict(endpoint=e, n=len(d), mean_SEMEpos=y[s == 1].mean(), mean_SEMEneg=y[s == 0].mean(),
                         diff=y[s == 1].mean() - y[s == 0].mean(), lo=dd[0], hi=dd[1], mannwhitney_p=mw))
        g0 = (d.group == "neither").values.astype(float)
        for gname in ["F-only", "B-only", "both"]:
            g1 = (d.group == gname).values.astype(float)
            if g1.sum() < 5: continue
            bt = cboot(d.patient_id.values, [y * g1, y * g0], [g1, g0]); dd = ci(bt[:, 0] - bt[:, 1])
            drows.append(dict(endpoint=e, group=gname, n=int(g1.sum()), mean=y[g1 > 0].mean(), mean_neither=y[g0 > 0].mean(),
                              diff_vs_neither=y[g1 > 0].mean() - y[g0 > 0].mean(), lo=dd[0], hi=dd[1]))
    A = pd.DataFrame(rows); Dd = pd.DataFrame(drows)
    A.to_csv(os.path.join(OUT, "S1_seme_vs_endpoints.csv"), index=False); Dd.to_csv(os.path.join(OUT, "S1_decomposition.csv"), index=False)
    log("\n-- SEME+ vs SEME− (patient-cluster bootstrap) --\n" + A.round(4).to_string(index=False))
    log("\n-- Decomposition vs 'neither' (핵심: F-only도 차이가 나면 border-mass 기계적 연동 반론 차단) --\n" + Dd.round(4).to_string(index=False))
    srows = []
    for e in [x for x in ["mass_in_box", "hires_mass", "box_sens", "box_pctile"] if x in gc.columns]:
        d = gc.dropna(subset=[e]).reset_index(drop=True)
        for pr in ["conf", "F", "B", "s_bal", "sev"]:
            rho = stats.spearmanr(d[pr], d[e]).correlation
            bs = [stats.spearmanr(d[pr].values[ix], d[e].values[ix]).correlation for ix in cluster_idx_boot(d.patient_id.values, 1000)]
            lo, hi = ci(np.array(bs)); srows.append(dict(endpoint=e, predictor=pr, rho=rho, lo=lo, hi=hi))
    Sp = pd.DataFrame(srows); Sp.to_csv(os.path.join(OUT, "S1_spearman.csv"), index=False)
    log("\n-- Spearman (cluster-bootstrap CI) --\n" + Sp.round(3).to_string(index=False))
    log("\n-- Regressions (patient-clustered SE) --")
    for e in [x for x in ["mass_in_box", "hires_mass", "box_sens"] if x in gc.columns]:
        d = gc.dropna(subset=[e]).copy(); f = f"{e} ~ SEME + conf" + (" + np.log(area_frac)" if "area_frac" in d.columns and d.area_frac.notna().all() else "")
        m = smf.ols(f, d).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.patient_id)[0]})
        c_ = m.conf_int().loc["SEME"]; log(f"OLS {f}: β_SEME={m.params['SEME']:+.4f} [{c_[0]:+.4f},{c_[1]:+.4f}] p={m.pvalues['SEME']:.4f}")
    d = gc.copy(); d["good_loc"] = (d.mass_in_box >= d.mass_in_box.median()).astype(int)
    m = smf.logit("good_loc ~ SEME + conf", d).fit(disp=0, cov_type="cluster", cov_kwds={"groups": pd.factorize(d.patient_id)[0]})
    c_ = np.exp(m.conf_int().loc["SEME"]); log(f"Logit good_loc(mass≥median) ~ SEME+conf: OR={np.exp(m.params['SEME']):.3f} [{c_[0]:.3f},{c_[1]:.3f}] p={m.pvalues['SEME']:.4f}  [rebuttal 0.503]")
    if "box_sens" in gc.columns:
        d = gc.dropna(subset=["box_sens"]).copy(); d["pos_sens"] = (d.box_sens > 0).astype(int)
        m = smf.logit("pos_sens ~ SEME + conf", d).fit(disp=0, cov_type="cluster", cov_kwds={"groups": pd.factorize(d.patient_id)[0]})
        c_ = np.exp(m.conf_int().loc["SEME"]); log(f"Logit box_sens>0 ~ SEME+conf: OR={np.exp(m.params['SEME']):.3f} [{c_[0]:.3f},{c_[1]:.3f}] p={m.pvalues['SEME']:.4f}")
    log("\n-- AUROC for poor grounding (bottom tertile) --")
    for e in [x for x in ["mass_in_box", "hires_mass", "box_sens"] if x in gc.columns]:
        d = gc.dropna(subset=[e]); poor = (d[e] <= d[e].quantile(1 / 3)).astype(int)
        log(f"{e}: " + " | ".join(f"{nm}={roc_auc_score(poor, sc):.3f}" for nm, sc in
                                 [("SEME", d.SEME), ("severity", d.sev), ("−s_TAESAN", -d.s_bal), ("−conf", -d.conf)]))
    eps = [e for e in ["mass_in_box", "box_sens"] if e in gc.columns]
    fig, ax = plt.subplots(1, len(eps), figsize=(4.6 * len(eps), 3.6)); ax = np.atleast_1d(ax)
    order = ["neither", "F-only", "B-only", "both"]
    for i, e in enumerate(eps):
        ax[i].boxplot([gc.loc[gc.group == g, e].dropna() for g in order], labels=order, showfliers=False); ax[i].set(title=e)
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "figS_bbox_decomposition.pdf")); plt.close()
s1()

# ======================================================================
@section("A1  Backbone × attribution matrix: fixed α,β vs recalibrated, Protocol A & B")
def a1():
    settings = [("DenseNet121+GradCAM [full]", "gradcam_fb_test.csv", "gradcam_fb_calibration.csv", None),
                ("DenseNet121+GradCAM [sub]", "gradcam_fb_test.csv", "gradcam_fb_calibration.csv", ("hirescam_fb_test_sub5000.csv", "hirescam_fb_cal_sub3000.csv")),
                ("DenseNet121+HiResCAM", "hirescam_fb_test_sub5000.csv", "hirescam_fb_cal_sub3000.csv", None),
                ("DenseNet121+GradCAM++", "gradcampp_fb_test_sub5000.csv", "gradcampp_fb_cal_sub3000.csv", None),
                ("ResNet50+GradCAM", "resnet50_fb_test_sub5000.csv", "resnet50_fb_cal_sub3000.csv", None),
                ("EfficientNet-B0+GradCAM", "efficientnet_fb_test_sub5000.csv", "efficientnet_fb_cal_sub3000.csv", None)]
    seeds = {}
    for f in sorted(glob.glob(R("seed*_fb_*.csv"))):
        sd = os.path.basename(f).split("_")[0]; seeds.setdefault(sd, {})["test" if "test" in f else "cal"] = os.path.basename(f)
    for sd, v in seeds.items():
        if "test" in v and "cal" in v: settings.append((f"DenseNet121-{sd}+GradCAM", v["test"], v["cal"], None))
    log("settings:", [s[0] for s in settings]); rows = []
    for name, tf_, cf_, restrict in settings:
        if not (os.path.exists(R(tf_)) and os.path.exists(R(cf_))): log(f"skip {name} (missing files)"); continue
        log(f"\n[{name}]"); t = attach(pd.read_csv(R(tf_))); c = attach(pd.read_csv(R(cf_)))
        if restrict:
            ti = set(pd.read_csv(R(restrict[0])).image_id); ci_ = set(pd.read_csv(R(restrict[1])).image_id)
            t = t[t.image_id.isin(ti)].reset_index(drop=True); c = c[c.image_id.isin(ci_)].reset_index(drop=True)
        rb, re_, _, ok = select_w(c); q = qthr(c); sem = semef(t, q)
        for cov in COVS:
            for proto in ["A", "B"]:
                def acc(sc_t, sc_c): return acc_eq(sc_t, cov) if proto == "A" else sc_t >= tau_of(sc_c, cov)
                mc = acc(t.conf.values, c.conf.values); r0 = ev(mc, t, sem)
                rec = dict(setting=name, n_test=len(t), n_cal=len(c), cov=cov, protocol=proto, recal_alpha=rb[0], recal_beta=rb[1],
                           recal_constraint_ok=ok, conf_cov=r0["cov"], conf_err=r0["err"], conf_seme=r0["seme"])
                for tag, w in [("fixed", BAL), ("recal", rb)]:
                    m = acc(tscore(t, *w), tscore(c, *w)); r = ev(m, t, sem)
                    rm = ev(acc_topk(t.conf.values, int(m.sum())), t, sem)
                    rec.update({f"{tag}_cov": r["cov"], f"{tag}_err": r["err"], f"{tag}_seme": r["seme"],
                                f"{tag}_dErr": r0["err"] - r["err"], f"{tag}_dSEME": r0["seme"] - r["seme"],
                                f"{tag}_dErr_matched": rm["err"] - r["err"], f"{tag}_dSEME_matched": rm["seme"] - r["seme"]})
                rows.append(rec)
    D = pd.DataFrame(rows); D.to_csv(os.path.join(OUT, "A1_matrix_long.csv"), index=False)
    cols = ["setting", "recal_alpha", "recal_beta", "conf_err", "conf_seme", "fixed_dErr_matched", "fixed_dSEME_matched", "recal_dErr_matched", "recal_dSEME_matched"]
    for proto in ["A", "B"]:
        log(f"\n-- @80% Protocol {proto} (matched = 같은 실제 coverage의 Confidence 대비) --\n" + D[(D["cov"] == .8) & (D.protocol == proto)][cols].round(4).to_string(index=False))
    sd = D[(D.setting.str.contains("seed")) & (D["cov"] == .8) & (D.protocol == "B")]
    if len(sd):
        log(f"\n-- Seeds (n={len(sd)}) @80 Protocol B mean±std --")
        for c_ in ["conf_err", "conf_seme", "recal_dErr_matched", "recal_dSEME_matched", "fixed_dSEME_matched", "recal_alpha", "recal_beta"]:
            log(f"{c_}: {sd[c_].mean():.4f} ± {sd[c_].std():.4f}")
a1()

# ======================================================================
@section("A2  MIMIC patient-disjoint × 5 splits: no-cal / threshold-only / full recal")
def a2():
    mf = pd.read_csv(R("mimic_shared_class_fixed_fb.csv")); log("MIMIC GradCAM cols:", mf.columns.tolist())
    need = {"subject_id", "correct", "conf", "F", "B"}
    assert need <= set(mf.columns), f"missing {need - set(mf.columns)}"
    mf = mf.dropna(subset=["correct"]).reset_index(drop=True)
    sets = [("GradCAM", mf, cal)]
    hfile = None
    for f in sorted(glob.glob(R("*mimic*hires*.csv"))):
        h = pd.read_csv(f)
        if need <= set(h.columns): hfile = (f, h.dropna(subset=["correct"]).reset_index(drop=True)); break
    if hfile is None and os.path.exists(R("mimic_hirescam_fb.csv")):
        h = pd.read_csv(R("mimic_hirescam_fb.csv"))
        j = h.merge(mf[["dicom_id", "subject_id", "correct", "top_pred_label"]], on="dicom_id", suffixes=("", "_gc"))
        agree = (j.top_pred_label == j.top_pred_label_gc).mean(); log(f"HiResCAM MIMIC join: n={len(j)}, top-label agreement={agree:.3f}")
        if agree >= 0.95: hfile = ("mimic_hirescam_fb.csv(joined)", j[j.top_pred_label == j.top_pred_label_gc].reset_index(drop=True))
        else: log("!! HiResCAM MIMIC 파일의 top-label 정의가 shared-class와 달라 생략 (exp36 원 파일 경로 확인 필요)")
    if hfile is not None:
        hcal = attach(pd.read_csv(R("hirescam_fb_cal_sub3000.csv"))); sets.append(("HiResCAM", hfile[1], hcal)); log("HiResCAM source:", hfile[0])
    frac = 0.5; p35 = R("groupD_results/exp35_patient_disjoint_multiseed.csv")
    if os.path.exists(p35):
        e35 = pd.read_csv(p35)
        if {"n_cal_patients", "n_test_patients"} <= set(e35.columns):
            frac = float((e35.n_cal_patients / (e35.n_cal_patients + e35.n_test_patients)).mean())
    log(f"patient cal fraction = {frac:.3f}"); rows = []
    for attr, M, nih_cal in sets:
        wN = BAL
        subj = M.subject_id.unique()
        for seed in range(5):
            perm = np.random.default_rng(seed).permutation(subj); cs = set(perm[:int(round(frac * len(subj)))])
            mc_, mt = M[M.subject_id.isin(cs)], M[~M.subject_id.isin(cs)]
            sem = semef(mt, qthr(mc_)); wF = select_w(mc_)[0]
            for cov in COVS:
                for cond in ["none", "threshold_only", "full"]:
                    if cond == "none": tc, w, tt = tau_of(nih_cal.conf.values, cov), wN, tau_of(tscore(nih_cal, *wN), cov)
                    elif cond == "threshold_only": tc, w, tt = tau_of(mc_.conf.values, cov), wN, tau_of(tscore(mc_, *wN), cov)
                    else: tc, w, tt = tau_of(mc_.conf.values, cov), wF, tau_of(tscore(mc_, *wF), cov)
                    r0 = ev(mt.conf.values >= tc, mt, sem); m = tscore(mt, *w) >= tt; r = ev(m, mt, sem)
                    rm = ev(acc_topk(mt.conf.values, int(m.sum())), mt, sem)
                    rows.append(dict(attr=attr, seed=seed, cov=cov, cond=cond, alpha=w[0], beta=w[1], conf_cov=r0["cov"], taesan_cov=r["cov"],
                                     conf_err=r0["err"], taesan_err=r["err"], conf_seme=r0["seme"], taesan_seme=r["seme"],
                                     dErr_matched=rm["err"] - r["err"], dSEME_matched=rm["seme"] - r["seme"]))
    D = pd.DataFrame(rows); D.to_csv(os.path.join(OUT, "A2_mimic_recal_conditions.csv"), index=False)
    G = D.groupby(["attr", "cov", "cond"])[["conf_cov", "taesan_cov", "conf_err", "taesan_err", "conf_seme", "taesan_seme", "dErr_matched", "dSEME_matched"]].agg(["mean", "std"])
    log(G.round(4).to_string())
a2()

# ======================================================================
@section("B1  Border width × deletion ratio 2D grid (test/cal sub3000)")
def b1():
    bt = attach(pd.read_csv(R("border_deletion_robustness_raw.csv"))); bc = attach(pd.read_csv(R("border_deletion_robustness_calibration.csv")))
    WS, DS = [5, 10, 15, 20, 25], [5, 10, 15, 20, 30]
    base = bt.assign(F=bt["F_del10"], B=bt["B_w15"]); s_def = tscore(base, *BAL); top_def = acc_eq(s_def, .8); rows = []
    for w in WS:
        for d in DS:
            tt = bt.assign(F=bt[f"F_del{d}"], B=bt[f"B_w{w}"]); cc = bc.assign(F=bc[f"F_del{d}"], B=bc[f"B_w{w}"])
            sem = semef(tt, qthr(cc)); mc = acc_eq(tt.conf.values, .8); r0 = ev(mc, tt, sem)
            s = tscore(tt, *BAL); r = ev(acc_eq(s, .8), tt, sem)
            rw = select_w(cc)[0]; rr = ev(acc_eq(tscore(tt, *rw), .8), tt, sem)
            mB = s >= tau_of(tscore(cc, *BAL), .8); rB = ev(mB, tt, sem); rBm = ev(acc_topk(tt.conf.values, int(mB.sum())), tt, sem)
            top = acc_eq(s, .8)
            rows.append(dict(border_pct=w, deletion_pct=d, dErr_fixed=r0["err"] - r["err"], dSEME_fixed=r0["seme"] - r["seme"],
                             dErr_recal=r0["err"] - rr["err"], dSEME_recal=r0["seme"] - rr["seme"], recal_ab=rw,
                             protoB_cov=rB["cov"], protoB_dSEME_matched=rBm["seme"] - rB["seme"], protoB_dErr_matched=rBm["err"] - rB["err"],
                             spearman_vs_default=stats.spearmanr(s, s_def).correlation, jaccard_top80=(top & top_def).sum() / (top | top_def).sum()))
    D = pd.DataFrame(rows); D.to_csv(os.path.join(OUT, "B1_border_deletion_grid.csv"), index=False); log(D.round(4).to_string(index=False))
    log(f"\nfixed weights: dSEME>0 in {(D.dSEME_fixed > 0).sum()}/25 | |dErr|<0.005 in {(D.dErr_fixed.abs() < .005).sum()}/25 | "
        f"Spearman {D.spearman_vs_default.min():.3f}–{D.spearman_vs_default.max():.3f} | Jaccard {D.jaccard_top80.min():.3f}–{D.jaccard_top80.max():.3f}")
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    for i, col in enumerate(["dSEME_fixed", "dErr_fixed"]):
        Mx = D.pivot(index="border_pct", columns="deletion_pct", values=col); im = ax[i].imshow(Mx.values, cmap="RdBu", aspect="auto")
        ax[i].set_xticks(range(len(DS))); ax[i].set_xticklabels(DS); ax[i].set_yticks(range(len(WS))); ax[i].set_yticklabels(WS)
        ax[i].set(xlabel="Deletion ratio (%)", ylabel="Border width (%)", title=col)
        for (y_, x_), v in np.ndenumerate(Mx.values): ax[i].text(x_, y_, f"{v:+.3f}", ha="center", va="center", fontsize=6)
        plt.colorbar(im, ax=ax[i])
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "figS_border_deletion_grid.pdf")); plt.close()
b1()

# ======================================================================

@section("SENS  α,β selection stability (cal patient-bootstrap ×200) + grids")
def selstab():
    log("FINAL cal grid (dErr = Err(Conf) − Err(cfg), @80 equal coverage within cal):\n" + WGRID.sort_values("dSEME", ascending=False).round(4).to_string(index=False))
    pids = cal.patient_id.unique(); groups = cal.groupby("patient_id").indices
    rng = np.random.default_rng(7); pb, pe = [], []
    for _ in range(200):
        idx = np.concatenate([groups[p] for p in rng.choice(pids, len(pids), replace=True)])
        b, e, _, _ = select_w(cal.iloc[idx].reset_index(drop=True)); pb.append(str(b)); pe.append(str(e))
    log("Balanced pick frequency:\n" + pd.Series(pb).value_counts(normalize=True).round(3).to_string())
    log("Evidence pick frequency:\n" + pd.Series(pe).value_counts(normalize=True).round(3).to_string())
    W = pd.read_csv(os.path.join(OUT, "S0_weight_sensitivity_test.csv"))
    log("\n(test, Protocol A @80, thr=cal) full grid:\n" + W.sort_values("dSEME", ascending=False).round(4).to_string(index=False))
selstab()

@section("Rebuttal 결과 파일 덤프 (숫자 대조용)")
def dump():
    for f in sorted(glob.glob(R("group[B-E]_results/*.csv")) + glob.glob(R("group[B-E]_results/*.txt"))):
        if os.path.getsize(f) > 6000: continue
        log(f"\n--- {os.path.relpath(f, BASE)} ---")
        try: log(pd.read_csv(f).round(4).to_string(index=False) if f.endswith(".csv") else open(f).read())
        except Exception as e: log(f"(read fail {e})")
# dump()

json.dump({k: (list(v) if isinstance(v, tuple) else v) for k, v in H.items()}, open(os.path.join(OUT, "headline.json"), "w"), indent=1, default=float)
log("\nALL DONE  →", OUT)
