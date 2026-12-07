import os, json, shutil
import numpy as np, pandas as pd

BASE = os.environ.get("TAESAN_ROOT", "./data") + "/taesan_rebuttal"; R = lambda f: os.path.join(BASE, f)
OUT = R("camera_ready"); FIG = os.path.join(OUT, "figs")
DL = os.environ.get("TAESAN_EXPORT", "./export"); SD = os.path.join(DL, "TAESAN_supp"); os.makedirs(SD, exist_ok=True)
rd = lambda f: pd.read_csv(os.path.join(OUT, f))

def esc(s): return str(s).replace("_", " ").replace("&", r"\&").replace("%", r"\%")
def num(x, d=3): return "--" if pd.isna(x) else f"{x:.{d}f}"
def pp(x, d=2): return "--" if pd.isna(x) else f"${x*100:+.{d}f}$"
def ppv(x, d=2): return "--" if pd.isna(x) else f"${x:+.{d}f}$"
def cipp(lo, hi, d=1): return f"$[{lo*100:+.{d}f},{hi*100:+.{d}f}]$"
def civ(lo, hi, d=2): return f"$[{lo:+.{d}f},{hi:+.{d}f}]$"
def sec(t, n): return r"\multicolumn{%d}{l}{\textit{%s}} \\" % (n, t)
def table(cap, lab, colspec, header, rows, size=r"\scriptsize"):
    L = [r"\begin{table}[!htbp]", r"\centering", r"\caption{%s}" % cap, r"\label{%s}" % lab, size,
         r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{%s}" % colspec, r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    for r in rows: L.append(r if isinstance(r, str) else " & ".join(r) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(L)
parts = []

# ---------- S1 class-conditioned ----------
d = rd("S3_class_conditioned.csv"); rows = []
for j, (kind, title) in enumerate([("GT", "Conditioned on ground-truth label"), ("Pred", "Conditioned on predicted top label")]):
    if j: rows.append(r"\midrule")
    rows.append(sec(title, 9))
    for r in d[d.kind == kind].itertuples():
        rows.append([esc(r.cls), f"{r.n:,}", num(r.acc_conf), num(r.acc_taesan), pp(r.dAcc, 1) + " " + cipp(r.dAcc_lo, r.dAcc_hi),
                     num(r.err_conf), num(r.err_taesan), num(r.seme_conf), num(r.seme_taesan)])
parts.append(table(r"Class-conditioned acceptance at 80\% coverage (Protocol~A; TAESAN-Balanced). $\Delta$Acc $=$ acceptance(TAESAN) $-$ acceptance(Confidence) in pp with patient-cluster bootstrap 95\% CI (1,000 resamples). Error is top-label error among accepted images of the group; SEME uses calibration-derived thresholds.",
                   "tab:s1", "lrrrlrrrr", ["Class", "$n$", "Acc.\\ Conf", "Acc.\\ TAESAN", r"$\Delta$Acc (pp) [95\% CI]", "Err Conf", "Err TAESAN", "SEME Conf", "SEME TAESAN"], rows))

# ---------- S2 Protocol B raw + matched ----------
d = rd("S2_calibration_fixed_sweep.csv"); rows = []
for j, t in enumerate(sorted(d.target.unique())):
    if j: rows.append(r"\midrule")
    for r in d[d.target == t].itertuples():
        conf = r.method == "Confidence"
        rows.append([f"{t*100:.0f}\\%", r.method, num(r.actual_cov), num(r.err), num(r.seme),
                     "--" if conf else pp(r.dErr_matched), "--" if conf else pp(r.dSEME_matched)])
parts.append(table(r"Protocol~B (calibration-fixed thresholds). Columns 3--5 are the raw deployment-style result: realized test coverage, accepted error, and SEME (calibration-derived thresholds) of each selector. Columns 6--7 compare each selector with Confidence evaluated at the \emph{same realized coverage}: $\Delta$Err $=$ Err(Confidence) $-$ Err(selector) (negative $=$ error cost) and $\Delta$SEME $=$ SEME(Confidence) $-$ SEME(selector) (positive $=$ reduction), in pp.",
                   "tab:s2", "llrrrrr", ["Target", "Selector", "Realized cov.", "Error", "SEME", r"$\Delta$Err (pp)", r"$\Delta$SEME (pp)"], rows))

# ---------- S3 backbone x attribution ----------
d = rd("A1_matrix_long.csv")
NAME = {"DenseNet121+GradCAM [full]": "DenseNet121 run 1 + Grad-CAM", "DenseNet121+GradCAM [sub]": "DenseNet121 run 1 + Grad-CAM",
        "DenseNet121+HiResCAM": "DenseNet121 run 1 + HiResCAM", "DenseNet121+GradCAM++": "DenseNet121 run 1 + Grad-CAM++",
        "ResNet50+GradCAM": "ResNet50 + Grad-CAM", "EfficientNet-B0+GradCAM": "EfficientNet-B0 + Grad-CAM",
        "DenseNet121-seed123+GradCAM": "DenseNet121 run 2 + Grad-CAM", "DenseNet121-seed777+GradCAM": "DenseNet121 run 3 + Grad-CAM"}
rows = []
for j, (proto, title) in enumerate([("A", "Protocol A (equal coverage)"), ("B", "Protocol B (calibration-fixed; matched realized coverage)")]):
    if j: rows.append(r"\midrule")
    rows.append(sec(title, 9))
    for r in d[(d["cov"] == 0.8) & (d.protocol == proto)].itertuples():
        rows.append([NAME.get(r.setting, esc(r.setting)), f"{r.n_test:,}", num(r.conf_err), num(r.conf_seme),
                     pp(r.fixed_dErr_matched), pp(r.fixed_dSEME_matched), f"({r.recal_alpha:g}, {r.recal_beta:g})",
                     pp(r.recal_dErr_matched), pp(r.recal_dSEME_matched)])
parts.append(table(r"The eight classifier--attribution settings at 80\% coverage. Runs 2--3 are independently trained DenseNet121 models; all settings except the first row use a fixed random 5k-image test subset and a 3k-image calibration subset. SEME thresholds are estimated on each setting's calibration split. \emph{Fixed}: pre-specified $(\alpha,\beta)=(0.7,0.5)$. \emph{Re-selected}: strict zero-error-cost selection on that setting's calibration split. $\Delta$ values are vs.\ Confidence at matched coverage, in pp (negative $\Delta$Err $=$ error cost).",
                   "tab:s3", "lrrrrrcrr", ["Setting", r"$n_{\mathrm{test}}$", "Conf Err", "Conf SEME", r"Fixed $\Delta$Err", r"Fixed $\Delta$SEME", r"Re-sel.\ $(\alpha,\beta)$", r"Re-sel.\ $\Delta$Err", r"Re-sel.\ $\Delta$SEME"], rows))

# ---------- S4 MIMIC ----------
d = rd("A2_mimic_recal_conditions.csv")
COND = {"none": "No recalibration (NIH thresholds)", "threshold_only": "Thresholds re-estimated on MIMIC", "full": r"Full $(\alpha,\beta)$ re-selection"}
rows = []
for j, attr in enumerate(["GradCAM", "HiResCAM"]):
    if attr not in set(d.attr): continue
    if j: rows.append(r"\midrule")
    rows.append(sec("Grad-CAM" if attr == "GradCAM" else "HiResCAM", 6))
    for cov in [0.7, 0.8]:
        for cond in ["none", "threshold_only", "full"]:
            s = d[(d.attr == attr) & (d["cov"] == cov) & (d.cond == cond)]
            ms = lambda c, k=100, dd=2: f"${s[c].mean()*k:+.{dd}f}\\pm{s[c].std()*k:.{dd}f}$"
            rows.append([f"{cov*100:.0f}\\%", COND[cond], f"{s.conf_cov.mean():.3f}", f"{s.taesan_cov.mean():.3f}", ms("dErr_matched"), ms("dSEME_matched")])
parts.append(table(r"MIMIC-CXR external evaluation: mean $\pm$ SD over five patient-disjoint calibration/test splits (606/910 patients). Weights are the NIH pre-specified $(0.7,0.5)$ except under full re-selection. SEME thresholds are estimated on MIMIC calibration patients. $\Delta$ values are vs.\ Confidence at matched realized coverage, in pp (negative $\Delta$Err $=$ error cost).",
                   "tab:s4", "llrrrr", ["Target", "Condition", "Conf cov.", "TAESAN cov.", r"$\Delta$Err (pp)", r"$\Delta$SEME (pp)"], rows))

# ---------- S5 border x deletion ----------
d = rd("B1_border_deletion_grid.csv"); DS = sorted(d.deletion_pct.unique()); WS = sorted(d.border_pct.unique()); rows = []
for w in WS:
    rr = [f"{w}\\%"]
    for dl in DS:
        x = d[(d.border_pct == w) & (d.deletion_pct == dl)].iloc[0]
        rr.append(f"{x.dSEME_fixed*100:.1f} / ${x.dErr_fixed*100:+.2f}$")
    rows.append(rr)
cap = (r"Border width $\times$ deletion ratio (3,000-image test subsample, Protocol~A, 80\% coverage, pre-specified weights). Each cell: $\Delta$SEME (pp, positive $=$ reduction) / $\Delta$Err (pp, negative $=$ error cost); SEME thresholds re-estimated on the calibration subsample for each setting. "
       f"Ranking stability vs.\\ the default (15\\%, 10\\%): Spearman {d.spearman_vs_default.min():.2f}--{d.spearman_vs_default.max():.2f}, top-80\\% Jaccard {d.jaccard_top80.min():.2f}--{d.jaccard_top80.max():.2f}. "
       f"Strict zero-cost re-selection per setting gives $\\Delta$SEME {d.dSEME_recal.min()*100:.1f}--{d.dSEME_recal.max()*100:.1f}\\,pp.")
parts.append(table(cap, "tab:s5", "l" + "c" * len(DS), ["Border $\\backslash$ Deletion"] + [f"{x}\\%" for x in DS], rows))

# ---------- S6 bbox ----------
a = rd("S1_seme_vs_endpoints.csv"); b = rd("EXTRA_A_border_validation.csv")
EN = {"mass_in_box": "Grad-CAM in-box mass", "hires_mass": "HiResCAM in-box mass", "pointing_hit": "Grad-CAM pointing hit",
      "hires_point": "HiResCAM pointing hit", "enrich": "Grad-CAM in-box enrichment", "box_drop_rel": "Box occlusion: relative drop",
      "box_pctile": "Box occlusion: percentile vs.\\ random boxes", "box_sens": "Box occlusion: absolute drop $-$ random"}
rows = [sec(r"(a) SEME-positive vs.\ SEME-negative predictions (calibration-derived thresholds)", 5),
        r"\textit{Endpoint} & $n$ & \textit{SEME+} & \textit{SEME$-$} & $\Delta$ [95\% CI] \\"]
for r in a.itertuples():
    rows.append([EN.get(r.endpoint, esc(r.endpoint)), f"{r.n}", num(r.mean_SEMEpos), num(r.mean_SEMEneg), f"${r.diff:+.3f}$ " + civ(r.lo, r.hi, 3)])
rows += [r"\midrule", sec(r"(b) Continuous evidence terms (per 1 SD), adjusted for confidence, log box area, and view", 5),
         r"\textit{Endpoint} & $n$ & \textit{Term} & \textit{Coef.\ [95\% CI]} & $p$ \\"]
for r in b[(b.subset == "all") & (b.endpoint.isin(["box_drop_rel", "box_pctile", "box_sens"]))].itertuples():
    rows.append([EN[r.endpoint], f"{r.n}", "$B$" if r.term == "zB" else "$F$", f"${r.coef:+.3f}$ " + civ(r.lo, r.hi, 3), f"{r.p:.3f}"])
parts.append(table(r"Validation against radiologist lesion boxes (335 cases, 317 patients; patient-clustered inference). In (a), all SEME-positive cases are flagged by the faithfulness criterion. In (b), in-box saliency mass is omitted for the border term because it shares the saliency map with $B$; 299 of 335 boxes overlap the outer 15\% margin, so a border-free subset was too small to analyze.",
                   "tab:s6", "lrrrl", ["", "", "", "", ""], rows))

# ---------- S7 weight grids (recomputed) ----------
CLASSES = json.load(open(R("classes.json"))); CIDX = {c: i for i, c in enumerate(CLASSES)}; GT = [f"gt_{c}" for c in CLASSES]
meta = pd.read_pickle(R("full_meta.pkl"))
def load(f):
    x = pd.read_csv(R(f)).merge(meta[["image_id", "patient_id"] + GT], on="image_id", how="left")
    x["correct"] = x[GT].values[np.arange(len(x)), x.top_pred_label.map(CIDX).astype(int).values]; return x
test, cal = load("gradcam_fb_test.csv"), load("gradcam_fb_calibration.csv")
def acc_eq(s, c):
    m = np.zeros(len(s), bool); m[np.argsort(-np.asarray(s), kind="stable")[:int(round(c * len(s)))]] = True; return m
def ts(x, al, be): return x.conf.values + al * x.F.values - be * x.B.values
def qthr(x): return (np.quantile(x.F, .2), np.quantile(x.B, .8))
def semef(x, q): return ((x.F.values <= q[0]) | (x.B.values >= q[1])).astype(float)
GRID = [(al, be) for al in [0, .1, .3, .5, .7, 1.0] for be in [0, .05, .1, .3, .5] if not (al == 0 and be == 0)]
def grid_eval(x, q, c=0.8):
    sem = semef(x, q); cor = x.correct.values; m0 = acc_eq(x.conf.values, c); e0, s0 = 1 - cor[m0].mean(), sem[m0].mean(); out = {}
    for al, be in GRID:
        m = acc_eq(ts(x, al, be), c); out[(al, be)] = (e0 - (1 - cor[m].mean()), s0 - sem[m].mean())
    return out
def select_strict(x):
    ok = [(dS, -(k[0] + k[1]), k) for k, (dE, dS) in grid_eval(x, qthr(x)).items() if dE >= -1e-12]
    return max(ok)[2] if ok else (0.0, 0.0)
gc_, gt_ = grid_eval(cal, qthr(cal)), grid_eval(test, qthr(test))
rows = [[f"{al:g}", f"{be:g}", pp(gc_[(al, be)][0]), pp(gc_[(al, be)][1]), pp(gt_[(al, be)][0]), pp(gt_[(al, be)][1])] for al, be in GRID]
pids = cal.patient_id.unique(); groups = cal.groupby("patient_id").indices; rng = np.random.default_rng(7); picks = []
for _ in range(200):
    idx = np.concatenate([groups[p] for p in rng.choice(pids, len(pids), replace=True)])
    picks.append(select_strict(cal.iloc[idx].reset_index(drop=True)))
vc = pd.Series([f"({p[0]:g}, {p[1]:g})" for p in picks]).value_counts(normalize=True)
freq = ", ".join(f"{k} {v*100:.0f}\\%" for k, v in vc.head(5).items())
print("bootstrap picks:", freq)
nred = sum(v[1] > 0 for v in gt_.values()); nfree = sum(v[1] > 0 and v[0] >= 0 for v in gt_.values())
parts.append(table(r"Weight grid at 80\% coverage (Protocol~A). \emph{Calibration}: evaluated within the calibration split with calibration-derived SEME thresholds; \emph{Test}: evaluated on the test set with test-reference thresholds (NRED of 29 configurations reduce SEME, NFREE without error cost). $\Delta$ values in pp vs.\ Confidence (negative $\Delta$Err $=$ error cost). Strict zero-error-cost selection on 200 patient-bootstrap resamples of the calibration split picks: FREQ.".replace("NRED", str(nred)).replace("NFREE", str(nfree)).replace("FREQ", freq),
                   "tab:s7", "rrrrrr", [r"$\alpha$", r"$\beta$", r"Cal.\ $\Delta$Err", r"Cal.\ $\Delta$SEME", r"Test $\Delta$Err", r"Test $\Delta$SEME"], rows))

# ---------- S8 error budget ----------
e = rd("EXTRA_B_error_budget.csv"); rows = []
for j, cov in enumerate([0.8, 0.7]):
    if j: rows.append(r"\midrule")
    for r in e[e["cov"] == cov].itertuples():
        rows.append([f"{cov*100:.0f}\\%", f"{r.budget_pp:.1f}", f"({r.alpha:g}, {r.beta:g})", ppv(r.A_dErr_pp) + " " + civ(r.A_dErr_lo, r.A_dErr_hi),
                     ppv(r.A_dSEME_pp) + " " + civ(r.A_dSEME_lo, r.A_dSEME_hi), num(r.B_cov), ppv(r.B_dErr_matched_pp), ppv(r.B_dSEME_matched_pp)])
parts.append(table(r"Error-budget weight selection. On the calibration split, $(\alpha,\beta)$ maximizes $\Delta$SEME subject to an accepted-error increase of at most the budget; the selection is then applied unchanged to the test set. Protocol~A uses test-reference SEME thresholds with patient-cluster bootstrap 95\% CIs; Protocol~B uses calibration-fixed acceptance and SEME thresholds and compares with Confidence at matched realized coverage. $\Delta$Err $=$ Err(Confidence) $-$ Err(TAESAN) in pp (negative $=$ error cost).",
                   "tab:s8", "lrclllrr", ["Cov.", "Budget (pp)", r"$(\alpha,\beta)$", r"A: $\Delta$Err [CI]", r"A: $\Delta$SEME [CI]", "B: cov.", r"B: $\Delta$Err", r"B: $\Delta$SEME"], rows))

# ---------- figures ----------
figs = []
for f, cap in [("figS_class_forest.pdf", r"Class-conditioned change in acceptance (TAESAN-Balanced $-$ Confidence) at 80\% coverage with patient-cluster bootstrap 95\% CIs (Table~\ref{tab:s1})."),
               ("figS_calibration_fixed.pdf", r"Protocol~B: (a) realized test coverage vs.\ target; (b) SEME vs.\ realized coverage, with equal-coverage curves and calibration-fixed operating points (Table~\ref{tab:s2}).")]:
    if os.path.exists(os.path.join(FIG, f)):
        shutil.copy(os.path.join(FIG, f), os.path.join(SD, f))
        figs.append(r"\begin{figure}[!htbp]\centering\includegraphics[width=\linewidth]{%s}\caption{%s}\end{figure}" % (f[:-4], cap))

doc = r"""\documentclass[runningheads]{llncs}
\usepackage{booktabs}
\usepackage{graphicx}
\usepackage{amsmath}
\usepackage{amssymb}
\renewcommand{\thetable}{S\arabic{table}}
\renewcommand{\thefigure}{S\arabic{figure}}
\begin{document}
\title{Supplementary Material for\\Confidence Is Not Evidence: TAESAN for Evidence-Aware Selective Prediction in Chest X-Rays}
\titlerunning{Supplementary: Confidence Is Not Evidence}
\author{Jiwon Park \and Hayoung Oh}
\authorrunning{J. Park and H. Oh}
\institute{Department of Applied Artificial Intelligence, Sungkyunkwan University, Seoul, Republic of Korea}
\maketitle
\section*{Conventions}
Unless noted, TAESAN-Balanced uses the pre-specified weights $(\alpha,\beta)=(0.7,0.5)$ and TAESAN-Evidence $(1.0,0.5)$. $\Delta$Err $=$ Err(Confidence) $-$ Err(selector) and $\Delta$SEME $=$ SEME(Confidence) $-$ SEME(selector), in percentage points (pp); negative $\Delta$Err denotes an error cost and positive $\Delta$SEME a reduction. Protocol~A accepts the top-$c$ fraction of the test set for every selector; Protocol~B fixes all thresholds on the calibration split. ``Matched'' comparisons evaluate Confidence at the same realized coverage as the selector. Confidence intervals are patient-cluster bootstrap 95\% intervals.

""" + "\n".join(parts) + "\n" + "\n".join(figs) + "\n\\end{document}\n"
open(os.path.join(SD, "supp.tex"), "w").write(doc)
shutil.make_archive(os.path.join(DL, "TAESAN_supp"), "zip", SD)
print("saved:", os.path.join(SD, "supp.tex"), "and", os.path.join(DL, "TAESAN_supp.zip"))
