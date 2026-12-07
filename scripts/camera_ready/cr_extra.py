import os, json, shutil, warnings
import numpy as np, pandas as pd, torch
warnings.filterwarnings("ignore")
import statsmodels.formula.api as smf
from sklearn.metrics import roc_auc_score
from PIL import Image
from torchvision import models, transforms

BASE = os.environ.get("TAESAN_ROOT", "./data") + "/taesan_rebuttal"; R = lambda f: os.path.join(BASE, f)
OUT = R("camera_ready"); DL = os.environ.get("TAESAN_EXPORT", "./export")
L = open(os.path.join(OUT, "EXTRA_NUMBERS.txt"), "w")
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); L.write(s + "\n"); L.flush()

CLASSES = json.load(open(R("classes.json"))); CIDX = {c: i for i, c in enumerate(CLASSES)}
GT = [f"gt_{c}" for c in CLASSES]
meta = pd.read_pickle(R("full_meta.pkl"))
MC = ["image_id", "patient_id", "view", "finding_labels", "path"] + GT
def load_split(f):
    d = pd.read_csv(R(f)).merge(meta[MC], on="image_id", how="left")
    d["k"] = d.top_pred_label.map(CIDX).astype(int)
    d["correct"] = d[GT].values[np.arange(len(d)), d.k.values].astype(float)
    return d
test, cal = load_split("gradcam_fb_test.csv"), load_split("gradcam_fb_calibration.csv")
def acc_topk(s, k):
    m = np.zeros(len(s), bool); m[np.argsort(-np.asarray(s), kind="stable")[:k]] = True; return m
def acc_eq(s, c): return acc_topk(s, int(round(c * len(s))))
def tscore(d, a, b): return d.conf.values + a * d.F.values - b * d.B.values
def qthr(d): return (np.quantile(d.F, .2), np.quantile(d.B, .8))
def semef(d, q): return ((d.F.values <= q[0]) | (d.B.values >= q[1])).astype(float)
def cboot(pid, nums, dens, B=2000, seed=0):
    codes = pd.factorize(pd.Series(pid))[0]; P = codes.max() + 1
    Ns = np.stack([np.bincount(codes, weights=np.asarray(n, float), minlength=P) for n in nums])
    Ds = np.stack([np.bincount(codes, weights=np.asarray(x, float), minlength=P) for x in dens])
    rng = np.random.default_rng(seed); out = np.empty((B, len(nums)))
    for i in range(0, B, 250):
        W = rng.multinomial(P, np.full(P, 1 / P), size=min(250, B - i)).astype(float)
        out[i:i + W.shape[0]] = (W @ Ns.T) / np.maximum(W @ Ds.T, 1e-12)
    return out
def delta_ci(d, m_ref, m_new, sem):
    mr, mn = m_ref.astype(float), m_new.astype(float); wr = 1 - d.correct.values
    bt = cboot(d.patient_id.values, [mr * wr, mn * wr, mr * sem, mn * sem], [mr, mn, mr, mn])
    de, ds = bt[:, 0] - bt[:, 1], bt[:, 2] - bt[:, 3]
    return (wr[m_ref].mean() - wr[m_new].mean(), *np.percentile(de, [2.5, 97.5]),
            sem[m_ref].mean() - sem[m_new].mean(), *np.percentile(ds, [2.5, 97.5]))
QT, QC = qthr(test), qthr(cal)
GRID = [(a, b) for a in [0, .1, .3, .5, .7, 1.0] for b in [0, .05, .1, .3, .5]]

# ============ A. Border-term validation ============
log("=" * 70 + "\n[A] Border-term validation on radiologist boxes (N=335)\n" + "=" * 70)
try:
    gc = pd.read_csv(os.path.join(OUT, "S1_bbox_merged.csv"))
    gc = gc.merge(meta[["image_id", "view", "OriginalImage[Width", "Height]"]], on="image_id", how="left")
    bb = pd.read_pickle(R("groupA_results/bbox_clean.pkl"))
    IMG, RS = 224, 256; M = int(IMG * 0.15)
    def to_model_box(x, y, w, h, W, H):
        if W <= H: nw, nh = RS, int(RS * H / W)
        else: nh, nw = RS, int(RS * W / H)
        sx, sy = nw / W, nh / H; ox, oy = int(round((nw - IMG) / 2)), int(round((nh - IMG) / 2))
        return (max(0, x * sx - ox), max(0, y * sy - oy), min(IMG, (x + w) * sx - ox), min(IMG, (y + h) * sy - oy))
    bfrac = []
    for r in gc.itertuples():
        bx = bb[(bb.image_id == r.image_id) & (bb.finding_label == r.finding_label)]
        W, H = getattr(r, "_" + str(list(gc.columns).index("OriginalImage[Width") + 1)), getattr(r, "_" + str(list(gc.columns).index("Height]") + 1))
        rects = [to_model_box(b.bbox_x, b.bbox_y, b.bbox_w, b.bbox_h, W, H) for b in bx.itertuples()]
        if not rects: bfrac.append(np.nan); continue
        x0, y0 = min(t[0] for t in rects), min(t[1] for t in rects); x1, y1 = max(t[2] for t in rects), max(t[3] for t in rects)
        area = max(1e-6, (x1 - x0) * (y1 - y0))
        inner = max(0, min(x1, IMG - M) - max(x0, M)) * max(0, min(y1, IMG - M) - max(y0, M))
        bfrac.append(1 - inner / area)
    gc["box_border_frac"] = bfrac; gc["touch_border"] = (gc.box_border_frac > 1e-6).astype(int)
    gc["is_ap"] = (gc["view"].astype(str).str.upper() == "AP").astype(int)
    gc["zB"] = (gc.B - gc.B.mean()) / gc.B.std(); gc["zF"] = (gc.F - gc.F.mean()) / gc.F.std()
    log(f"boxes touching outer-15% border: {gc.touch_border.sum()}/{len(gc)}")
    log("NOTE: for boxes fully inside the inner region, in-box saliency mass <= 1-B by construction;"
        " only the attribution-free box-occlusion endpoints validate B non-circularly.")
    rows = []
    for subset, dsub in [("all", gc), ("box not touching border", gc[gc.touch_border == 0])]:
        for y in ["box_drop_rel", "box_sens", "box_pctile", "mass_in_box", "hires_mass"]:
            d = dsub.dropna(subset=[y, "area_frac"]).copy()
            if len(d) < 40: continue
            m = smf.ols(f"{y} ~ zB + zF + conf + np.log(area_frac) + is_ap", d).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.patient_id)[0]})
            for term in ["zB", "zF"]:
                c = m.conf_int().loc[term]
                rows.append(dict(subset=subset, endpoint=y, n=len(d), term=term, coef=m.params[term], lo=c[0], hi=c[1], p=m.pvalues[term]))
    A = pd.DataFrame(rows); A.to_csv(os.path.join(OUT, "EXTRA_A_border_validation.csv"), index=False)
    log("y ~ zB + zF + conf + log(box area) + AP  (patient-clustered SE; coef per 1 SD)\n" + A.round(4).to_string(index=False))
    for y in ["box_drop_rel", "box_pctile"]:
        d = gc.dropna(subset=[y]); hiB = d.B >= QC[1]
        log(f"{y}: B>=cal q80 (n={hiB.sum()}) mean={d.loc[hiB, y].mean():.3f} vs rest mean={d.loc[~hiB, y].mean():.3f}")
except Exception as e:
    import traceback; log("!! A failed\n" + traceback.format_exc())

# ============ B. Error-budget weight selection ============
log("\n" + "=" * 70 + "\n[B] Error-budget (alpha,beta) selection on calibration -> test\n" + "=" * 70)
def select_budget(d, eps, c):
    q = qthr(d); sem = semef(d, q); cor = d.correct.values
    m0 = acc_eq(d.conf.values, c); e0, s0 = 1 - cor[m0].mean(), sem[m0].mean()
    best, bS = (0.0, 0.0), 0.0
    for a, b in GRID:
        m = acc_eq(tscore(d, a, b), c); dE, dS = e0 - (1 - cor[m].mean()), s0 - sem[m].mean()
        if dE >= -eps - 1e-12 and dS > bS + 1e-12: best, bS = (a, b), dS
    return best
semT, semC = semef(test, QT), semef(test, QC)
rows = []
for c in [0.8, 0.7]:
    for eps in [0.0, 0.005, 0.01, 0.02]:
        a, b = select_budget(cal, eps, c)
        mc, mb = acc_eq(test.conf.values, c), acc_eq(tscore(test, a, b), c)
        dE, dElo, dEhi, dS, dSlo, dShi = delta_ci(test, mc, mb, semT)
        tau = np.quantile(tscore(cal, a, b), 1 - c); mB = tscore(test, a, b) >= tau
        mBc = acc_topk(test.conf.values, int(mB.sum()))
        rows.append(dict(cov=c, budget_pp=eps * 100, alpha=a, beta=b,
                         A_dErr_pp=dE * 100, A_dErr_lo=dElo * 100, A_dErr_hi=dEhi * 100,
                         A_dSEME_pp=dS * 100, A_dSEME_lo=dSlo * 100, A_dSEME_hi=dShi * 100,
                         B_cov=mB.mean(), B_dErr_matched_pp=((1 - test.correct.values)[mBc].mean() - (1 - test.correct.values)[mB].mean()) * 100,
                         B_dSEME_matched_pp=(semC[mBc].mean() - semC[mB].mean()) * 100))
Bt = pd.DataFrame(rows); Bt.to_csv(os.path.join(OUT, "EXTRA_B_error_budget.csv"), index=False)
log("dErr = Err(Conf) - Err(TAESAN) [negative = cost]; A = Protocol A (test-ref SEME thr); B = Protocol B matched (cal SEME thr)\n" + Bt.round(3).to_string(index=False))
pids = cal.patient_id.unique(); groups = cal.groupby("patient_id").indices; rng = np.random.default_rng(7)
for eps in [0.0, 0.005, 0.01, 0.02]:
    picks = []
    for _ in range(100):
        idx = np.concatenate([groups[p] for p in rng.choice(pids, len(pids), replace=True)])
        picks.append(str(select_budget(cal.iloc[idx].reset_index(drop=True), eps, 0.8)))
    vc = pd.Series(picks).value_counts(normalize=True).head(4)
    log(f"budget {eps*100:.1f}pp @80 bootstrap picks: " + ", ".join(f"{k} {v:.2f}" for k, v in vc.items()))

# ============ C. Ensemble uncertainty baseline ============
log("\n" + "=" * 70 + "\n[C] 3-run DenseNet121 ensemble uncertainty baseline (deployed classifier = FINAL)\n" + "=" * 70)
try:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tf = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
                             transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    def load_model(p):
        sd = torch.load(p, map_location="cpu", weights_only=False)
        if isinstance(sd, dict):
            for key in ["state_dict", "model_state_dict", "model"]:
                if key in sd and isinstance(sd[key], dict): sd = sd[key]
        sd = {k.replace("module.", ""): v for k, v in sd.items()}
        m = models.densenet121(weights=None); m.classifier = torch.nn.Linear(1024, len(CLASSES))
        m.load_state_dict(sd, strict=True); return m.eval().to(dev)
    def infer(m, name):
        p = os.path.join(OUT, f"{name}_test_probs.npy")
        if os.path.exists(p): return np.load(p)
        out = np.zeros((len(test), len(CLASSES)), np.float32); paths = test.path.values
        for i in range(0, len(test), 64):
            x = torch.stack([tf(Image.open(q).convert("RGB")) for q in paths[i:i + 64]]).to(dev)
            with torch.no_grad(): out[i:i + 64] = torch.sigmoid(m(x)).float().cpu().numpy()
            if i % 6400 == 0: print(f"[infer {name}] {i}/{len(test)}", flush=True)
        np.save(p, out); return out
    P = [np.load(os.path.join(OUT, "final_test_probs.npy"))]
    for sd in ["seed123", "seed777"]:
        P.append(infer(load_model(R(f"checkpoints_{sd}/best.pt")), sd)); torch.cuda.empty_cache()
    for nm, p in zip(["FINAL", "seed123", "seed777"], P):
        log(f"{nm} mean AUROC = {np.mean([roc_auc_score(test[g], p[:, i]) for i, g in enumerate(GT)]):.4f}")
    Pm = np.mean(P, 0); log(f"Ensemble mean AUROC = {np.mean([roc_auc_score(test[g], Pm[:, i]) for i, g in enumerate(GT)]):.4f}")
    kk = test.k.values; pk = np.stack([p[np.arange(len(test)), kk] for p in P])
    ens_conf, ens_std = pk.mean(0), pk.std(0)
    S = {"Confidence": test.conf.values, "Ens-Conf": ens_conf, "Ens-Agreement (-std)": -ens_std,
         "Ens-Conf - std": ens_conf - ens_std, "TAESAN-Balanced": tscore(test, .7, .5),
         "Ens-Conf + TAESAN terms": ens_conf + .7 * test.F.values - .5 * test.B.values}
    grid = np.round(np.arange(.10, 1.0001, .01), 2); WR = 1 - test.correct.values
    def aurc(s):
        o = np.argsort(-s, kind="stable"); ks = np.maximum(1, np.round(grid * len(s)).astype(int))
        return (np.cumsum(WR[o])[ks - 1] / ks).mean(), (np.cumsum(semT[o])[ks - 1] / ks).mean()
    rows = []
    for c in [0.8, 0.7]:
        mc = acc_eq(S["Confidence"], c)
        for n, s in S.items():
            m = acc_eq(s, c); dE, dElo, dEhi, dS, dSlo, dShi = delta_ci(test, mc, m, semT)
            ae, asv = aurc(s)
            rows.append(dict(cov=c, selector=n, err=WR[m].mean(), seme=semT[m].mean(), dErr_pp=dE * 100,
                             dErr_ci=f"[{dElo*100:.2f},{dEhi*100:.2f}]", dSEME_pp=dS * 100, dSEME_ci=f"[{dSlo*100:.2f},{dShi*100:.2f}]",
                             AURC_err=ae, AURC_SEME=asv))
    C = pd.DataFrame(rows); C.to_csv(os.path.join(OUT, "EXTRA_C_ensemble.csv"), index=False)
    log("Protocol A, test-ref SEME thr; dErr = Err(Conf) - Err(selector)\n" + C.round(4).to_string(index=False))
except Exception as e:
    import traceback; log("!! C failed\n" + traceback.format_exc())

log("DONE"); L.close()
shutil.copy(os.path.join(OUT, "EXTRA_NUMBERS.txt"), os.path.join(DL, "cr_EXTRA_NUMBERS.txt"))
print("copied to", DL, flush=True)
