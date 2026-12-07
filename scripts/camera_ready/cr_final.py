import os, json, shutil, warnings
import numpy as np, pandas as pd, torch
warnings.filterwarnings("ignore")
from PIL import Image
from torchvision import models, transforms
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

BASE = os.environ.get("TAESAN_ROOT", "./data") + "/taesan_rebuttal"; R = lambda f: os.path.join(BASE, f)
DL = os.environ.get("TAESAN_EXPORT", "./export")
OUT = R("camera_ready"); FIG = os.path.join(OUT, "figs"); F5 = os.path.join(FIG, "fig5_candidates"); os.makedirs(F5, exist_ok=True)
L = open(os.path.join(OUT, "FINAL_NUMBERS.txt"), "w")
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); L.write(s + "\n"); L.flush()

CLASSES = json.load(open(R("classes.json"))); CIDX = {c: i for i, c in enumerate(CLASSES)}
GT = [f"gt_{c}" for c in CLASSES]
meta = pd.read_pickle(R("full_meta.pkl"))
MC = ["image_id", "path", "patient_id", "view", "finding_labels"] + GT
BAL, EVI = (0.7, 0.5), (1.0, 0.5)
dev = "cuda" if torch.cuda.is_available() else "cpu"
model = models.densenet121(weights=None); model.classifier = torch.nn.Linear(1024, len(CLASSES))
model.load_state_dict(torch.load(R("checkpoints_retrained/FINAL_densenet121_nih.pt"), map_location="cpu", weights_only=False), strict=True)
model.eval().to(dev)
tf = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
                         transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
tf_vis = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224)])

def infer(d, name):
    p = os.path.join(OUT, f"final_{name}_probs.npy")
    if os.path.exists(p): return np.load(p)
    out = np.zeros((len(d), len(CLASSES)), np.float32); paths = d.path.values
    for i in range(0, len(d), 64):
        x = torch.stack([tf(Image.open(q).convert("RGB")) for q in paths[i:i + 64]]).to(dev)
        with torch.no_grad(): out[i:i + 64] = torch.sigmoid(model(x)).float().cpu().numpy()
        if i % 6400 == 0: print(f"[infer {name}] {i}/{len(d)}", flush=True)
    np.save(p, out); return out

def prep(d, P):
    k = d.top_pred_label.map(CIDX).values.astype(int)
    d["correct"] = d[GT].values[np.arange(len(d)), k].astype(float)
    s = np.sort(P, 1); d["margin"] = s[:, -1] - s[:, -2]
    p = np.clip(d.conf.values, 1e-6, 1 - 1e-6); d["ent"] = -(p * np.log(p) + (1 - p) * np.log(1 - p))
    d["is_ap"] = (d.view.astype(str).str.upper() == "AP").astype(int)
    d["is_nf"] = (d.finding_labels.astype(str) == "No Finding").astype(int)
    return d

test = pd.read_csv(R("gradcam_fb_test.csv")).merge(meta[MC], on="image_id", how="left")
cal = pd.read_csv(R("gradcam_fb_calibration.csv")).merge(meta[MC], on="image_id", how="left")
Pt, Pc = infer(test, "test"), infer(cal, "cal")
log(f"[check] max|maxprob-conf| test={np.abs(Pt.max(1) - test.conf.values).max():.5f} cal={np.abs(Pc.max(1) - cal.conf.values).max():.5f}")
aucs = {c: roc_auc_score(test[g].values, Pt[:, i]) for i, (c, g) in enumerate(zip(CLASSES, GT))}
log(f"[4.1] FINAL test mean AUROC = {np.mean(list(aucs.values())):.4f}")
log("      per-class: " + ", ".join(f"{c} {v:.3f}" for c, v in aucs.items()))
tr = meta[meta.split == "train"]
log(f"[4.1] train images={len(tr)}, train patients={tr.patient_id.nunique()}, cal patients={cal.patient_id.nunique()}, test patients={test.patient_id.nunique()}")
test, cal = prep(test, Pt), prep(cal, Pc)

def tscore(d, a, b): return d.conf.values + a * d.F.values - b * d.B.values
def acc_eq(s, c):
    m = np.zeros(len(s), bool); m[np.argsort(-np.asarray(s), kind="stable")[:int(round(c * len(s)))]] = True; return m
def semef(d, q): return ((d.F.values <= q[0]) | (d.B.values >= q[1])).astype(float)
QT = (np.quantile(test.F, .2), np.quantile(test.B, .8)); SEM = semef(test, QT); WR = 1 - test.correct.values
def ev(m): return WR[m].mean(), SEM[m].mean()

feats = lambda d: np.c_[d.conf, d.ent, d.margin, d.is_ap]
rp = LogisticRegression(max_iter=3000).fit(feats(cal), cal.correct.values)
perm = np.random.default_rng(2).permutation(len(test))
S = {"Confidence": test.conf.values, "Top-label Entropy": -test.ent.values,
     "Regime-aware": test.groupby("view")["conf"].rank(pct=True).values,
     "RiskPred-conf": rp.predict_proba(feats(test))[:, 1],
     "TAESAN-Shuffled": test.conf.values + BAL[0] * test.F.values[perm] - BAL[1] * test.B.values[perm],
     "FaithGap-only†": test.F.values, "Border-only†": -test.B.values, "DropTop-only†": test.delta_top.values,
     "Evidence-only†": test.F.values - test.B.values,
     "TAESAN-Balanced": tscore(test, *BAL), "TAESAN-Evidence": tscore(test, *EVI)}
rows = []
for c in [0.8, 0.7]:
    e0, s0 = ev(acc_eq(S["Confidence"], c))
    for n, s in S.items():
        e, sm = ev(acc_eq(s, c)); rows.append(dict(cov=c, method=n, err=e, dErr=e0 - e, seme=sm, dSEME=s0 - sm))
T = pd.DataFrame(rows); T.to_csv(os.path.join(OUT, "FINAL_table1.csv"), index=False)
log("\n[Table 1] Protocol A, SEME thr = test reference, dErr = Err(Conf) - Err(method)\n" + T.round(4).to_string(index=False))

grid = np.round(np.arange(0.10, 1.0001, 0.01), 2)
def rc(s):
    o = np.argsort(-np.asarray(s), kind="stable"); ks = np.maximum(1, np.round(grid * len(s)).astype(int))
    return np.cumsum(WR[o])[ks - 1] / ks, np.cumsum(SEM[o])[ks - 1] / ks
CV = {n: rc(S[n]) for n in ["Confidence", "TAESAN-Balanced", "TAESAN-Evidence", "TAESAN-Shuffled"]}
a0 = CV["Confidence"][1].mean()
for n, (e, s) in CV.items():
    log(f"[5.4] {n:16s} AURC-error={e.mean():.4f}  AURC-Severe={s.mean():.4f} ({(s.mean() - a0) / a0 * 100:+.1f}%)")

for c in [0.8, 0.7]:
    e0, s0 = ev(acc_eq(test.conf.values, c)); W = []
    for a in [0, .1, .3, .5, .7, 1.0]:
        for b in [0, .05, .1, .3, .5]:
            if a == 0 and b == 0: continue
            e, sm = ev(acc_eq(tscore(test, a, b), c)); W.append((e0 - e, s0 - sm))
    W = np.array(W)
    log(f"[5.7] weights @{c:.0%}: {(W[:, 1] > 0).sum()}/29 reduce SEME; {((W[:, 0] >= 0) & (W[:, 1] > 0)).sum()}/29 with no error cost; dSEME range {W[:, 1].min()*100:.1f}-{W[:, 1].max()*100:.1f} pp")
mc80, mb80, ms80 = acc_eq(S["Confidence"], .8), acc_eq(S["TAESAN-Balanced"], .8), acc_eq(S["TAESAN-Shuffled"], .8)
ts = []
for pf in [10, 15, 20, 25, 30]:
    for pb in [10, 15, 20, 25, 30]:
        sm = semef(test, (np.quantile(test.F, pf / 100), np.quantile(test.B, 1 - pb / 100))); ts.append(sm[mc80].mean() - sm[mb80].mean())
ts = np.array(ts); log(f"[5.7] SEME-threshold sensitivity: {(ts > 0).sum()}/25 positive, range {ts.min()*100:.1f}-{ts.max()*100:.1f} pp")
e0, s0 = ev(mc80)
for n, (a, b) in [("conf+aF", (BAL[0], 0)), ("conf-bB", (0, BAL[1])), ("full", BAL)]:
    e, sm = ev(acc_eq(tscore(test, a, b), .8)); log(f"[5.7] ablation {n}: dErr={e0 - e:+.4f} dSEME={s0 - sm:+.4f}")
wrong, sev, nC = WR > 0, SEM > 0, mc80.sum()
A1_, B1_, C1_ = mc80 & ~mb80 & wrong & sev, mc80 & mb80 & ~wrong & ~sev, mc80 & ms80 & ~mb80 & wrong
log(f"[5.10] among {nC} conf-accepted: TAESAN-rejected wrong severe {A1_.sum()} ({A1_.sum()/nC:.1%}); "
    f"both-accepted correct non-severe {B1_.sum()} ({B1_.sum()/nC:.1%}); shuffled-accepted & TAESAN-rejected wrong {C1_.sum()} ({C1_.sum()/nC:.1%})")

# ---------- figures ----------
sub = T[T["cov"] == 0.8].reset_index(drop=True)
pts = sub[["err", "seme"]].values
front = [i for i in range(len(pts)) if not any((pts[j] <= pts[i]).all() and (pts[j] < pts[i]).any() for j in range(len(pts)))]
fig, ax = plt.subplots(figsize=(5.6, 4.4))
for i, r in sub.iterrows():
    n = r.method
    st = (dict(marker="*", s=200, c="tab:blue", edgecolor="k", zorder=3) if n in ("TAESAN-Balanced", "TAESAN-Evidence") else
          dict(marker="x", s=70, c="tab:red") if "Shuffled" in n else
          dict(marker="^", s=55, c="tab:orange") if "†" in n else dict(marker="o", s=50, c="gray"))
    ax.scatter(r.err, r.seme, **st); ax.annotate(n, (r.err, r.seme), fontsize=7, xytext=(4, 3), textcoords="offset points")
fp = sub.loc[front].sort_values("err"); ax.plot(fp.err, fp.seme, "--", c="gray", lw=1, zorder=1)
ax.set(xlabel="Accepted top-label error", ylabel="Severe Evidence-Mismatch Exposure (SEME)", title="Error–SEME trade-off at 80% equal coverage")
plt.tight_layout(); plt.savefig(os.path.join(FIG, "fig2_pareto80_FINAL.pdf")); plt.close()
log("[Fig2] Pareto frontier @80: " + ", ".join(sub.loc[front, "method"]))

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for n, (e, s) in CV.items():
    ls = "--" if "Shuffled" in n else "-"; ax[0].plot(grid, e, ls, label=n); ax[1].plot(grid, s, ls, label=n)
ax[0].set(xlabel="Coverage", ylabel="Accepted top-label error", title="(a) Error risk–coverage curve")
ax[1].set(xlabel="Coverage", ylabel="SEME", title="(b) Evidence (SEME) risk–coverage curve"); ax[1].legend(fontsize=7)
plt.tight_layout(); plt.savefig(os.path.join(FIG, "fig3_rc_FINAL.pdf")); plt.close()

nf, ap = test.is_nf.values == 1, test.is_ap.values == 1
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
for v, m, col in [("PA", nf & ~ap, "tab:blue"), ("AP", nf & ap, "tab:red")]:
    ax[0].hist(test.conf.values[m], 50, alpha=.55, density=True, color=col, label=f"{v} (n={m.sum():,})")
    ax[0].axvline(test.conf.values[m].mean(), ls="--", c=col)
ax[0].set(xlabel="Top-label confidence", ylabel="Density", title="(a) No Finding confidence by view"); ax[0].legend(fontsize=7)
covs = [0.9, 0.8, 0.7, 0.5]; x = np.arange(len(covs))
pa_r = [acc_eq(S["Confidence"], c)[nf & ~ap].mean() for c in covs]; ap_r = [acc_eq(S["Confidence"], c)[nf & ap].mean() for c in covs]
ax[1].bar(x - .2, pa_r, .4, label="PA", color="tab:blue"); ax[1].bar(x + .2, ap_r, .4, label="AP", color="tab:red")
ax[1].set_xticks(x); ax[1].set_xticklabels([f"{c:.0%}" for c in covs]); ax[1].set(xlabel="Global coverage threshold", ylabel="No Finding acceptance rate", title="(b) Accepted false-positive rate"); ax[1].legend(fontsize=7)
m50 = acc_eq(S["Confidence"], .5)
vc = {v: test.loc[m & m50, "top_pred_label"].value_counts(normalize=True) for v, m in [("PA", nf & ~ap), ("AP", nf & ap)]}
top = list(dict.fromkeys(list(vc["PA"].index[:4]) + list(vc["AP"].index[:4])))[:6]
y = np.arange(len(top))
ax[2].barh(y + .2, [vc["PA"].get(t, 0) * 100 for t in top], .4, label="PA", color="tab:blue")
ax[2].barh(y - .2, [vc["AP"].get(t, 0) * 100 for t in top], .4, label="AP", color="tab:red")
ax[2].set_yticks(y); ax[2].set_yticklabels(top); ax[2].invert_yaxis(); ax[2].set(xlabel="% of accepted No Finding (50% cov.)", title="(c) Top predicted classes"); ax[2].legend(fontsize=7)
plt.tight_layout(); plt.savefig(os.path.join(FIG, "fig4_appa_FINAL.pdf")); plt.close()
log("[Fig4] PA/AP NF acceptance (Conf) @90/80/70/50: " + " | ".join(f"{p:.3f}/{a:.3f}" for p, a in zip(pa_r, ap_r)))

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image
cam = GradCAM(model=model, target_layers=[model.features])
cats = {"a_confAccept_TAESANreject_wrong_severe": np.where(A1_)[0],
        "b_bothAccept_correct_faithful": np.where(B1_ & (test.B.values < 0.3) & (test.F.values > 0))[0],
        "c_AP_NoFinding_TAESANreject": np.where(mc80 & ~mb80 & nf & ap)[0],
        "d_shuffledAccept_TAESANreject_wrong": np.where(C1_)[0]}
rng = np.random.default_rng(11)
for name, idx in cats.items():
    log(f"[Fig5] {name}: {len(idx)} candidates")
    if len(idx) == 0: continue
    pick = rng.choice(idx, min(6, len(idx)), replace=False)
    fig, axs = plt.subplots(2, 3, figsize=(10.5, 7.5))
    for ax, i in zip(axs.flat, pick):
        r = test.iloc[i]; img = Image.open(r.path).convert("RGB")
        g = cam(input_tensor=tf(img).unsqueeze(0).to(dev), targets=[ClassifierOutputTarget(int(CIDX[r.top_pred_label]))])[0]
        rgb = np.asarray(tf_vis(img)).astype(np.float32) / 255.
        ax.imshow(show_cam_on_image(rgb, g, use_rgb=True)); ax.axis("off")
        ax.set_title(f"{r.image_id} | {r.view}\npred {r.top_pred_label} conf {r.conf:.3f}\nF {r.F:.3f}  B {r.B:.3f}  SEME {'yes' if SEM[i] else 'no'}\nGT {str(r.finding_labels)[:30]}", fontsize=7)
    for ax in list(axs.flat)[len(pick):]: ax.axis("off")
    plt.tight_layout(); plt.savefig(os.path.join(F5, f"{name}.png"), dpi=150); plt.close()

log("DONE"); L.close()
shutil.copy(os.path.join(OUT, "FINAL_NUMBERS.txt"), os.path.join(DL, "cr_FINAL_NUMBERS.txt"))
shutil.make_archive(os.path.join(DL, "cr_figs"), "zip", FIG)
print("copied to", DL, flush=True)
