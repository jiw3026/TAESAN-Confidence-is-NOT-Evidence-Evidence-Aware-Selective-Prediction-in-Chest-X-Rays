import os, json, time, numpy as np, pandas as pd, torch
from PIL import Image
from torchvision import models, transforms

BASE = os.environ.get("TAESAN_ROOT", "./data") + "/taesan_rebuttal"
OUT = os.path.join(BASE, "camera_ready"); os.makedirs(OUT, exist_ok=True)
CKPT = os.path.join(BASE, "checkpoints_retrained", "FINAL_densenet121_nih.pt")
IMG, RS, N_RAND, IOU_MAX = 224, 256, 30, 0.10
CLASSES = json.load(open(os.path.join(BASE, "classes.json")))
dev = "cuda" if torch.cuda.is_available() else "cpu"

gc = pd.read_csv(os.path.join(BASE, "groupC_bbox_validation.csv"))
bb = pd.read_pickle(os.path.join(BASE, "groupA_results", "bbox_clean.pkl"))
meta = pd.read_pickle(os.path.join(BASE, "full_meta.pkl"))
fb = pd.read_csv(os.path.join(BASE, "gradcam_fb_test.csv"))
print("bbox cols:", bb.columns.tolist()); print("meta cols:", meta.columns.tolist(), flush=True)
gc = gc.merge(fb[["image_id", "top_pred_idx", "top_pred_label"]], on="image_id", how="left")
gc = gc.merge(meta[["image_id", "path"]], on="image_id", how="left")
print(f"rows={len(gc)}  top_pred==finding_label: {(gc.top_pred_label == gc.finding_label).mean():.3f}", flush=True)

model = models.densenet121(weights=None)
model.classifier = torch.nn.Linear(1024, len(CLASSES))
model.load_state_dict(torch.load(CKPT, map_location="cpu", weights_only=False), strict=True)
model.eval().to(dev)
tf = transforms.Compose([transforms.Resize(RS), transforms.CenterCrop(IMG), transforms.ToTensor(),
                         transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

def to_model_box(x, y, w, h, W, H):
    if W <= H: nw, nh = RS, int(RS * H / W)
    else:      nh, nw = RS, int(RS * W / H)
    sx, sy = nw / W, nh / H
    ox, oy = int(round((nw - IMG) / 2.0)), int(round((nh - IMG) / 2.0))
    x0 = max(0, int(np.floor(x * sx - ox))); y0 = max(0, int(np.floor(y * sy - oy)))
    x1 = min(IMG, int(np.ceil((x + w) * sx - ox))); y1 = min(IMG, int(np.ceil((y + h) * sy - oy)))
    return x0, y0, x1, y1

def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy; ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / max(ua, 1)

rng = np.random.default_rng(0); rows = []; t0 = time.time()
for i, r in gc.iterrows():
    img = Image.open(r["path"]).convert("RGB"); W, H = img.size
    boxes = bb[(bb.image_id == r.image_id) & (bb.finding_label == r.finding_label)]
    if len(boxes) == 0:
        print("no box:", r.image_id, r.finding_label); continue
    bxs = [to_model_box(b.bbox_x, b.bbox_y, b.bbox_w, b.bbox_h, W, H) for b in boxes.itertuples()]
    tgt = (min(b[0] for b in bxs), min(b[1] for b in bxs), max(b[2] for b in bxs), max(b[3] for b in bxs))
    bw, bh = tgt[2] - tgt[0], tgt[3] - tgt[1]
    if bw <= 0 or bh <= 0:
        print("degenerate box:", r.image_id); continue
    rands, tries = [], 0
    while len(rands) < N_RAND and tries < 5000:
        tries += 1
        x0 = int(rng.integers(0, IMG - bw + 1)); y0 = int(rng.integers(0, IMG - bh + 1))
        cand = (x0, y0, x0 + bw, y0 + bh)
        if iou(cand, tgt) < IOU_MAX: rands.append(cand)
    t = tf(img)
    batch = [t]
    for bx in [tgt] + rands:
        o = t.clone(); o[:, bx[1]:bx[3], bx[0]:bx[2]] = 0.0; batch.append(o)
    k = int(r.top_pred_idx)
    with torch.no_grad():
        p = torch.sigmoid(model(torch.stack(batch).to(dev)))[:, k].cpu().numpy()
    p0, pb, pr = p[0], p[1], p[2:]
    drop_b, drop_r = p0 - pb, p0 - pr
    rows.append(dict(image_id=r.image_id, finding_label=r.finding_label, n_boxes=len(bxs), n_rand=len(rands),
                     area_frac=bw * bh / IMG**2, p0=p0, conf_saved=r.conf,
                     box_drop=drop_b, box_drop_rel=drop_b / max(p0, 1e-6),
                     rand_drop_mean=drop_r.mean(), rand_drop_sd=drop_r.std(),
                     box_sens=drop_b - drop_r.mean(), box_pctile=(drop_r < drop_b).mean()))
    if i % 50 == 0: print(f"{i}/{len(gc)} ({time.time()-t0:.0f}s)", flush=True)

out = pd.DataFrame(rows); out.to_csv(os.path.join(OUT, "cr_box_occlusion.csv"), index=False)
print(f"saved {len(out)} rows | preprocessing check max|p0-conf_saved|={np.abs(out.p0-out.conf_saved).max():.5f}", flush=True)
print("BOX-OCCLUSION DONE", flush=True)
