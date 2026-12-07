import sys, os, json, numpy as np, pandas as pd, torch
from PIL import Image
from torchvision import models, transforms
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

BASE = os.environ.get("TAESAN_ROOT", "./data") + "/taesan_rebuttal"; DL = os.environ.get("TAESAN_EXPORT", "./export")
ids = sys.argv[1:5]; assert len(ids) == 4, "usage: python cr_fig5.py <id_a> <id_b> <id_c> <id_d>"
CLASSES = json.load(open(os.path.join(BASE, "classes.json"))); CIDX = {c: i for i, c in enumerate(CLASSES)}
meta = pd.read_pickle(os.path.join(BASE, "full_meta.pkl"))
test = pd.read_csv(os.path.join(BASE, "gradcam_fb_test.csv")).merge(meta[["image_id", "path", "view", "finding_labels"]], on="image_id", how="left")
qF, qB = np.quantile(test.F, .2), np.quantile(test.B, .8)
dev = "cuda" if torch.cuda.is_available() else "cpu"
model = models.densenet121(weights=None); model.classifier = torch.nn.Linear(1024, len(CLASSES))
model.load_state_dict(torch.load(os.path.join(BASE, "checkpoints_retrained/FINAL_densenet121_nih.pt"), map_location="cpu", weights_only=False)); model.eval().to(dev)
tf = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
tv = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224)])
cam = GradCAM(model=model, target_layers=[model.features])
titles = ["(a) Conf-accept / TAESAN-reject\nwrong, severe mismatch", "(b) Both-accept, correct\nfaithful, low border evidence",
          "(c) AP No Finding\nTAESAN-reject", "(d) Shuffled-accept / TAESAN-reject\nwrong"]
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "pdf.fonttype": 42})
fig, axs = plt.subplots(1, 4, figsize=(12, 3.6))
for ax, iid, t in zip(axs, ids, titles):
    r = test[test.image_id == iid].iloc[0]; img = Image.open(r.path).convert("RGB")
    g = cam(input_tensor=tf(img).unsqueeze(0).to(dev), targets=[ClassifierOutputTarget(CIDX[r.top_pred_label])])[0]
    ax.imshow(show_cam_on_image(np.asarray(tv(img)).astype(np.float32) / 255., g, use_rgb=True)); ax.axis("off")
    ax.set_title(t, fontsize=12)
    seme = "yes" if (r.F <= qF or r.B >= qB) else "no"
    ax.text(4, 220, f"pred: {r.top_pred_label}\nconf: {r.conf:.3f}\nF (faith. gap): {r.F:.3f}\nB (border ratio): {r.B:.3f}\nSEME: {seme}",
            fontsize=11, color="white", va="bottom", bbox=dict(fc="black", alpha=0.6, ec="none", pad=2))
    print(iid, r["view"], r.top_pred_label, r.finding_labels, f"conf={r.conf:.3f} F={r.F:.3f} B={r.B:.3f} SEME={seme}")
plt.tight_layout(); plt.savefig(os.path.join(DL, "fig_qualitative.pdf")); plt.savefig(os.path.join(DL, "fig_qualitative_preview.png"), dpi=150)
del cam
print("saved:", os.path.join(DL, "fig_qualitative.pdf"))
