import torch
torch.multiprocessing.set_sharing_strategy('file_system')
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
import pandas as pd, numpy as np, os, time

from pytorch_grad_cam import HiResCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

BASE = os.environ.get("TAESAN_ROOT", "./data") + "/taesan_rebuttal"
CKPT = os.path.join(BASE, "checkpoints_retrained", "FINAL_densenet121_nih.pt")
device = "cuda" if torch.cuda.is_available() else "cpu"
CLASSES = ["Atelectasis","Cardiomegaly","Consolidation","Edema","Effusion",
           "Emphysema","Fibrosis","Hernia","Infiltration","Mass","Nodule",
           "Pleural_Thickening","Pneumonia","Pneumothorax"]
IMG_SIZE, TOP_FRAC, BORDER_MARGIN = 224, 0.10, 0.15

eligible = pd.read_pickle(os.path.join(BASE, "groupA_results", "mimic_full_eligible.pkl"))
pa_ap = eligible[eligible["ViewPosition"].isin(["PA","AP"])].reset_index(drop=True)
MIMIC_IMG_DIR = os.environ.get("TAESAN_ROOT", "./data") + "/mimic_cxr/images"
pa_ap["path"] = pa_ap["dicom_id"].apply(lambda d: os.path.join(MIMIC_IMG_DIR, f"{d}.jpg"))
pa_ap = pa_ap[pa_ap["path"].apply(os.path.exists)].reset_index(drop=True)

SHARED_MAP = {"Atelectasis":"Atelectasis","Cardiomegaly":"Cardiomegaly","Consolidation":"Consolidation",
              "Edema":"Edema","Effusion":"Pleural Effusion","Pneumonia":"Pneumonia","Pneumothorax":"Pneumothorax"}
for nih_c, chex_c in SHARED_MAP.items():
    pa_ap[f"gt_{nih_c}"] = (pa_ap[chex_c]==1.0).astype(int) if chex_c in pa_ap.columns else 0

eval_tfm = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(IMG_SIZE),
    transforms.Grayscale(num_output_channels=3), transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
])

model = models.densenet121(weights=None)
model.classifier = nn.Linear(1024, len(CLASSES))
model.load_state_dict(torch.load(CKPT, map_location="cpu", weights_only=False), strict=True)
model = model.to(device).eval()
cam_extractor = HiResCAM(model=model, target_layers=[model.features])

def bmask(size, margin):
    m = int(size*margin)
    mask = np.ones((size,size), dtype=bool); mask[m:size-m,m:size-m]=False
    return np.where(mask.flatten())[0]
BM_FLAT = bmask(IMG_SIZE, BORDER_MARGIN)

rng = np.random.default_rng(0)
results = []
t0 = time.time()
for i, row in pa_ap.iterrows():
    try:
        img = Image.open(row["path"]).convert("L")
        x = eval_tfm(img).unsqueeze(0).to(device)
    except Exception:
        continue
    with torch.no_grad():
        probs = torch.sigmoid(model(x))
    top_idx = int(probs.argmax(dim=1).item()); conf = float(probs[0,top_idx].item())
    cam = cam_extractor(input_tensor=x, targets=[ClassifierOutputTarget(top_idx)])[0]
    cam_flat = cam.flatten()
    B_ratio = cam_flat[BM_FLAT].sum()/(cam_flat.sum()+1e-8)
    n_top = int(IMG_SIZE*IMG_SIZE*TOP_FRAC)
    top_px = np.argpartition(-cam_flat, n_top)[:n_top]
    rand_px = rng.choice(IMG_SIZE*IMG_SIZE, size=n_top, replace=False)
    rt,ct = np.unravel_index(top_px,(IMG_SIZE,IMG_SIZE)); rr,cr = np.unravel_index(rand_px,(IMG_SIZE,IMG_SIZE))
    x_top=x.clone(); x_top[0,:,rt,ct]=0.0
    x_rand=x.clone(); x_rand[0,:,rr,cr]=0.0
    with torch.no_grad():
        p_top = torch.sigmoid(model(x_top))[0,top_idx].item()
        p_rand = torch.sigmoid(model(x_rand))[0,top_idx].item()
    F = (conf-p_top)-(conf-p_rand)
    results.append(dict(dicom_id=row["dicom_id"], view=row["ViewPosition"], conf=conf,
                         top_pred_label=CLASSES[top_idx], F=F, B=B_ratio,
                         **{f"gt_{c}": row[f"gt_{c}"] for c in SHARED_MAP}))
    if i % 300 == 0: print(f"{i}/{len(pa_ap)} ({time.time()-t0:.0f}s)", flush=True)

pd.DataFrame(results).to_csv(os.path.join(BASE, "mimic_hirescam_fb.csv"), index=False)
print(f"완료: {len(results)}행 저장", flush=True)
