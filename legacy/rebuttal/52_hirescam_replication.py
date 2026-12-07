import torch
torch.multiprocessing.set_sharing_strategy('file_system')
import torch.nn as nn
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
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

full_df = pd.read_pickle(os.path.join(BASE, "full_meta.pkl"))
test_df = full_df[full_df.split=="test"].sample(n=5000, random_state=0).reset_index(drop=True)
cal_df  = full_df[full_df.split=="calibration"].sample(n=3000, random_state=0).reset_index(drop=True)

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

def build_border_mask(size, margin_frac):
    m = int(size*margin_frac)
    mask = np.ones((size,size), dtype=bool); mask[m:size-m, m:size-m] = False
    return mask
BM_FLAT = np.where(build_border_mask(IMG_SIZE, BORDER_MARGIN).flatten())[0]

def process(df, name):
    rng = np.random.default_rng(0)
    results = []
    t0 = time.time()
    for i, row in df.iterrows():
        img = Image.open(row["path"]).convert("L")
        x = eval_tfm(img).unsqueeze(0).to(device)
        with torch.no_grad():
            probs = torch.sigmoid(model(x))
        top_idx = int(probs.argmax(dim=1).item())
        conf = float(probs[0, top_idx].item())

        target = [ClassifierOutputTarget(top_idx)]
        cam = cam_extractor(input_tensor=x, targets=target)[0]
        cam_flat = cam.flatten()
        B_ratio = cam_flat[BM_FLAT].sum() / (cam_flat.sum()+1e-8)

        n_top = int(IMG_SIZE*IMG_SIZE*TOP_FRAC)
        top_px = np.argpartition(-cam_flat, n_top)[:n_top]
        rand_px = rng.choice(IMG_SIZE*IMG_SIZE, size=n_top, replace=False)
        rt, ct = np.unravel_index(top_px, (IMG_SIZE,IMG_SIZE))
        rr, cr = np.unravel_index(rand_px, (IMG_SIZE,IMG_SIZE))
        x_top = x.clone(); x_top[0,:,rt,ct]=0.0
        x_rand = x.clone(); x_rand[0,:,rr,cr]=0.0
        with torch.no_grad():
            p_top = torch.sigmoid(model(x_top))[0, top_idx].item()
            p_rand = torch.sigmoid(model(x_rand))[0, top_idx].item()
        F = (conf-p_top) - (conf-p_rand)

        results.append(dict(image_id=row["image_id"], conf=conf,
                             top_pred_label=CLASSES[top_idx], F=F, B=B_ratio))
        if i % 500 == 0:
            print(f"[{name}] {i}/{len(df)} ({time.time()-t0:.0f}s)", flush=True)
    out = pd.DataFrame(results)
    out.to_csv(os.path.join(BASE, f"hirescam_fb_{name}.csv"), index=False)
    print(f"[{name}] 완료: {len(out)}행", flush=True)

process(test_df, "test_sub5000")
process(cal_df, "cal_sub3000")
