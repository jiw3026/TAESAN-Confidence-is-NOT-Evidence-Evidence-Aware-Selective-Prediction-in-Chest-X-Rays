import torch
torch.multiprocessing.set_sharing_strategy('file_system')
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
from PIL import Image
import pandas as pd, numpy as np, os

from pytorch_grad_cam import HiResCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

BASE = os.environ.get("TAESAN_ROOT", "./data") + "/taesan_rebuttal"
CKPT = os.path.join(BASE, "checkpoints_retrained", "FINAL_densenet121_nih.pt")
device = "cuda" if torch.cuda.is_available() else "cpu"
CLASSES = ["Atelectasis","Cardiomegaly","Consolidation","Edema","Effusion",
           "Emphysema","Fibrosis","Hernia","Infiltration","Mass","Nodule",
           "Pleural_Thickening","Pneumonia","Pneumothorax"]
IMG_SIZE, RESIZE_SIZE = 224, 256

bbox_df = pd.read_pickle(os.path.join(BASE, "groupA_results", "bbox_clean.pkl"))
gc_result = pd.read_csv(os.path.join(BASE, "groupC_bbox_validation.csv"))  # eligible 335장 목록 재사용
full_df = pd.read_pickle(os.path.join(BASE, "full_meta.pkl"))
test_df = full_df[full_df.split=="test"]
merged = bbox_df.merge(test_df[["image_id","path"]], on="image_id", how="inner")
eligible = merged[merged.image_id.isin(gc_result.image_id)].reset_index(drop=True)
print(f"eligible: {len(eligible)}장 (Grad-CAM 버전과 동일 셋)")

eval_tfm = transforms.Compose([
    transforms.Resize(RESIZE_SIZE), transforms.CenterCrop(IMG_SIZE),
    transforms.Grayscale(num_output_channels=3), transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
])

model = models.densenet121(weights=None)
model.classifier = nn.Linear(1024, len(CLASSES))
model.load_state_dict(torch.load(CKPT, map_location="cpu", weights_only=False), strict=True)
model = model.to(device).eval()
cam_extractor = HiResCAM(model=model, target_layers=[model.features])

def transform_bbox(bbox_x, bbox_y, bbox_w, bbox_h, orig_w, orig_h):
    if orig_w <= orig_h:
        new_w = RESIZE_SIZE; new_h = int(orig_h*RESIZE_SIZE/orig_w)
    else:
        new_h = RESIZE_SIZE; new_w = int(orig_w*RESIZE_SIZE/orig_h)
    sx, sy = new_w/orig_w, new_h/orig_h
    x0,y0,w0,h0 = bbox_x*sx, bbox_y*sy, bbox_w*sx, bbox_h*sy
    off_x, off_y = (new_w-IMG_SIZE)/2, (new_h-IMG_SIZE)/2
    xc, yc = max(0,x0-off_x), max(0,y0-off_y)
    xe, ye = min(IMG_SIZE,x0-off_x+w0), min(IMG_SIZE,y0-off_y+h0)
    return xc, yc, max(0,xe-xc), max(0,ye-yc)

results = []
for i, row in eligible.iterrows():
    img = Image.open(row["path"]).convert("L")
    orig_w, orig_h = img.size
    x = eval_tfm(img).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.sigmoid(model(x))
    top_idx = int(probs.argmax(dim=1).item())
    top_label = CLASSES[top_idx]
    if top_label != row["finding_label"]:
        continue  # class_match 조건 유지 (Grad-CAM 버전과 동일하게)
    cam = cam_extractor(input_tensor=x, targets=[ClassifierOutputTarget(top_idx)])[0]

    bx,by,bw,bh = transform_bbox(row["bbox_x"],row["bbox_y"],row["bbox_w"],row["bbox_h"],orig_w,orig_h)
    if bw<=0 or bh<=0:
        pointing_hit, mass_in_box = np.nan, np.nan
    else:
        y_max, x_max = np.unravel_index(np.argmax(cam), cam.shape)
        pointing_hit = int((bx<=x_max<=bx+bw) and (by<=y_max<=by+bh))
        x0i,y0i,x1i,y1i = int(bx),int(by),int(bx+bw),int(by+bh)
        mass_in_box = cam[y0i:y1i,x0i:x1i].sum()/(cam.sum()+1e-8)

    results.append(dict(image_id=row["image_id"], finding_label=row["finding_label"],
                         pointing_hit=pointing_hit, mass_in_box=mass_in_box))
    if i%50==0: print(f"{i}/{len(eligible)}", flush=True)

res_df = pd.DataFrame(results)
res_df.to_csv(os.path.join(BASE,"groupE_results","bbox_hirescam_validation.csv"), index=False)
print(f"완료: {len(res_df)}행")

# SEME_flag는 gradcam 버전 것 재사용해서 join
gc_result_slim = gc_result[["image_id","SEME_flag"]]
merged2 = res_df.merge(gc_result_slim, on="image_id", how="inner")
print("\n=== HiResCAM 기준 SEME(Grad-CAM 정의) vs Localization ===")
for flag, name in [(1,"SEME=yes"),(0,"SEME=no")]:
    sub = merged2[merged2.SEME_flag==flag]
    print(f"{name}: N={len(sub)}, pointing_hit={sub['pointing_hit'].mean():.4f}, mass_in_box={sub['mass_in_box'].mean():.4f}")

rng = np.random.default_rng(0)
yes_mass = merged2.loc[merged2.SEME_flag==1,"mass_in_box"].dropna().values
no_mass  = merged2.loc[merged2.SEME_flag==0,"mass_in_box"].dropna().values
diffs = [rng.choice(yes_mass,len(yes_mass),replace=True).mean()-rng.choice(no_mass,len(no_mass),replace=True).mean() for _ in range(2000)]
print(f"mass_in_box diff (yes-no): {np.mean(diffs):.4f}  95% CI [{np.percentile(diffs,2.5):.4f},{np.percentile(diffs,97.5):.4f}]")
