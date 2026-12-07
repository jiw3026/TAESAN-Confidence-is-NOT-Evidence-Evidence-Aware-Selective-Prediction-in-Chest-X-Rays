import torch
torch.multiprocessing.set_sharing_strategy('file_system')
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
import torchvision.transforms.functional as TF
from PIL import Image
import pandas as pd, numpy as np, os, time

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

BASE = os.environ.get("TAESAN_ROOT", "./data") + "/taesan_rebuttal"
CKPT = os.path.join(BASE, "checkpoints_retrained", "FINAL_densenet121_nih.pt")
device = "cuda" if torch.cuda.is_available() else "cpu"
CLASSES = ["Atelectasis","Cardiomegaly","Consolidation","Edema","Effusion",
           "Emphysema","Fibrosis","Hernia","Infiltration","Mass","Nodule",
           "Pleural_Thickening","Pneumonia","Pneumothorax"]
IMG_SIZE, TOP_FRAC = 224, 0.10

full_df = pd.read_pickle(os.path.join(BASE, "full_meta.pkl"))
test_df = full_df[full_df.split=="test"].sample(n=1500, random_state=2).reset_index(drop=True)  # 새 서브샘플(비용 절감)

eval_tfm = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(IMG_SIZE),
    transforms.Grayscale(num_output_channels=3), transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
])

model = models.densenet121(weights=None)
model.classifier = nn.Linear(1024, len(CLASSES))
model.load_state_dict(torch.load(CKPT, map_location="cpu", weights_only=False), strict=True)
model = model.to(device).eval()
cam_extractor = GradCAM(model=model, target_layers=[model.features])

# ImageNet mean (정규화된 텐서 공간에서 "회색 평균값" 채우기 = 0.0, 이미 원 논문 기본값)
def occlude(x, rows, cols, mode):
    x_occ = x.clone()
    if mode == "zero":
        x_occ[0,:,rows,cols] = 0.0
    elif mode == "mean":
        m = x[0].mean(dim=(1,2), keepdim=True)  # per-channel mean of this image
        for c in range(3):
            x_occ[0,c,rows,cols] = m[c,0,0]
    elif mode == "blur":
        blurred = TF.gaussian_blur(x, kernel_size=[15,15], sigma=[5.0,5.0])
        x_occ[0,:,rows,cols] = blurred[0,:,rows,cols]
    return x_occ

results = []
t0 = time.time()
for i, row in test_df.iterrows():
    img = Image.open(row["path"]).convert("L")
    x = eval_tfm(img).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.sigmoid(model(x))
    top_idx = int(probs.argmax(dim=1).item()); conf = float(probs[0,top_idx].item())
    cam = cam_extractor(input_tensor=x, targets=[ClassifierOutputTarget(top_idx)])[0]
    cam_flat = cam.flatten()
    n_top = int(IMG_SIZE*IMG_SIZE*TOP_FRAC)
    top_px = np.argpartition(-cam_flat, n_top)[:n_top]
    rt, ct = np.unravel_index(top_px, (IMG_SIZE,IMG_SIZE))

    row_result = dict(image_id=row["image_id"], conf=conf, top_pred_label=CLASSES[top_idx])

    # #26: random deletion, 5개 서로 다른 seed
    for seed in range(5):
        rng_s = np.random.default_rng(seed)
        rand_px = rng_s.choice(IMG_SIZE*IMG_SIZE, size=n_top, replace=False)
        rr, cr = np.unravel_index(rand_px, (IMG_SIZE,IMG_SIZE))
        x_top = occlude(x, rt, ct, "zero")
        x_rand = occlude(x, rr, cr, "zero")
        with torch.no_grad():
            p_top = torch.sigmoid(model(x_top))[0,top_idx].item()
            p_rand = torch.sigmoid(model(x_rand))[0,top_idx].item()
        row_result[f"F_randseed{seed}"] = (conf-p_top)-(conf-p_rand)

    # #27: occlusion baseline 종류 (top-region만, random은 seed0 재사용)
    rng0 = np.random.default_rng(0)
    rand_px0 = rng0.choice(IMG_SIZE*IMG_SIZE, size=n_top, replace=False)
    rr0, cr0 = np.unravel_index(rand_px0, (IMG_SIZE,IMG_SIZE))
    for mode in ["zero", "mean", "blur"]:
        x_top_m = occlude(x, rt, ct, mode)
        x_rand_m = occlude(x, rr0, cr0, mode)
        with torch.no_grad():
            p_top_m = torch.sigmoid(model(x_top_m))[0,top_idx].item()
            p_rand_m = torch.sigmoid(model(x_rand_m))[0,top_idx].item()
        row_result[f"F_occ_{mode}"] = (conf-p_top_m)-(conf-p_rand_m)

    results.append(row_result)
    if i % 100 == 0: print(f"{i}/{len(test_df)} ({time.time()-t0:.0f}s)", flush=True)

out = pd.DataFrame(results)
out.to_csv(os.path.join(BASE, "random_occlusion_robustness_raw.csv"), index=False)
print(f"완료: {len(out)}행", flush=True)
