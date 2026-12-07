import torch
torch.multiprocessing.set_sharing_strategy('file_system')
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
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
N_RANDOM_SEEDS = 5
FILL_METHODS = ["zero", "mean", "blur"]

full_df = pd.read_pickle(os.path.join(BASE, "full_meta.pkl"))
test_df = full_df[full_df.split=="test"].sample(n=3000, random_state=1).reset_index(drop=True)  # border_deletion과 동일 샘플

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

import torchvision.transforms.functional as TF

def apply_fill(x, rows, cols, method):
    x2 = x.clone()
    if method == "zero":
        x2[0,:,rows,cols] = 0.0
    elif method == "mean":
        x2[0,:,rows,cols] = x[0].mean()
    elif method == "blur":
        blurred = TF.gaussian_blur(x[0], kernel_size=15, sigma=5.0)
        x2[0,:,rows,cols] = blurred[:,rows,cols]
    return x2

results = []
t0 = time.time()
rng_master = np.random.default_rng(0)
for i, row in test_df.iterrows():
    img = Image.open(row["path"]).convert("L")
    x = eval_tfm(img).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.sigmoid(model(x))
    top_idx = int(probs.argmax(dim=1).item())
    conf = float(probs[0, top_idx].item())

    target = [ClassifierOutputTarget(top_idx)]
    cam = cam_extractor(input_tensor=x, targets=target)[0]
    cam_flat = cam.flatten()
    n_top = int(IMG_SIZE*IMG_SIZE*TOP_FRAC)
    top_px = np.argpartition(-cam_flat, n_top)[:n_top]
    rt, ct = np.unravel_index(top_px, (IMG_SIZE,IMG_SIZE))

    row_result = dict(image_id=row["image_id"], conf=conf, top_pred_label=CLASSES[top_idx])

    # #26: top occlusion 고정(zero-fill), random occlusion을 5개 시드로 반복 -> F의 seed간 분산
    x_top_zero = apply_fill(x, rt, ct, "zero")
    with torch.no_grad():
        p_top_zero = torch.sigmoid(model(x_top_zero))[0, top_idx].item()
    F_randseeds = []
    for s in range(N_RANDOM_SEEDS):
        rng = np.random.default_rng(1000+s)
        rand_px = rng.choice(IMG_SIZE*IMG_SIZE, size=n_top, replace=False)
        rr, cr = np.unravel_index(rand_px, (IMG_SIZE,IMG_SIZE))
        x_rand = apply_fill(x, rr, cr, "zero")
        with torch.no_grad():
            p_rand = torch.sigmoid(model(x_rand))[0, top_idx].item()
        F_randseeds.append((conf-p_top_zero) - (conf-p_rand))
    row_result["F_randseed_mean"] = np.mean(F_randseeds)
    row_result["F_randseed_std"] = np.std(F_randseeds)

    # #27: occlusion 채우기 방식 3종 (top/random 동일 시드 사용)
    rng_fixed = np.random.default_rng(0)
    rand_px_fixed = rng_fixed.choice(IMG_SIZE*IMG_SIZE, size=n_top, replace=False)
    rr_f, cr_f = np.unravel_index(rand_px_fixed, (IMG_SIZE,IMG_SIZE))
    for method in FILL_METHODS:
        x_top_m = apply_fill(x, rt, ct, method)
        x_rand_m = apply_fill(x, rr_f, cr_f, method)
        with torch.no_grad():
            p_top_m = torch.sigmoid(model(x_top_m))[0, top_idx].item()
            p_rand_m = torch.sigmoid(model(x_rand_m))[0, top_idx].item()
        row_result[f"F_fill_{method}"] = (conf-p_top_m) - (conf-p_rand_m)

    results.append(row_result)
    if i % 200 == 0:
        print(f"{i}/{len(test_df)} ({time.time()-t0:.0f}s)", flush=True)

out = pd.DataFrame(results)
out.to_csv(os.path.join(BASE, "random_occlusion_robustness_raw.csv"), index=False)
print(f"완료: {len(out)}행 저장", flush=True)
