import torch, time
torch.multiprocessing.set_sharing_strategy('file_system')
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
from PIL import Image
import pandas as pd, numpy as np, os

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

BASE = os.environ.get("TAESAN_ROOT", "./data") + "/taesan_rebuttal"
CKPT = os.path.join(BASE, "checkpoints_retrained", "FINAL_densenet121_nih.pt")
device = "cuda" if torch.cuda.is_available() else "cpu"
CLASSES = ["Atelectasis","Cardiomegaly","Consolidation","Edema","Effusion",
           "Emphysema","Fibrosis","Hernia","Infiltration","Mass","Nodule",
           "Pleural_Thickening","Pneumonia","Pneumothorax"]
IMG_SIZE = 224

full_df = pd.read_pickle(os.path.join(BASE, "full_meta.pkl"))
sample = full_df[full_df.split=="test"].sample(n=200, random_state=0).reset_index(drop=True)
tfm = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(IMG_SIZE),
    transforms.Grayscale(num_output_channels=3), transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
])
model = models.densenet121(weights=None)
model.classifier = nn.Linear(1024, len(CLASSES))
model.load_state_dict(torch.load(CKPT, map_location="cpu", weights_only=False), strict=True)
model = model.to(device).eval()
cam_extractor = GradCAM(model=model, target_layers=[model.features])

imgs = [tfm(Image.open(r["path"]).convert("L")).unsqueeze(0).to(device) for _,r in sample.iterrows()]

# warmup
for x in imgs[:5]:
    with torch.no_grad(): model(x)
torch.cuda.synchronize() if device=="cuda" else None

t0=time.time()
for x in imgs:
    with torch.no_grad(): model(x)
torch.cuda.synchronize() if device=="cuda" else None
t_conf = (time.time()-t0)/len(imgs)*1000

t0=time.time()
for x in imgs:
    with torch.no_grad(): probs = torch.sigmoid(model(x))
    top_idx = int(probs.argmax(dim=1).item())
    cam = cam_extractor(input_tensor=x, targets=[ClassifierOutputTarget(top_idx)])[0]
torch.cuda.synchronize() if device=="cuda" else None
t_gradcam = (time.time()-t0)/len(imgs)*1000

rng = np.random.default_rng(0)
t0=time.time()
for x in imgs:
    with torch.no_grad(): probs = torch.sigmoid(model(x))
    top_idx = int(probs.argmax(dim=1).item())
    cam = cam_extractor(input_tensor=x, targets=[ClassifierOutputTarget(top_idx)])[0]
    cam_flat = cam.flatten()
    n_top = int(IMG_SIZE*IMG_SIZE*0.10)
    top_px = np.argpartition(-cam_flat, n_top)[:n_top]
    rand_px = rng.choice(IMG_SIZE*IMG_SIZE, size=n_top, replace=False)
    rt,ct = np.unravel_index(top_px,(IMG_SIZE,IMG_SIZE)); rr,cr = np.unravel_index(rand_px,(IMG_SIZE,IMG_SIZE))
    x_top=x.clone(); x_top[0,:,rt,ct]=0.0
    x_rand=x.clone(); x_rand[0,:,rr,cr]=0.0
    with torch.no_grad():
        model(x_top); model(x_rand)
torch.cuda.synchronize() if device=="cuda" else None
t_full = (time.time()-t0)/len(imgs)*1000

print(f"Classifier-only: {t_conf:.2f} ms/image")
print(f"+ Grad-CAM: {t_gradcam:.2f} ms/image (Grad-CAM overhead: {t_gradcam-t_conf:.2f} ms)")
print(f"Full TAESAN (Grad-CAM + top/random deletion): {t_full:.2f} ms/image (총 오버헤드: {t_full-t_conf:.2f} ms, {t_full/t_conf:.1f}x classifier-only)")

if device=="cuda":
    print(f"\nGPU memory peak: {torch.cuda.max_memory_allocated()/1e9:.2f} GB")

with open(os.path.join(BASE,"groupE_results","exp43_runtime.txt"),"w") as f:
    f.write(f"Classifier-only: {t_conf:.2f} ms/image\n")
    f.write(f"+ Grad-CAM: {t_gradcam:.2f} ms/image\n")
    f.write(f"Full TAESAN: {t_full:.2f} ms/image\n")
