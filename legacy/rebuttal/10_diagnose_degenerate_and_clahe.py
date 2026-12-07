import torch
torch.multiprocessing.set_sharing_strategy('file_system')

import torch.nn as nn
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import pandas as pd, numpy as np, os
from sklearn.metrics import roc_auc_score
import cv2

BASE = os.environ.get("TAESAN_ROOT", "./data") + "/taesan_rebuttal"
CKPT = os.environ.get("TAESAN_ROOT", "./data") + "/checkpoints/densenet121_nih_arccal.pt"
device = "cuda" if torch.cuda.is_available() else "cpu"

ORDER_ALPHA = ["Atelectasis","Cardiomegaly","Consolidation","Edema","Effusion",
               "Emphysema","Fibrosis","Hernia","Infiltration","Mass","Nodule",
               "Pleural_Thickening","Pneumonia","Pneumothorax"]

test_df = pd.read_pickle(os.path.join(BASE, "test_meta.pkl"))
sample_df = test_df.sample(n=1500, random_state=0).reset_index(drop=True)

model = models.densenet121(weights=None)
model.classifier = nn.Linear(1024, 14)
state_dict = torch.load(CKPT, map_location="cpu", weights_only=False)
model.load_state_dict(state_dict, strict=True)
model = model.to(device).eval()

def clahe_transform(img_pil):
    arr = np.array(img_pil)  # uint8, 0-255, single channel
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    arr = clahe.apply(arr)
    return Image.fromarray(arr)

VARIANTS = {
    "baseline_imagenet": transforms.Compose([
        transforms.Resize(256), transforms.CenterCrop(224),
        transforms.Grayscale(num_output_channels=3), transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
    ]),
    "clahe_imagenet": transforms.Compose([
        transforms.Lambda(clahe_transform),
        transforms.Resize(256), transforms.CenterCrop(224),
        transforms.Grayscale(num_output_channels=3), transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
    ]),
    "no_crop_direct224": transforms.Compose([
        transforms.Resize((224,224)),
        transforms.Grayscale(num_output_channels=3), transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
    ]),
    "inverted_pixels": transforms.Compose([
        transforms.Lambda(lambda img: Image.fromarray(255 - np.array(img))),
        transforms.Resize(256), transforms.CenterCrop(224),
        transforms.Grayscale(num_output_channels=3), transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
    ]),
}

class CXRDataset(Dataset):
    def __init__(self, df, tfm):
        self.df = df; self.tfm = tfm
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(row["path"]).convert("L")
        return self.tfm(img), i

for name, tfm in VARIANTS.items():
    ds = CXRDataset(sample_df, tfm)
    dl = DataLoader(ds, batch_size=64, num_workers=0, shuffle=False)
    all_logits, all_probs = [], []
    with torch.no_grad():
        for x, idx in dl:
            x = x.to(device)
            logits = model(x)
            probs = torch.sigmoid(logits)
            all_logits.append(logits.cpu().numpy())
            all_probs.append(probs.cpu().numpy())
    all_logits = np.concatenate(all_logits, axis=0)
    all_probs = np.concatenate(all_probs, axis=0)

    print(f"\n===== {name} =====")
    print(f"logit stats: mean={all_logits.mean():.3f}, std={all_logits.std():.3f}, "
          f"min={all_logits.min():.3f}, max={all_logits.max():.3f}")
    print(f"prob stats:  mean={all_probs.mean():.3f}, std={all_probs.std():.3f}")
    # per-class 표준편차가 거의 0이면 degenerate(모든 이미지에 대해 거의 같은 값 출력)
    per_class_std = all_probs.std(axis=0)
    print(f"per-class prob std (0에 가까우면 collapse 의심): {np.round(per_class_std, 4)}")

    aurocs = []
    for i, cls in enumerate(ORDER_ALPHA):
        y = sample_df[f"gt_{cls}"].values
        p = all_probs[:, i]
        if y.sum() == 0 or y.sum() == len(y):
            continue
        aurocs.append(roc_auc_score(y, p))
    print(f"mean AUROC (alphabetical order): {np.mean(aurocs):.4f}")
