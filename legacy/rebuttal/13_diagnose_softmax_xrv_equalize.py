import torch
torch.multiprocessing.set_sharing_strategy('file_system')

import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.transforms import functional as TF
from PIL import Image, ImageOps
import pandas as pd, numpy as np, os
from sklearn.metrics import roc_auc_score
from scipy.optimize import linear_sum_assignment

BASE = os.environ.get("TAESAN_ROOT", "./data") + "/taesan_rebuttal"
CKPT = os.environ.get("TAESAN_ROOT", "./data") + "/checkpoints/densenet121_nih_arccal.pt"
device = "cuda" if torch.cuda.is_available() else "cpu"

CLASSES = ["Atelectasis","Cardiomegaly","Consolidation","Edema","Effusion",
           "Emphysema","Fibrosis","Hernia","Infiltration","Mass","Nodule",
           "Pleural_Thickening","Pneumonia","Pneumothorax"]

test_df = pd.read_pickle(os.path.join(BASE, "test_meta.pkl"))
sample_df = test_df.sample(n=4000, random_state=0).reset_index(drop=True)

model = models.densenet121(weights=None)
model.classifier = nn.Linear(1024, 14)
state_dict = torch.load(CKPT, map_location="cpu", weights_only=False)
model.load_state_dict(state_dict, strict=True)
model = model.to(device).eval()

def xrv_normalize(img_pil):
    # torchxrayvision 스타일: [0,255] -> [-1024, 1024] 근사
    arr = np.array(img_pil).astype(np.float32)
    arr = (arr / 255.0) * 2048.0 - 1024.0
    arr = arr / 1024.0  # 최종적으로 대략 [-1,1] 근방 스케일 (모델 입력 정규화 관례에 맞춤)
    arr = np.stack([arr, arr, arr], axis=-1)  # 3채널 복제
    return torch.from_numpy(arr).permute(2, 0, 1).float()

VARIANTS = {
    "equalize_imagenet": transforms.Compose([
        transforms.Lambda(lambda img: ImageOps.equalize(img)),
        transforms.Resize(256), transforms.CenterCrop(224),
        transforms.Grayscale(num_output_channels=3), transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
    ]),
    "xrv_style": transforms.Compose([
        transforms.Resize(256), transforms.CenterCrop(224),
        transforms.Lambda(xrv_normalize),
    ]),
    "single_channel_mean_std": transforms.Compose([
        transforms.Resize(256), transforms.CenterCrop(224),
        transforms.Grayscale(num_output_channels=3), transforms.ToTensor(),
        transforms.Normalize(mean=[0.5,0.5,0.5], std=[0.25,0.25,0.25]),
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

def compute_best_perm_auroc(all_probs):
    auroc_matrix = np.zeros((14, 14))
    for out_i in range(14):
        p = all_probs[:, out_i]
        for cls_j, cls_name in enumerate(CLASSES):
            y = sample_df[f"gt_{cls_name}"].values
            if y.sum() == 0 or y.sum() == len(y):
                auroc_matrix[out_i, cls_j] = 0.5
            else:
                auroc_matrix[out_i, cls_j] = roc_auc_score(y, p)
    row_ind, col_ind = linear_sum_assignment(-auroc_matrix)
    optimal_aurocs = [auroc_matrix[i, j] for i, j in zip(row_ind, col_ind)]
    return np.mean(optimal_aurocs), auroc_matrix

# ---- 1) 전처리 3종 (sigmoid 디코딩) ----
for name, tfm in VARIANTS.items():
    ds = CXRDataset(sample_df, tfm)
    dl = DataLoader(ds, batch_size=64, num_workers=0, shuffle=False)
    all_probs = []
    with torch.no_grad():
        for x, idx in dl:
            x = x.to(device)
            probs = torch.sigmoid(model(x)).cpu().numpy()
            all_probs.append(probs)
    all_probs = np.concatenate(all_probs, axis=0)
    best_auc, _ = compute_best_perm_auroc(all_probs)
    print(f"[전처리={name:25s}] [디코딩=sigmoid] 최적순열 평균 AUROC = {best_auc:.4f}")

# ---- 2) baseline 전처리 + softmax 디코딩 ----
baseline_tfm = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224),
    transforms.Grayscale(num_output_channels=3), transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
])
ds = CXRDataset(sample_df, baseline_tfm)
dl = DataLoader(ds, batch_size=64, num_workers=0, shuffle=False)
all_logits = []
with torch.no_grad():
    for x, idx in dl:
        x = x.to(device)
        logits = model(x)
        all_logits.append(logits.cpu().numpy())
all_logits = np.concatenate(all_logits, axis=0)
all_probs_softmax = torch.softmax(torch.from_numpy(all_logits), dim=1).numpy()
best_auc, _ = compute_best_perm_auroc(all_probs_softmax)
print(f"[전처리=baseline_imagenet      ] [디코딩=softmax] 최적순열 평균 AUROC = {best_auc:.4f}")

# ---- 3) raw logit 자체로 AUROC (활성화 함수 무관하게 순위만 보면 sigmoid든 raw든 AUROC 동일해야 정상) ----
best_auc, _ = compute_best_perm_auroc(all_logits)
print(f"[전처리=baseline_imagenet      ] [디코딩=raw_logit] 최적순열 평균 AUROC = {best_auc:.4f}  (sigmoid와 같아야 정상)")

print("\n판단: 어느 조합이든 0.78+ 이면 그게 정답. 전부 0.7대에 머물면 재학습으로 전환.")
