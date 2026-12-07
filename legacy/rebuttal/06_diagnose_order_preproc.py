import torch
torch.multiprocessing.set_sharing_strategy('file_system')

import torch.nn as nn
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import pandas as pd, numpy as np, json, os
from sklearn.metrics import roc_auc_score

BASE = os.environ.get("TAESAN_ROOT", "./data") + "/taesan_rebuttal"
CKPT = os.environ.get("TAESAN_ROOT", "./data") + "/checkpoints/densenet121_nih_arccal.pt"

test_df = pd.read_pickle(os.path.join(BASE, "test_meta.pkl"))
sample_df = test_df.sample(n=3000, random_state=0).reset_index(drop=True)

device = "cuda" if torch.cuda.is_available() else "cpu"

# ---- 후보 클래스 순서들 ----
ORDER_ALPHA = ["Atelectasis","Cardiomegaly","Consolidation","Edema","Effusion",
               "Emphysema","Fibrosis","Hernia","Infiltration","Mass","Nodule",
               "Pleural_Thickening","Pneumonia","Pneumothorax"]

# CheXNet(arnoweng 등 공개 구현체)에서 널리 쓰이는 표준 순서
ORDER_CHEXNET = ["Atelectasis","Cardiomegaly","Effusion","Infiltration","Mass",
                  "Nodule","Pneumonia","Pneumothorax","Consolidation","Edema",
                  "Emphysema","Fibrosis","Pleural_Thickening","Hernia"]

# Data_Entry_2017.csv에 라벨이 처음 등장하는 순서
full_df = pd.read_pickle(os.path.join(BASE, "full_meta.pkl"))
seen = []
for labels in full_df["finding_labels"]:
    for l in str(labels).split("|"):
        if l not in seen and l != "No Finding":
            seen.append(l)
ORDER_APPEARANCE = seen
print("등장순서 기반 후보:", ORDER_APPEARANCE)

CANDIDATE_ORDERS = {
    "alphabetical": ORDER_ALPHA,
    "chexnet_standard": ORDER_CHEXNET,
    "first_appearance": ORDER_APPEARANCE,
}

# ---- 전처리 후보들 ----
PREPROCS = {
    "resize256_crop224": transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
    ]),
    "direct_resize224": transforms.Compose([
        transforms.Resize((224,224)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
    ]),
}

model = models.densenet121(weights=None)
model.classifier = nn.Linear(1024, 14)
state_dict = torch.load(CKPT, map_location="cpu", weights_only=False)
model.load_state_dict(state_dict, strict=True)
model = model.to(device).eval()

class CXRDatasetRaw(Dataset):
    def __init__(self, df, tfm):
        self.df = df
        self.tfm = tfm
    def __len__(self):
        return len(self.df)
    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(row["path"]).convert("L")
        return self.tfm(img), i

results = {}
for prep_name, tfm in PREPROCS.items():
    ds = CXRDatasetRaw(sample_df, tfm)
    dl = DataLoader(ds, batch_size=64, num_workers=0, shuffle=False)
    all_probs = []
    with torch.no_grad():
        for x, idx in dl:
            x = x.to(device)
            probs = torch.sigmoid(model(x)).cpu().numpy()
            all_probs.append(probs)
    all_probs = np.concatenate(all_probs, axis=0)  # (N, 14), 모델 출력 순서 고정

    for order_name, order in CANDIDATE_ORDERS.items():
        aurocs = []
        for i, cls in enumerate(order):
            y = sample_df[f"gt_{cls}"].values
            p = all_probs[:, i]
            if y.sum() == 0 or y.sum() == len(y):
                continue
            aurocs.append(roc_auc_score(y, p))
        mean_auc = np.mean(aurocs)
        results[(prep_name, order_name)] = mean_auc
        print(f"[{prep_name:20s}] [{order_name:18s}] mean AUROC = {mean_auc:.4f}")

print("\n=== 결과 요약 (내림차순) ===")
for (prep, order), auc in sorted(results.items(), key=lambda x: -x[1]):
    print(f"{auc:.4f}  <-  preprocessing={prep}, class_order={order}")

best = max(results.items(), key=lambda x: x[1])
print(f"\n최고 조합: {best[0]} -> AUROC {best[1]:.4f}")
print("논문 보고값 0.806과 비교해서 이 조합이 맞는지 판단.")
