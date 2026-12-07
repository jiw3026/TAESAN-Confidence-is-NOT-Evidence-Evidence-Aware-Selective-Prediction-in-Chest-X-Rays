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
CKPT_DIR = os.environ.get("TAESAN_ROOT", "./data") + "/checkpoints"

test_df = pd.read_pickle(os.path.join(BASE, "test_meta.pkl"))
sample_df = test_df.sample(n=3000, random_state=0).reset_index(drop=True)

device = "cuda" if torch.cuda.is_available() else "cpu"

ORDER_ALPHA = ["Atelectasis","Cardiomegaly","Consolidation","Edema","Effusion",
               "Emphysema","Fibrosis","Hernia","Infiltration","Mass","Nodule",
               "Pleural_Thickening","Pneumonia","Pneumothorax"]

# ---- 0) 원본 이미지 픽셀 통계부터 확인 ----
print("=== 이미지 raw 통계 확인 (5장) ===")
for p in sample_df["path"].head(5):
    img = Image.open(p)
    arr = np.array(img)
    print(f"{os.path.basename(p)}: mode={img.mode}, dtype={arr.dtype}, "
          f"shape={arr.shape}, min={arr.min()}, max={arr.max()}, mean={arr.mean():.2f}")

# ---- 1) 정규화 후보들 ----
NORMS = {
    "imagenet":      transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
    "half_half":     transforms.Normalize(mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5]),
    "no_norm":       None,  # ToTensor()만 적용 (0~1 범위)
}

def build_tfm(norm_key, size=224, resize_then_crop=True):
    ops = []
    if resize_then_crop:
        ops += [transforms.Resize(int(size*256/224)), transforms.CenterCrop(size)]
    else:
        ops += [transforms.Resize((size,size))]
    ops += [transforms.Grayscale(num_output_channels=3), transforms.ToTensor()]
    if NORMS[norm_key] is not None:
        ops += [NORMS[norm_key]]
    return transforms.Compose(ops)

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

def eval_combo(ckpt_path, tfm, order):
    model = models.densenet121(weights=None)
    model.classifier = nn.Linear(1024, 14)
    state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(state_dict, strict=True)
    model = model.to(device).eval()

    ds = CXRDatasetRaw(sample_df, tfm)
    dl = DataLoader(ds, batch_size=64, num_workers=0, shuffle=False)
    all_probs = []
    with torch.no_grad():
        for x, idx in dl:
            x = x.to(device)
            probs = torch.sigmoid(model(x)).cpu().numpy()
            all_probs.append(probs)
    all_probs = np.concatenate(all_probs, axis=0)

    aurocs = []
    for i, cls in enumerate(order):
        y = sample_df[f"gt_{cls}"].values
        p = all_probs[:, i]
        if y.sum() == 0 or y.sum() == len(y):
            continue
        aurocs.append(roc_auc_score(y, p))
    return np.mean(aurocs)

print("\n=== 2) 정규화 방식 3종 x 체크포인트 2종 (alphabetical order, resize256+crop224) ===")
results = {}
for ckpt_name in ["densenet121_nih_arccal.pt", "densenet121_nih_arccal_full.pt"]:
    ckpt_path = os.path.join(CKPT_DIR, ckpt_name)
    for norm_key in NORMS:
        tfm = build_tfm(norm_key, size=224, resize_then_crop=True)
        auc = eval_combo(ckpt_path, tfm, ORDER_ALPHA)
        results[(ckpt_name, norm_key)] = auc
        print(f"[{ckpt_name:35s}] [{norm_key:10s}] mean AUROC = {auc:.4f}")

print("\n=== 3) 최고 정규화로 해상도 320 테스트 (두 체크포인트 모두) ===")
best_norm = max(
    [k for k in results if k[0]=="densenet121_nih_arccal.pt"],
    key=lambda k: results[k]
)[1]
print(f"resize224 기준 최고 정규화: {best_norm}")
for ckpt_name in ["densenet121_nih_arccal.pt", "densenet121_nih_arccal_full.pt"]:
    ckpt_path = os.path.join(CKPT_DIR, ckpt_name)
    tfm = build_tfm(best_norm, size=320, resize_then_crop=True)
    auc = eval_combo(ckpt_path, tfm, ORDER_ALPHA)
    print(f"[{ckpt_name:35s}] [size=320, norm={best_norm}] mean AUROC = {auc:.4f}")

print("\n=== 전체 결과 요약 (내림차순) ===")
for k, v in sorted(results.items(), key=lambda x: -x[1]):
    print(f"{v:.4f}  <-  {k}")
