import torch
torch.multiprocessing.set_sharing_strategy('file_system')

import torch.nn as nn
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import pandas as pd, numpy as np, os, time
from sklearn.metrics import roc_auc_score
from scipy.optimize import linear_sum_assignment

BASE = os.environ.get("TAESAN_ROOT", "./data") + "/taesan_rebuttal"
CKPT = os.environ.get("TAESAN_ROOT", "./data") + "/checkpoints/densenet121_nih_arccal.pt"
device = "cuda" if torch.cuda.is_available() else "cpu"

CLASSES = ["Atelectasis","Cardiomegaly","Consolidation","Edema","Effusion",
           "Emphysema","Fibrosis","Hernia","Infiltration","Mass","Nodule",
           "Pleural_Thickening","Pneumonia","Pneumothorax"]

test_df = pd.read_pickle(os.path.join(BASE, "test_meta.pkl"))
print(f"전체 test set: {len(test_df)}장 -- 전부 사용")

for c in CLASSES:
    n_pos = test_df[f"gt_{c}"].sum()
    print(f"  {c}: positive={n_pos}")

tfm = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224),
    transforms.Grayscale(num_output_channels=3), transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
])

class CXRDataset(Dataset):
    def __init__(self, df, tfm):
        self.df = df.reset_index(drop=True); self.tfm = tfm
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(row["path"]).convert("L")
        return self.tfm(img), i

model = models.densenet121(weights=None)
model.classifier = nn.Linear(1024, 14)
state_dict = torch.load(CKPT, map_location="cpu", weights_only=False)
model.load_state_dict(state_dict, strict=True)
model = model.to(device).eval()

ds = CXRDataset(test_df, tfm)
dl = DataLoader(ds, batch_size=128, num_workers=0, shuffle=False)

print("\n전체 test set inference 시작 (25,596장, num_workers=0이라 시간이 좀 걸림)...")
t0 = time.time()
all_probs = np.zeros((len(test_df), 14), dtype=np.float32)
with torch.no_grad():
    for x, idx in dl:
        x = x.to(device)
        probs = torch.sigmoid(model(x)).cpu().numpy()
        all_probs[idx.numpy()] = probs
        if idx[0].item() % 2560 == 0:
            elapsed = time.time() - t0
            print(f"  진행: {idx[0].item()}/{len(test_df)}  ({elapsed:.0f}초 경과)")

print(f"inference 완료: {time.time()-t0:.0f}초")
np.save(os.path.join(BASE, "full_test_probs.npy"), all_probs)
print("저장: full_test_probs.npy (다음 단계에서 재사용 가능, 재추론 불필요)")

print("\n14x14 AUROC 행렬 계산...")
auroc_matrix = np.zeros((14, 14))
for out_i in range(14):
    p = all_probs[:, out_i]
    for cls_j, cls_name in enumerate(CLASSES):
        y = test_df[f"gt_{cls_name}"].values
        if y.sum() == 0 or y.sum() == len(y):
            auroc_matrix[out_i, cls_j] = 0.5
        else:
            auroc_matrix[out_i, cls_j] = roc_auc_score(y, p)

print("\nAUROC 행렬:")
print("         " + "  ".join(f"{c[:4]:>4s}" for c in CLASSES))
for i in range(14):
    print(f"out[{i:2d}] " + "  ".join(f"{auroc_matrix[i,j]:.2f}" for j in range(14)))

row_ind, col_ind = linear_sum_assignment(-auroc_matrix)
best_perm_order = [None]*14
for out_i, cls_j in zip(row_ind, col_ind):
    best_perm_order[out_i] = CLASSES[cls_j]
optimal_aurocs = [auroc_matrix[out_i, cls_j] for out_i, cls_j in zip(row_ind, col_ind)]

print(f"\n최적 순열: {best_perm_order}")
for cls, auc in zip(best_perm_order, optimal_aurocs):
    print(f"  {cls}: {auc:.4f}")
print(f"\n=== 전체 test set 기준 최적 순열 평균 AUROC: {np.mean(optimal_aurocs):.4f} ===")
print("논문 보고값: 0.806")
print()
print("판단 기준:")
print("  0.78+ : 순서 문제 확정, 이 순열로 전체 파이프라인 진행 가능")
print("  0.70~0.78: 애매함 -> comorbidity 구조 때문일 수도, 재학습 대비 필요")
print("  0.70 미만: 이 체크포인트는 논문에서 쓴 최종 모델이 아닐 가능성 높음 -> 재학습 권장")
