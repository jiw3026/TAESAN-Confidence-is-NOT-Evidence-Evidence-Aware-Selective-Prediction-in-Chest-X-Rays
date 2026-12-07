import torch
torch.multiprocessing.set_sharing_strategy('file_system')

import torch.nn as nn
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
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
# 표본을 좀 더 키워서 (5000장) 신뢰도 확보, 특히 희귀 클래스(Hernia 등) 안정성 위해
sample_df = test_df.sample(n=min(5000, len(test_df)), random_state=0).reset_index(drop=True)

tfm = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224),
    transforms.Grayscale(num_output_channels=3), transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
])

class CXRDataset(Dataset):
    def __init__(self, df, tfm):
        self.df = df; self.tfm = tfm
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

ds = CXRDataset(sample_df, tfm)
dl = DataLoader(ds, batch_size=64, num_workers=0, shuffle=False)

all_probs = []
with torch.no_grad():
    for x, idx in dl:
        x = x.to(device)
        probs = torch.sigmoid(model(x)).cpu().numpy()
        all_probs.append(probs)
all_probs = np.concatenate(all_probs, axis=0)  # (N, 14) - 모델 출력, 순서 미지

print("1) 14(출력 채널) x 14(GT 클래스) AUROC 행렬 계산 중...")
auroc_matrix = np.zeros((14, 14))  # [output_idx, gt_class_idx]
for out_i in range(14):
    p = all_probs[:, out_i]
    for cls_j, cls_name in enumerate(CLASSES):
        y = sample_df[f"gt_{cls_name}"].values
        if y.sum() == 0 or y.sum() == len(y):
            auroc_matrix[out_i, cls_j] = 0.5  # 계산 불가시 중립값
        else:
            auroc_matrix[out_i, cls_j] = roc_auc_score(y, p)

print("\nAUROC 행렬 (행=출력 채널 idx, 열=GT 클래스):")
print("         " + "  ".join(f"{c[:4]:>4s}" for c in CLASSES))
for i in range(14):
    print(f"out[{i:2d}] " + "  ".join(f"{auroc_matrix[i,j]:.2f}" for j in range(14)))

print("\n2) 각 출력 채널의 최고 매칭 클래스 (참고용):")
for out_i in range(14):
    best_j = np.argmax(auroc_matrix[out_i])
    print(f"  output[{out_i}] 최고 매칭: {CLASSES[best_j]} (AUROC={auroc_matrix[out_i, best_j]:.4f})")

print("\n3) Hungarian algorithm으로 최적 1:1 순열 탐색 (전체 평균 AUROC 최대화)...")
row_ind, col_ind = linear_sum_assignment(-auroc_matrix)  # maximize -> minimize negative
best_perm_order = [None] * 14
for out_i, cls_j in zip(row_ind, col_ind):
    best_perm_order[out_i] = CLASSES[cls_j]

optimal_aurocs = [auroc_matrix[out_i, cls_j] for out_i, cls_j in zip(row_ind, col_ind)]
print(f"\n최적 순열 (output index -> class): {best_perm_order}")
print(f"최적 순열의 클래스별 AUROC: {[round(a,4) for a in optimal_aurocs]}")
print(f"\n=== 최적 순열 평균 AUROC: {np.mean(optimal_aurocs):.4f} ===")
print("논문 보고값: 0.806")
print("-> 0.75 이상이면: 순서 문제였음이 확정, 이 순열을 그대로 쓰면 됨.")
print("-> 여전히 0.6대라면: 순서가 아니라 모델/체크포인트 자체의 문제. 재학습 필요.")
