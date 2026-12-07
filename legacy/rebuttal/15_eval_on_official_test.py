import torch
torch.multiprocessing.set_sharing_strategy('file_system')

import torch.nn as nn
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import pandas as pd, numpy as np, os, time
from sklearn.metrics import roc_auc_score

BASE = os.environ.get("TAESAN_ROOT", "./data") + "/taesan_rebuttal"
CKPT = os.path.join(BASE, "checkpoints_retrained", "densenet121_nih_epoch1_auroc0810.pt")
device = "cuda" if torch.cuda.is_available() else "cpu"

CLASSES = ["Atelectasis","Cardiomegaly","Consolidation","Edema","Effusion",
           "Emphysema","Fibrosis","Hernia","Infiltration","Mass","Nodule",
           "Pleural_Thickening","Pneumonia","Pneumothorax"]

test_df = pd.read_pickle(os.path.join(BASE, "test_meta.pkl"))  # 공식 25,596장 test split
print(f"공식 test set: {len(test_df)}장")

eval_tfm = transforms.Compose([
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
model.classifier = nn.Linear(1024, len(CLASSES))
model.load_state_dict(torch.load(CKPT, map_location="cpu", weights_only=False), strict=True)
model = model.to(device).eval()

ds = CXRDataset(test_df, eval_tfm)
dl = DataLoader(ds, batch_size=64, num_workers=0, shuffle=False)

print("전체 test set inference 시작...")
t0 = time.time()
all_probs = np.zeros((len(test_df), len(CLASSES)), dtype=np.float32)
with torch.no_grad():
    for x, idx in dl:
        x = x.to(device)
        probs = torch.sigmoid(model(x)).cpu().numpy()
        all_probs[idx.numpy()] = probs
print(f"완료: {time.time()-t0:.0f}초")

np.save(os.path.join(BASE, "official_test_probs_retrained.npy"), all_probs)

print("\n=== 공식 test set 클래스별 AUROC ===")
aurocs = []
for i, c in enumerate(CLASSES):
    y = test_df[f"gt_{c}"].values
    p = all_probs[:, i]
    if y.sum() == 0 or y.sum() == len(y):
        continue
    auc = roc_auc_score(y, p)
    aurocs.append(auc)
    print(f"{c}: AUROC={auc:.4f}  (positive={int(y.sum())})")

mean_auc = np.mean(aurocs)
print(f"\n=== 공식 test set 평균 AUROC: {mean_auc:.4f} ===")
print("논문 보고값: 0.806")
if mean_auc >= 0.78:
    print("-> 재현 성공으로 판단. 이 체크포인트로 F/B/Grad-CAM 파이프라인 진행 가능.")
elif mean_auc >= 0.70:
    print("-> 방향은 맞으나 다소 낮음. 몇 epoch 더 학습하면 개선 여지 있음.")
else:
    print("-> 예상보다 낮음. 원인 재점검 필요.")
