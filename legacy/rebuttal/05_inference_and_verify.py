import torch
torch.multiprocessing.set_sharing_strategy('file_system')  # shm 문제 회피

import torch.nn as nn
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import pandas as pd, numpy as np, json, os
from sklearn.metrics import roc_auc_score

BASE = os.environ.get("TAESAN_ROOT", "./data") + "/taesan_rebuttal"
CKPT = os.environ.get("TAESAN_ROOT", "./data") + "/checkpoints/densenet121_nih_arccal.pt"

with open(os.path.join(BASE, "classes.json")) as f:
    CLASSES = json.load(f)
print("사용 클래스 순서 (가설):", CLASSES)

test_df = pd.read_pickle(os.path.join(BASE, "test_meta.pkl"))
print(f"test set: {len(test_df)}장")

device = "cuda" if torch.cuda.is_available() else "cpu"

model = models.densenet121(weights=None)
model.classifier = nn.Linear(1024, len(CLASSES))
state_dict = torch.load(CKPT, map_location="cpu", weights_only=False)
missing, unexpected = model.load_state_dict(state_dict, strict=True)
print("load_state_dict 결과 - missing:", missing, "unexpected:", unexpected)
model = model.to(device).eval()

tfm = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
])

class CXRDataset(Dataset):
    def __init__(self, df):
        self.df = df.reset_index(drop=True)
    def __len__(self):
        return len(self.df)
    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(row["path"]).convert("L")
        x = tfm(img)
        labels = row[[f"gt_{c}" for c in CLASSES]].values.astype(np.float32)
        return x, labels, i

sample_df = test_df.sample(n=min(3000, len(test_df)), random_state=0)
ds = CXRDataset(sample_df)
# num_workers=0: shm에 전혀 의존하지 않음 (메인 프로세스에서 직접 로딩, 조금 느리지만 안전)
dl = DataLoader(ds, batch_size=64, num_workers=0, shuffle=False, pin_memory=True)

all_probs, all_labels = [], []
with torch.no_grad():
    for x, y, idx in dl:
        x = x.to(device)
        logits = model(x)
        probs = torch.sigmoid(logits).cpu().numpy()
        all_probs.append(probs)
        all_labels.append(y.numpy())

all_probs = np.concatenate(all_probs, axis=0)
all_labels = np.concatenate(all_labels, axis=0)

print("\n=== 클래스별 AUROC (3000장 샘플) ===")
aurocs = []
for i, c in enumerate(CLASSES):
    y = all_labels[:, i]
    p = all_probs[:, i]
    if y.sum() == 0 or y.sum() == len(y):
        print(f"{c}: 양성/음성 하나만 존재, AUROC 계산 불가")
        continue
    auc = roc_auc_score(y, p)
    aurocs.append(auc)
    print(f"{c}: AUROC={auc:.4f}  (positive={int(y.sum())})")

print(f"\n평균 AUROC: {np.mean(aurocs):.4f}  (논문 보고값: 0.806)")
print("-> 이 값이 0.75~0.85 범위면 클래스 순서/전처리가 대체로 맞는 것으로 판단 가능.")
print("-> 크게 벗어나면(예: 0.5대) 클래스 순서를 바꿔서 재시도 필요.")
