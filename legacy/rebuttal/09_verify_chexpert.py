import torch
torch.multiprocessing.set_sharing_strategy('file_system')

import torch.nn as nn
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True  # 손상된 jpg도 최대한 로드 시도

import pandas as pd, numpy as np, os, glob
from sklearn.metrics import roc_auc_score

MIMIC_DIR = os.environ.get("TAESAN_ROOT", "./data") + "/mimic_cxr"
CKPT_DIR = os.environ.get("TAESAN_ROOT", "./data") + "/checkpoints"
device = "cuda" if torch.cuda.is_available() else "cpu"

CHEXPERT_ORDER = [
    "No Finding", "Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity",
    "Lung Lesion", "Edema", "Consolidation", "Pneumonia", "Atelectasis",
    "Pneumothorax", "Pleural Effusion", "Pleural Other", "Fracture", "Support Devices"
]

print("1) metadata + chexpert 로드 및 join...")
meta_df = pd.read_csv(os.path.join(MIMIC_DIR, "mimic-cxr-2.0.0-metadata.csv.gz"))
chexpert_df = pd.read_csv(os.path.join(MIMIC_DIR, "mimic-cxr-2.0.0-chexpert.csv.gz"))
merged = meta_df.merge(chexpert_df, on=["subject_id", "study_id"], how="inner")

img_files = glob.glob(os.path.join(MIMIC_DIR, "images", "*.jpg"))
img_path_map = {os.path.splitext(os.path.basename(p))[0]: p for p in img_files}
merged["path"] = merged["dicom_id"].map(img_path_map)
merged = merged.dropna(subset=["path"]).reset_index(drop=True)
print(f"이미지 매칭된 행 수: {len(merged)}")

for c in CHEXPERT_ORDER:
    merged[f"gt_{c}"] = (merged[c] == 1.0).astype(int)

sample_df = merged.sample(n=min(3000, len(merged)), random_state=0).reset_index(drop=True)

tfm = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
])

class CXRDataset(Dataset):
    def __init__(self, df, tfm):
        self.df = df
        self.tfm = tfm
    def __len__(self):
        return len(self.df)
    def __getitem__(self, i):
        row = self.df.iloc[i]
        try:
            img = Image.open(row["path"]).convert("L")
            x = self.tfm(img)
            ok = True
        except Exception as e:
            # 손상 파일은 0으로 채우고 valid=False 플래그로 표시, 나중에 제외
            x = torch.zeros(3, 224, 224)
            ok = False
        return x, i, ok

model = models.densenet121(weights=None)
model.classifier = nn.Linear(1024, 14)
state_dict = torch.load(os.path.join(CKPT_DIR, "densenet121_nih_arccal.pt"), map_location="cpu", weights_only=False)
model.load_state_dict(state_dict, strict=True)
model = model.to(device).eval()

ds = CXRDataset(sample_df, tfm)
dl = DataLoader(ds, batch_size=64, num_workers=0, shuffle=False)

all_probs = []
all_valid = []
with torch.no_grad():
    for x, idx, ok in dl:
        x = x.to(device)
        probs = torch.sigmoid(model(x)).cpu().numpy()
        all_probs.append(probs)
        all_valid.append(ok.numpy())
all_probs = np.concatenate(all_probs, axis=0)
all_valid = np.concatenate(all_valid, axis=0)

n_bad = (~all_valid).sum()
print(f"\n손상되어 제외된 이미지 수: {n_bad} / {len(sample_df)}")

sample_df = sample_df[all_valid].reset_index(drop=True)
all_probs = all_probs[all_valid]

print(f"\n=== CheXpert 순서 가설 검증 (유효 N={len(sample_df)}) ===")
aurocs = []
for i, cls in enumerate(CHEXPERT_ORDER):
    y = sample_df[f"gt_{cls}"].values
    p = all_probs[:, i]
    if y.sum() == 0 or y.sum() == len(y):
        print(f"{cls}: 양성 {int(y.sum())}개, AUROC 계산 불가")
        continue
    auc = roc_auc_score(y, p)
    aurocs.append(auc)
    print(f"{cls}: AUROC={auc:.4f}  (positive={int(y.sum())})")

print(f"\n평균 AUROC (CheXpert 순서): {np.mean(aurocs):.4f}")
print("-> 이 값이 0.75 이상이면 이 체크포인트는 NIH가 아니라 MIMIC-CXR/CheXpert로 학습된 모델임이 확정.")
