import torch
torch.multiprocessing.set_sharing_strategy('file_system')  # shm 64M 우회

import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import pandas as pd, numpy as np, os, time, json
from sklearn.metrics import roc_auc_score

BASE = os.environ.get("TAESAN_ROOT", "./data") + "/taesan_rebuttal"
CKPT_OUT = os.path.join(BASE, "checkpoints_retrained")
os.makedirs(CKPT_OUT, exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"

CLASSES = ["Atelectasis","Cardiomegaly","Consolidation","Edema","Effusion",
           "Emphysema","Fibrosis","Hernia","Infiltration","Mass","Nodule",
           "Pleural_Thickening","Pneumonia","Pneumothorax"]

full_df = pd.read_pickle(os.path.join(BASE, "full_meta.pkl"))
train_df = full_df[full_df.split == "train"].reset_index(drop=True)
cal_df   = full_df[full_df.split == "calibration"].reset_index(drop=True)
print(f"train: {len(train_df)}, calibration(monitoring용): {len(cal_df)}")

train_tfm = transforms.Compose([
    transforms.Resize(256),
    transforms.RandomCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
])
eval_tfm = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
])

class CXRDataset(Dataset):
    def __init__(self, df, tfm):
        self.df = df.reset_index(drop=True); self.tfm = tfm
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(row["path"]).convert("L")
        x = self.tfm(img)
        y = row[[f"gt_{c}" for c in CLASSES]].values.astype(np.float32)
        return x, y

train_ds = CXRDataset(train_df, train_tfm)
cal_ds   = CXRDataset(cal_df.sample(n=min(3000, len(cal_df)), random_state=0), eval_tfm)

# num_workers>0 시도 (file_system 전략으로 shm 우회됨). 문제 생기면 0으로 낮출 것.
NUM_WORKERS = 0
train_dl = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True, drop_last=True)
cal_dl   = DataLoader(cal_ds, batch_size=64, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

model = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
model.classifier = nn.Linear(1024, len(CLASSES))
model = model.to(device)

criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=1)

def evaluate(dl):
    model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for x, y in dl:
            x = x.to(device)
            probs = torch.sigmoid(model(x)).cpu().numpy()
            all_probs.append(probs); all_labels.append(y.numpy())
    all_probs = np.concatenate(all_probs); all_labels = np.concatenate(all_labels)
    aurocs = []
    for i in range(len(CLASSES)):
        y_i = all_labels[:, i]
        if y_i.sum() == 0 or y_i.sum() == len(y_i):
            continue
        aurocs.append(roc_auc_score(y_i, all_probs[:, i]))
    model.train()
    return np.mean(aurocs)

N_EPOCHS = 15
best_auc = 0.0
log = []
print(f"\n학습 시작: {N_EPOCHS} epoch, train={len(train_df)}장, batch=64")
for epoch in range(N_EPOCHS):
    t0 = time.time()
    model.train()
    running_loss = 0.0
    for step, (x, y) in enumerate(train_dl):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        if step % 200 == 0:
            print(f"  epoch {epoch+1} step {step}/{len(train_dl)}  loss={loss.item():.4f}")

    val_auc = evaluate(cal_dl)
    scheduler.step(val_auc)
    elapsed = time.time() - t0
    avg_loss = running_loss / len(train_dl)
    print(f"[Epoch {epoch+1}/{N_EPOCHS}] loss={avg_loss:.4f}  calibration_AUROC={val_auc:.4f}  ({elapsed:.0f}초)")
    log.append(dict(epoch=epoch+1, loss=avg_loss, val_auc=val_auc, elapsed=elapsed))

    ckpt_path = os.path.join(CKPT_OUT, f"densenet121_nih_epoch{epoch+1}.pt")
    torch.save(model.state_dict(), ckpt_path)
    if val_auc > best_auc:
        best_auc = val_auc
        torch.save(model.state_dict(), os.path.join(CKPT_OUT, "densenet121_nih_best.pt"))
        print(f"  -> best 갱신, 저장: densenet121_nih_best.pt (AUROC={best_auc:.4f})")

with open(os.path.join(CKPT_OUT, "training_log.json"), "w") as f:
    json.dump(log, f, indent=2)

print(f"\n학습 완료. 최고 calibration AUROC: {best_auc:.4f} (목표: 0.806 근처)")
print("다음: densenet121_nih_best.pt로 test set 최종 평가 -> 이 값이 0.78+ 나오면 그대로 F/B/Grad-CAM 파이프라인 진행")
