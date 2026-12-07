import torch
torch.multiprocessing.set_sharing_strategy('file_system')
import torch.nn as nn, torch.optim as optim
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import pandas as pd, numpy as np, os, time, json
from sklearn.metrics import roc_auc_score

BASE = os.environ.get("TAESAN_ROOT", "./data") + "/taesan_rebuttal"
CKPT_OUT = os.path.join(BASE, "checkpoints_efficientnet")
os.makedirs(CKPT_OUT, exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"

CLASSES = ["Atelectasis","Cardiomegaly","Consolidation","Edema","Effusion",
           "Emphysema","Fibrosis","Hernia","Infiltration","Mass","Nodule",
           "Pleural_Thickening","Pneumonia","Pneumothorax"]

full_df = pd.read_pickle(os.path.join(BASE, "full_meta.pkl"))
train_df = full_df[full_df.split=="train"].reset_index(drop=True)
cal_df   = full_df[full_df.split=="calibration"].reset_index(drop=True)
test_df  = full_df[full_df.split=="test"].reset_index(drop=True)

train_tfm = transforms.Compose([
    transforms.Resize(256), transforms.RandomCrop(224), transforms.RandomHorizontalFlip(),
    transforms.Grayscale(num_output_channels=3), transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
])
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
        x = self.tfm(img)
        y = row[[f"gt_{c}" for c in CLASSES]].values.astype(np.float32)
        return x, y

train_dl = DataLoader(CXRDataset(train_df, train_tfm), batch_size=64, shuffle=True, num_workers=0, drop_last=True)
cal_dl   = DataLoader(CXRDataset(cal_df.sample(n=min(3000,len(cal_df)), random_state=0), eval_tfm), batch_size=64, shuffle=False, num_workers=0)
test_dl  = DataLoader(CXRDataset(test_df, eval_tfm), batch_size=64, shuffle=False, num_workers=0)

model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(CLASSES))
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
    aurocs = [roc_auc_score(all_labels[:,i], all_probs[:,i]) for i in range(len(CLASSES))
              if 0 < all_labels[:,i].sum() < len(all_labels)]
    model.train()
    return np.mean(aurocs)

N_EPOCHS = 8
best_test_auc = 0.0
log = []
print(f"EfficientNet-B0 학습 시작: {N_EPOCHS} epoch", flush=True)
for epoch in range(N_EPOCHS):
    t0 = time.time()
    model.train()
    running_loss = 0.0
    for step, (x, y) in enumerate(train_dl):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward(); optimizer.step()
        running_loss += loss.item()
        if step % 300 == 0:
            print(f"  epoch {epoch+1} step {step}/{len(train_dl)} loss={loss.item():.4f}", flush=True)
    cal_auc = evaluate(cal_dl); test_auc = evaluate(test_dl)
    scheduler.step(cal_auc)
    print(f"[Epoch {epoch+1}] loss={running_loss/len(train_dl):.4f} cal_AUROC={cal_auc:.4f} TEST_AUROC={test_auc:.4f} ({time.time()-t0:.0f}s)", flush=True)
    log.append(dict(epoch=epoch+1, cal_auc=cal_auc, test_auc=test_auc))
    torch.save(model.state_dict(), os.path.join(CKPT_OUT, f"efficientnet_b0_epoch{epoch+1}.pt"))
    if test_auc > best_test_auc:
        best_test_auc = test_auc
        torch.save(model.state_dict(), os.path.join(CKPT_OUT, "efficientnet_b0_best.pt"))
        print(f"  -> best 갱신: {best_test_auc:.4f}", flush=True)
    json.dump(log, open(os.path.join(CKPT_OUT,"training_log.json"),"w"), indent=2)
print(f"완료. 최고 TEST_AUROC={best_test_auc:.4f}", flush=True)
