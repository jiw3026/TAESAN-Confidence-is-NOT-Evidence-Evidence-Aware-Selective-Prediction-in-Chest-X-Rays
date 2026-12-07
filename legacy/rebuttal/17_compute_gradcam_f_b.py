import torch
torch.multiprocessing.set_sharing_strategy('file_system')

import torch.nn as nn
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import pandas as pd, numpy as np, os, time, sys

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

BASE = os.environ.get("TAESAN_ROOT", "./data") + "/taesan_rebuttal"
CKPT = os.path.join(BASE, "checkpoints_retrained", "FINAL_densenet121_nih.pt")
device = "cuda" if torch.cuda.is_available() else "cpu"

CLASSES = ["Atelectasis","Cardiomegaly","Consolidation","Edema","Effusion",
           "Emphysema","Fibrosis","Hernia","Infiltration","Mass","Nodule",
           "Pleural_Thickening","Pneumonia","Pneumothorax"]

BORDER_MARGIN = 0.15   # outer 15%
TOP_FRAC = 0.10        # top-10% saliency deletion
IMG_SIZE = 224
BATCH_SIZE = 32        # GPU 메모리 여유 감안, 다른 프로세스와 공유중이므로 보수적으로

eval_tfm = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(IMG_SIZE),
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

target_layers = [model.features]  # 마지막 conv feature map (norm5 이전 conv 구조 전체)
cam_extractor = GradCAM(model=model, target_layers=target_layers)

def build_border_mask(size, margin_frac):
    m = int(size * margin_frac)
    mask = np.ones((size, size), dtype=bool)
    mask[m:size-m, m:size-m] = False  # True = border region
    return mask

BORDER_MASK = build_border_mask(IMG_SIZE, BORDER_MARGIN)  # (224,224) bool
BORDER_MASK_FLAT_IDX = np.where(BORDER_MASK.flatten())[0]

def compute_batch(df_batch_tensor, indices_np):
    """
    df_batch_tensor: (B,3,224,224) normalized tensor on CPU
    returns dict of arrays: conf, top_idx, F, B_ratio
    """
    x = df_batch_tensor.to(device)
    B = x.shape[0]

    # 1) baseline forward -> top predicted class, confidence
    with torch.no_grad():
        logits = model(x)
        probs = torch.sigmoid(logits)
    top_idx = probs.argmax(dim=1)              # (B,)
    conf = probs[torch.arange(B), top_idx]      # (B,)

    # 2) Grad-CAM (top predicted class 기준) - requires grad, no no_grad context
    targets = [ClassifierOutputTarget(int(top_idx[i].item())) for i in range(B)]
    grayscale_cam = cam_extractor(input_tensor=x, targets=targets)  # (B, 224, 224) numpy, [0,1]

    # 3) Border ratio B(x)
    cam_flat = grayscale_cam.reshape(B, -1)  # (B, 224*224)
    border_sum = cam_flat[:, BORDER_MASK_FLAT_IDX].sum(axis=1)
    total_sum = cam_flat.sum(axis=1) + 1e-8
    B_ratio = border_sum / total_sum

    # 4) Top-10% occlusion vs random occlusion -> F(x)
    n_top_pixels = int(IMG_SIZE * IMG_SIZE * TOP_FRAC)
    x_top_occ = x.clone()
    x_rand_occ = x.clone()
    rng = np.random.default_rng(0)

    for i in range(B):
        cam_i_flat = grayscale_cam[i].flatten()
        top_pixel_idx = np.argpartition(-cam_i_flat, n_top_pixels)[:n_top_pixels]
        rand_pixel_idx = rng.choice(IMG_SIZE*IMG_SIZE, size=n_top_pixels, replace=False)

        rows_t, cols_t = np.unravel_index(top_pixel_idx, (IMG_SIZE, IMG_SIZE))
        rows_r, cols_r = np.unravel_index(rand_pixel_idx, (IMG_SIZE, IMG_SIZE))

        # 정규화된 텐서 공간에서 occlusion = 0으로 채움 (ImageNet 정규화 기준 대략 평균에 해당)
        x_top_occ[i, :, rows_t, cols_t] = 0.0
        x_rand_occ[i, :, rows_r, cols_r] = 0.0

    with torch.no_grad():
        probs_top_occ = torch.sigmoid(model(x_top_occ))
        probs_rand_occ = torch.sigmoid(model(x_rand_occ))

    conf_top_occ = probs_top_occ[torch.arange(B), top_idx]
    conf_rand_occ = probs_rand_occ[torch.arange(B), top_idx]

    delta_top = (conf - conf_top_occ).detach().cpu().numpy()
    delta_rand = (conf - conf_rand_occ).detach().cpu().numpy()
    F = delta_top - delta_rand

    return dict(
        idx=indices_np,
        conf=conf.detach().cpu().numpy(),
        top_pred_idx=top_idx.detach().cpu().numpy(),
        F=F,
        B=B_ratio,
        delta_top=delta_top,
        delta_rand=delta_rand,
    )

def process_split(df, split_name, resume=True):
    out_csv = os.path.join(BASE, f"gradcam_fb_{split_name}.csv")
    done_indices = set()
    if resume and os.path.exists(out_csv):
        prev = pd.read_csv(out_csv)
        done_indices = set(prev["row_idx"].tolist())
        print(f"[{split_name}] 기존 결과 {len(done_indices)}개 발견, 이어서 진행")

    ds = CXRDataset(df, eval_tfm)
    dl = DataLoader(ds, batch_size=BATCH_SIZE, num_workers=0, shuffle=False)

    results = []
    t0 = time.time()
    n_done_this_run = 0
    for x, idx in dl:
        idx_np = idx.numpy()
        if done_indices and all(i in done_indices for i in idx_np):
            continue  # 이미 처리된 배치는 건너뜀

        out = compute_batch(x, idx_np)
        for k in range(len(idx_np)):
            row_idx = int(out["idx"][k])
            results.append(dict(
                row_idx=row_idx,
                image_id=df.iloc[row_idx]["image_id"],
                conf=float(out["conf"][k]),
                top_pred_idx=int(out["top_pred_idx"][k]),
                top_pred_label=CLASSES[int(out["top_pred_idx"][k])],
                F=float(out["F"][k]),
                B=float(out["B"][k]),
                delta_top=float(out["delta_top"][k]),
                delta_rand=float(out["delta_rand"][k]),
            ))
        n_done_this_run += len(idx_np)

        if n_done_this_run % (BATCH_SIZE * 20) == 0:
            elapsed = time.time() - t0
            print(f"[{split_name}] {n_done_this_run}/{len(df)} 처리 ({elapsed:.0f}초 경과)", flush=True)
            # 중간 저장 (재시작 대비)
            pd.DataFrame(results).to_csv(out_csv, mode='a', header=not os.path.exists(out_csv), index=False)
            results = []

    if results:
        pd.DataFrame(results).to_csv(out_csv, mode='a', header=not os.path.exists(out_csv), index=False)

    print(f"[{split_name}] 완료: {out_csv}")

if __name__ == "__main__":
    full_df = pd.read_pickle(os.path.join(BASE, "full_meta.pkl"))
    test_df = full_df[full_df.split == "test"].reset_index(drop=True)
    cal_df  = full_df[full_df.split == "calibration"].reset_index(drop=True)

    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    if which in ("test", "both"):
        print(f"=== TEST SET ({len(test_df)}장) 처리 시작 ===")
        process_split(test_df, "test")
    if which in ("calibration", "both"):
        print(f"=== CALIBRATION SET ({len(cal_df)}장) 처리 시작 ===")
        process_split(cal_df, "calibration")

    print("\n전체 완료.")
