import torch
torch.multiprocessing.set_sharing_strategy('file_system')

import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
from PIL import Image
import pandas as pd, numpy as np, os

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

BASE = os.environ.get("TAESAN_ROOT", "./data") + "/taesan_rebuttal"
CKPT = os.path.join(BASE, "checkpoints_retrained", "FINAL_densenet121_nih.pt")
device = "cuda" if torch.cuda.is_available() else "cpu"

CLASSES = ["Atelectasis","Cardiomegaly","Consolidation","Edema","Effusion",
           "Emphysema","Fibrosis","Hernia","Infiltration","Mass","Nodule",
           "Pleural_Thickening","Pneumonia","Pneumothorax"]

IMG_SIZE = 224
RESIZE_SIZE = 256
CROP_OFFSET = (RESIZE_SIZE - IMG_SIZE) // 2  # center crop offset = 16

bbox_df = pd.read_pickle(os.path.join(BASE, "groupA_results", "bbox_clean.pkl"))
full_df = pd.read_pickle(os.path.join(BASE, "full_meta.pkl"))
test_fb = pd.read_csv(os.path.join(BASE, "gradcam_fb_test.csv"))

test_df = full_df[full_df.split=="test"].reset_index(drop=True)
test = test_df.merge(test_fb, on="image_id", how="inner")

merged = bbox_df.merge(test[["image_id","path","top_pred_label","conf","F","B"]], on="image_id", how="inner")
print(f"bbox join된 test 이미지: {merged['image_id'].nunique()} (기대: 880)")

# eligible: top predicted class와 bbox class가 일치하는 경우만 (correctness-conditioned, exp #19 대비)
merged["class_match"] = (merged["finding_label"] == merged["top_pred_label"])
eligible = merged[merged["class_match"]].reset_index(drop=True)
print(f"top_pred == bbox class 일치하는 eligible box: {len(eligible)} / {len(merged)}")
print(eligible["finding_label"].value_counts())

# SEME flag 계산 (exp01과 동일 threshold, calibration 기준)
cal_fb = pd.read_csv(os.path.join(BASE, "gradcam_fb_calibration.csv"))
q_F_low  = np.quantile(cal_fb["F"], 0.20)
q_B_high = np.quantile(cal_fb["B"], 0.80)
eligible["SEME_flag"] = ((eligible["F"]<=q_F_low)|(eligible["B"]>=q_B_high)).astype(int)

eval_tfm = transforms.Compose([
    transforms.Resize(RESIZE_SIZE), transforms.CenterCrop(IMG_SIZE),
    transforms.Grayscale(num_output_channels=3), transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
])

model = models.densenet121(weights=None)
model.classifier = nn.Linear(1024, len(CLASSES))
model.load_state_dict(torch.load(CKPT, map_location="cpu", weights_only=False), strict=True)
model = model.to(device).eval()
cam_extractor = GradCAM(model=model, target_layers=[model.features])

def get_original_size(path):
    with Image.open(path) as im:
        return im.size  # (W,H)

def transform_bbox_to_model_space(bbox_x, bbox_y, bbox_w, bbox_h, orig_w, orig_h):
    """원본 이미지 좌표(NIH bbox, 보통 1024x1024 기준) -> Resize(256) -> CenterCrop(224) 좌표로 변환"""
    scale = RESIZE_SIZE / max(orig_w, orig_h)  # PIL Resize(256)은 짧은 변 기준이지만 NIH 이미지는 대부분 정사각형
    # torchvision Resize(int)는 짧은 변을 256으로 맞추고 종횡비 유지
    if orig_w <= orig_h:
        new_w = RESIZE_SIZE
        new_h = int(orig_h * RESIZE_SIZE / orig_w)
    else:
        new_h = RESIZE_SIZE
        new_w = int(orig_w * RESIZE_SIZE / orig_h)
    scale_x = new_w / orig_w
    scale_y = new_h / orig_h

    x0 = bbox_x * scale_x
    y0 = bbox_y * scale_y
    w0 = bbox_w * scale_x
    h0 = bbox_h * scale_y

    # center crop 224 offset (resize 후 이미지 중앙에서 224 잘라냄)
    off_x = (new_w - IMG_SIZE) / 2
    off_y = (new_h - IMG_SIZE) / 2

    x_crop = x0 - off_x
    y_crop = y0 - off_y

    # crop 밖으로 나가는 부분 clip
    x_crop_clipped = max(0, x_crop)
    y_crop_clipped = max(0, y_crop)
    x_end = min(IMG_SIZE, x_crop + w0)
    y_end = min(IMG_SIZE, y_crop + h0)
    w_clipped = max(0, x_end - x_crop_clipped)
    h_clipped = max(0, y_end - y_crop_clipped)

    return x_crop_clipped, y_crop_clipped, w_clipped, h_clipped

results = []
for i, row in eligible.iterrows():
    img = Image.open(row["path"]).convert("L")
    orig_w, orig_h = img.size
    x = eval_tfm(img).unsqueeze(0).to(device)

    with torch.no_grad():
        probs = torch.sigmoid(model(x))
    top_idx = int(probs.argmax(dim=1).item())

    target = [ClassifierOutputTarget(top_idx)]
    grayscale_cam = cam_extractor(input_tensor=x, targets=target)[0]  # (224,224)

    bx, by, bw, bh = transform_bbox_to_model_space(
        row["bbox_x"], row["bbox_y"], row["bbox_w"], row["bbox_h"], orig_w, orig_h)

    if bw <= 0 or bh <= 0:
        pointing_hit = np.nan
        mass_in_box = np.nan
    else:
        y_max, x_max = np.unravel_index(np.argmax(grayscale_cam), grayscale_cam.shape)
        pointing_hit = int((bx <= x_max <= bx+bw) and (by <= y_max <= by+bh))

        x0i, y0i, x1i, y1i = int(bx), int(by), int(bx+bw), int(by+bh)
        inside_sum = grayscale_cam[y0i:y1i, x0i:x1i].sum()
        total_sum = grayscale_cam.sum() + 1e-8
        mass_in_box = inside_sum / total_sum

    results.append(dict(
        image_id=row["image_id"], finding_label=row["finding_label"],
        SEME_flag=row["SEME_flag"], conf=row["conf"], F=row["F"], B=row["B"],
        pointing_hit=pointing_hit, mass_in_box=mass_in_box,
    ))
    if i % 50 == 0:
        print(f"{i}/{len(eligible)} 처리", flush=True)

res_df = pd.DataFrame(results)
res_df.to_csv(os.path.join(BASE, "groupC_bbox_validation.csv"), index=False)
print(f"\n저장 완료: groupC_bbox_validation.csv ({len(res_df)}행)")

print("\n=== #16: SEME vs Expert Localization ===")
for flag, name in [(1,"SEME=yes"),(0,"SEME=no")]:
    sub = res_df[res_df.SEME_flag==flag]
    print(f"{name}: N={len(sub)}, pointing_hit={sub['pointing_hit'].mean():.4f}, mass_in_box={sub['mass_in_box'].mean():.4f}")

# bootstrap diff CI
rng = np.random.default_rng(0)
yes_hits = res_df.loc[res_df.SEME_flag==1, "pointing_hit"].dropna().values
no_hits  = res_df.loc[res_df.SEME_flag==0, "pointing_hit"].dropna().values
diffs = []
for _ in range(2000):
    y_s = rng.choice(yes_hits, size=len(yes_hits), replace=True)
    n_s = rng.choice(no_hits, size=len(no_hits), replace=True)
    diffs.append(y_s.mean() - n_s.mean())
ci = np.percentile(diffs, [2.5,97.5])
print(f"\nDiff (SEME=yes - SEME=no) pointing_hit: {np.mean(diffs):.4f}  95% CI [{ci[0]:.4f}, {ci[1]:.4f}]")

print("\n=== #17: Confidence-accepted vs TAESAN-accepted 그룹 ===")
q_conf_tau = np.quantile(cal_fb["conf"], 0.2)  # 80% coverage
cal_score = cal_fb["conf"] + 0.7*cal_fb["F"] - 0.5*cal_fb["B"]
q_taesan_tau = np.quantile(cal_score, 0.2)

eligible_full = eligible.copy()
eligible_full["taesan_score"] = eligible_full["conf"] + 0.7*eligible_full["F"] - 0.5*eligible_full["B"]
conf_accept = eligible_full["conf"] >= q_conf_tau
taesan_accept = eligible_full["taesan_score"] >= q_taesan_tau

res_df["conf_accept"] = conf_accept.values
res_df["taesan_accept"] = taesan_accept.values

groups = {
    "Confidence-accepted": res_df[res_df.conf_accept],
    "TAESAN-accepted": res_df[res_df.taesan_accept],
    "Confidence-only (TAESAN이 버림)": res_df[res_df.conf_accept & ~res_df.taesan_accept],
    "TAESAN-only (Confidence가 버림)": res_df[~res_df.conf_accept & res_df.taesan_accept],
}
for name, g in groups.items():
    if len(g)==0:
        print(f"{name}: N=0")
        continue
    print(f"{name}: N={len(g)}, pointing_hit={g['pointing_hit'].mean():.4f}, mass_in_box={g['mass_in_box'].mean():.4f}")

print("\n완료. 결과 파일: groupC_bbox_validation.csv")
