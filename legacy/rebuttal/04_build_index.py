import pandas as pd
import glob, os, json

BASE = os.environ.get("TAESAN_ROOT", "./data") + "/nih_chestxray14"
OUT = os.environ.get("TAESAN_ROOT", "./data") + "/taesan_rebuttal"

CLASSES = ["Atelectasis","Cardiomegaly","Consolidation","Edema","Effusion",
           "Emphysema","Fibrosis","Hernia","Infiltration","Mass","Nodule",
           "Pleural_Thickening","Pneumonia","Pneumothorax"]

print("1) 이미지 경로 인덱스 구축 중...")
paths = glob.glob(os.path.join(BASE, "images_*", "images", "*.png"))
print(f"   총 이미지 파일: {len(paths)}")
idx = {os.path.basename(p): p for p in paths}

print("2) Data_Entry_2017.csv 로드...")
df = pd.read_csv(os.path.join(BASE, "Data_Entry_2017.csv"))
df = df.rename(columns={
    "Image Index": "image_id",
    "Finding Labels": "finding_labels",
    "Patient ID": "patient_id",
    "Patient Age": "age",
    "Patient Gender": "gender",
    "View Position": "view",
})
df["path"] = df["image_id"].map(idx)
missing = df["path"].isna().sum()
print(f"   경로 매칭 안 된 이미지: {missing} (0이어야 정상)")

print("3) 14-class multi-label 원핫 인코딩...")
for c in CLASSES:
    df[f"gt_{c}"] = df["finding_labels"].apply(lambda s: int(c in str(s).split("|")))
df["gt_no_finding"] = (df["finding_labels"] == "No Finding").astype(int)

print("4) train_val / test split 부여...")
with open(os.path.join(BASE, "test_list.txt")) as f:
    test_ids = set(x.strip() for x in f if x.strip())
with open(os.path.join(BASE, "train_val_list.txt")) as f:
    trainval_ids = set(x.strip() for x in f if x.strip())

def assign_split(img_id):
    if img_id in test_ids:
        return "test"
    elif img_id in trainval_ids:
        return "trainval"
    else:
        return "unknown"

df["official_split"] = df["image_id"].apply(assign_split)
print(df["official_split"].value_counts())

print("5) trainval 내에서 patient-level calibration 서브셋 생성 (원본 calib split 불명 -> 새로 정의)")
# 주의: 원 논문의 정확한 calibration split(13,103장)은 코드 유실로 재현 불가.
# 모델은 이미 frozen이므로, threshold 추정용 calibration은 test와 겹치지 않는 새 patient-level split이면 충분함.
trainval_df = df[df.official_split == "trainval"]
patients = trainval_df["patient_id"].unique()
import numpy as np
rng = np.random.default_rng(42)
rng.shuffle(patients)
n_cal_patients = int(len(patients) * (13103 / 86523))  # 논문 비율 근사
cal_patients = set(patients[:n_cal_patients])
df["split"] = df["official_split"]
df.loc[(df.official_split == "trainval") & (df.patient_id.isin(cal_patients)), "split"] = "calibration"
df.loc[(df.official_split == "trainval") & (~df.patient_id.isin(cal_patients)), "split"] = "train"

print(df["split"].value_counts())

test_df = df[df.split == "test"].reset_index(drop=True)
cal_df = df[df.split == "calibration"].reset_index(drop=True)

print(f"6) 저장: test={len(test_df)}, calibration={len(cal_df)}")
test_df.to_pickle(os.path.join(OUT, "test_meta.pkl"))
cal_df.to_pickle(os.path.join(OUT, "calibration_meta.pkl"))
df.to_pickle(os.path.join(OUT, "full_meta.pkl"))

with open(os.path.join(OUT, "classes.json"), "w") as f:
    json.dump(CLASSES, f)

print("완료. 다음: 05 스크립트로 inference 돌려서 AUROC 0.806 근처인지 검증.")
