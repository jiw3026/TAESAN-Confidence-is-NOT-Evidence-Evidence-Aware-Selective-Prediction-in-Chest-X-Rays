import torch
torch.multiprocessing.set_sharing_strategy('file_system')

import torch.nn as nn
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import pandas as pd, numpy as np, os, glob
from sklearn.metrics import roc_auc_score

MIMIC_DIR = os.environ.get("TAESAN_ROOT", "./data") + "/mimic_cxr"
CKPT_DIR = os.environ.get("TAESAN_ROOT", "./data") + "/checkpoints"
device = "cuda" if torch.cuda.is_available() else "cpu"

# CheXpert 표준 14-class 순서 (공식 논문 순서)
CHEXPERT_ORDER = [
    "No Finding", "Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity",
    "Lung Lesion", "Edema", "Consolidation", "Pneumonia", "Atelectasis",
    "Pneumothorax", "Pleural Effusion", "Pleural Other", "Fracture", "Support Devices"
]

print("1) chexpert 라벨 로드...")
chexpert_df = pd.read_csv(os.path.join(MIMIC_DIR, "mimic-cxr-2.0.0-chexpert.csv.gz"))
print("컬럼:", list(chexpert_df.columns))
print(chexpert_df.head(3))

print("\n2) 실제 존재하는 이미지 파일 목록 확인...")
img_files = glob.glob(os.path.join(MIMIC_DIR, "**", "*.jpg"), recursive=True) + \
            glob.glob(os.path.join(MIMIC_DIR, "**", "*.png"), recursive=True) + \
            glob.glob(os.path.join(MIMIC_DIR, "**", "*.dcm"), recursive=True)
print(f"이미지 파일 개수: {len(img_files)}")
print("샘플 5개:", img_files[:5])

if len(img_files) == 0:
    print("이미지 파일을 찾지 못함 - 폴더 구조를 다시 확인해야 함")
else:
    # dicom_id 또는 파일명으로 chexpert_df와 join 시도
    print("\n샘플 파일 경로 구조 분석 완료. 다음 스크립트에서 join 방식 결정.")
