import pandas as pd, numpy as np, os

NIH = os.environ.get("TAESAN_ROOT", "./data") + "/nih_chestxray14"
BASE = os.environ.get("TAESAN_ROOT", "./data") + "/taesan_rebuttal"

bbox_df = pd.read_csv(os.path.join(NIH, "BBox_List_2017.csv"))
print("컬럼:", list(bbox_df.columns))
print(bbox_df.head())
print(f"\n총 bbox 행 수: {len(bbox_df)}")
print(f"고유 이미지 수: {bbox_df.iloc[:,0].nunique()}")
print(f"클래스별 개수:\n{bbox_df.iloc[:,1].value_counts()}")

test_df = pd.read_pickle(os.path.join(BASE, "test_meta.pkl"))
image_col = bbox_df.columns[0]
label_col = bbox_df.columns[1]

merged = bbox_df.merge(test_df[["image_id","path","top_pred_idx"] if "top_pred_idx" in test_df.columns else ["image_id","path"]],
                        left_on=image_col, right_on="image_id", how="inner")
print(f"\ntest set과 join된 bbox 이미지 수: {merged['image_id'].nunique()} / {bbox_df[image_col].nunique()}")
print(f"join된 bbox 행 수: {len(merged)}")

# NIH class name -> 우리 CLASSES 매핑 확인 (표기 차이 체크: Infiltrate vs Infiltration 등)
CLASSES = ["Atelectasis","Cardiomegaly","Consolidation","Edema","Effusion",
           "Emphysema","Fibrosis","Hernia","Infiltration","Mass","Nodule",
           "Pleural_Thickening","Pneumonia","Pneumothorax"]
bbox_classes = set(bbox_df[label_col].unique())
print(f"\nBBox 클래스 표기: {bbox_classes}")
print(f"매핑 안 되는 표기: {bbox_classes - set(CLASSES)}")

# 좌표 컬럼 확인 (보통 x,y,w,h 순서)
print(f"\n좌표 관련 컬럼 후보: {[c for c in bbox_df.columns if c not in [image_col, label_col]]}")
print(bbox_df.iloc[0])

merged.to_pickle(os.path.join(BASE, "groupA_results", "bbox_test_joined.pkl"))
print(f"\n저장: groupA_results/bbox_test_joined.pkl")

# 추가: Infiltrate -> Infiltration 매핑 수정 후 재저장
print("\n=== 클래스명 매핑 수정 ===")
bbox_df_fixed = bbox_df.copy()
bbox_df_fixed[label_col] = bbox_df_fixed[label_col].replace({"Infiltrate": "Infiltration"})
print(f"수정 후 클래스: {sorted(bbox_df_fixed[label_col].unique())}")

# 좌표 컬럼 정리 (원본 CSV의 이상한 컬럼명 정리)
bbox_clean = bbox_df_fixed.rename(columns={
    image_col: "image_id",
    label_col: "finding_label",
    "Bbox [x": "bbox_x",
    "y": "bbox_y",
    "w": "bbox_w",
    "h]": "bbox_h",
})[["image_id", "finding_label", "bbox_x", "bbox_y", "bbox_w", "bbox_h"]]

bbox_clean.to_pickle(os.path.join(BASE, "groupA_results", "bbox_clean.pkl"))
print(f"정리된 bbox 저장: groupA_results/bbox_clean.pkl ({len(bbox_clean)}행)")
print(bbox_clean.head())
