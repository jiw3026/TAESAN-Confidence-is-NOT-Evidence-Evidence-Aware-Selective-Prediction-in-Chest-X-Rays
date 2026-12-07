import pandas as pd, os, glob

MIMIC = os.environ.get("TAESAN_ROOT", "./data") + "/mimic_cxr"

meta_df = pd.read_csv(os.path.join(MIMIC, "mimic-cxr-2.0.0-metadata.csv.gz"))
chexpert_df = pd.read_csv(os.path.join(MIMIC, "mimic-cxr-2.0.0-chexpert.csv.gz"))
split_df = pd.read_csv(os.path.join(MIMIC, "mimic-cxr-2.0.0-split.csv.gz"))

print(f"metadata 전체 행: {len(meta_df)}")
print(f"chexpert 전체 행: {len(chexpert_df)}")
print(f"split 분포:\n{split_df['split'].value_counts()}")

img_files = glob.glob(os.path.join(MIMIC, "images", "*.jpg"))
img_ids = set(os.path.splitext(os.path.basename(p))[0] for p in img_files)
print(f"\n실제 존재하는 이미지 파일: {len(img_ids)}")

merged = meta_df.merge(chexpert_df, on=["subject_id","study_id"], how="inner")
merged = merged.merge(split_df, on=["dicom_id","subject_id","study_id"], how="left")
merged["has_image"] = merged["dicom_id"].isin(img_ids)
eligible = merged[merged["has_image"]]

print(f"\nfull join eligible(이미지 존재): {len(eligible)}")
print(f"PA/AP 분포:\n{eligible['ViewPosition'].value_counts() if 'ViewPosition' in eligible.columns else '컬럼 확인 필요: ' + str(list(eligible.columns))}")

eligible.to_pickle(os.environ.get("TAESAN_ROOT", "./data") + "/taesan_rebuttal/groupA_results/mimic_full_eligible.pkl")
print("\n저장: groupA_results/mimic_full_eligible.pkl")
print(f"\n결론: 현재 로컬에 있는 이미지({len(img_ids)}장)만으로 #34(확장 MIMIC 평가) 진행 가능.")
print("2,240장보다 훨씬 큰 코호트로 확장 가능한지는 위 eligible 수로 판단.")
