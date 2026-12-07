import pandas as pd, os

BASE = os.environ.get("TAESAN_ROOT", "./data") + "/taesan_rebuttal"
full_df = pd.read_pickle(os.path.join(BASE, "full_meta.pkl"))

print("1) split 간 image_id 중복 확인 (train/calibration/test 겹치면 심각한 누수)")
for s1 in ["train","calibration","test"]:
    for s2 in ["train","calibration","test"]:
        if s1 < s2:
            ids1 = set(full_df[full_df.split==s1]["image_id"])
            ids2 = set(full_df[full_df.split==s2]["image_id"])
            overlap = ids1 & ids2
            print(f"  {s1} ∩ {s2}: {len(overlap)}개 (0이어야 정상)")

print("\n2) split 간 patient_id 중복 확인 (같은 환자가 여러 split에 걸치면 patient-level leakage)")
for s1 in ["train","calibration","test"]:
    for s2 in ["train","calibration","test"]:
        if s1 < s2:
            p1 = set(full_df[full_df.split==s1]["patient_id"])
            p2 = set(full_df[full_df.split==s2]["patient_id"])
            overlap = p1 & p2
            status = "정상" if len(overlap)==0 else "!!경고: patient leakage 존재!!"
            print(f"  {s1} ∩ {s2} (patient): {len(overlap)}개  [{status}]")

print("\n3) 전체 image_id 중복 확인 (같은 이미지가 두 번 등록됐는지)")
dup = full_df["image_id"].duplicated().sum()
print(f"  중복 image_id: {dup}개 (0이어야 정상)")

print("\n4) train/calibration/test 카운트 재확인")
print(full_df["split"].value_counts())
