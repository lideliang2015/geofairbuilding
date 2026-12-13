# -*- coding: utf-8 -*-
"""
GeoFair-Building v1.0
T0-2: build tile_master.csv
- 补 city
- 统一 settlement_type
- 加 is_georeferenced / subset
- 计算 per-tile IoU / Precision / Recall / F1
- 合并输出 tile_master.csv
- 输出 metadata_gap_report.md
"""

import os
import re
import numpy as np
import pandas as pd
import cv2

# =========================
# 0. 路径配置（按实际修改）
# =========================
BASE_DIR       = r"E:\GeoFair-Building-v1.0"
SPLITS_PATH    = os.path.join(BASE_DIR, "splits.csv")
REVISION_DIR   = r"E:\experiments_v1.0_revision"
ORIGINAL_DIR   = r"E:\experiments_v1.0_original"
OUT_DIR        = os.path.join(REVISION_DIR, "tile_master")
PRED_DIR       = r"E:\experiments_v1.0_revision\predictions"  # baseline 预测掩膜目录
IOU_THRESHOLD  = 0.5   # 若原稿用 argmax，改为 None

os.makedirs(OUT_DIR, exist_ok=True)

# =========================
# 1. 读取 splits.csv
# =========================
df = pd.read_csv(SPLITS_PATH)
print(f"[1] 读取 splits.csv: {len(df)} 行")

# 统一列名（兼容 longitude/latitude 与 lon/lat）
if "longitude" in df.columns and "lon" not in df.columns:
    df = df.rename(columns={"longitude": "lon", "latitude": "lat"})

# =========================
# 2. 补 city
# =========================
def get_city(row):
    src = row["source"]
    if src == "Inria":
        base = os.path.splitext(os.path.basename(str(row["original_image"])))[0]
        base = re.sub(r"-w\d+$", "", base)  # tyrol-w29 -> tyrol
        return base.capitalize()
    if src == "SpaceNet_AOI5":
        return "Khartoum"
    if src == "SpaceNet_RIO":
        return "Rio de Janeiro"
    if src == "WHU_Aerial":
        return "Christchurch"
    if src == "WHU_Satellite_II":
        return "East Asia (city unknown)"
    return "unknown"

df["city"] = df.apply(get_city, axis=1)
print(f"[2] city 补全: 缺失 {df['city'].isna().sum()}")

# =========================
# 3. 统一 settlement_type
# =========================
def unify_settlement(row):
    st = str(row["settlement_type"]).strip()
    bd = float(row["building_density"]) if pd.notna(row["building_density"]) else np.nan
    if st == "urban":
        if pd.isna(bd):
            return "suburban"
        if bd > 0.30:
            return "urban_high_density"
        elif bd >= 0.15:
            return "urban_medium_density"
        else:
            return "suburban"
    return st

df["settlement_type"] = df.apply(unify_settlement, axis=1)
print(f"[3] settlement_type 统一后类别: {sorted(df['settlement_type'].unique().tolist())}")

# =========================
# 4. is_georeferenced / subset
# =========================
df["is_georeferenced"] = (df["source"] != "WHU_Satellite_II").astype(int)

def get_subset(row):
    tags = ["full"]
    if row["split"] == "test":
        tags.append("test")
        if row["is_georeferenced"] == 1:
            tags.append("geo")
    return "|".join(tags)

df["subset"] = df.apply(get_subset, axis=1)
print(f"[4] is_georeferenced=1: {(df['is_georeferenced']==1).sum()}, =0: {(df['is_georeferenced']==0).sum()}")
print(f"    test 行数: {df['subset'].str.contains('test').sum()}, geo 行数: {df['subset'].str.contains('geo').sum()}")

# =========================
# 5. 计算 per-tile 指标
# =========================
def read_mask(path):
    m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if m is None:
        return None
    return m

def compute_metrics(pred_path, label_path):
    pred = read_mask(pred_path)
    label = read_mask(label_path)
    if pred is None or label is None:
        return np.nan, np.nan, np.nan, np.nan

    if IOU_THRESHOLD is None:
        pred_b = (pred > 127).astype(np.uint8)
    else:
        pred_b = (pred > int(255 * IOU_THRESHOLD)).astype(np.uint8)
    label_b = (label > 127).astype(np.uint8)

    inter = np.logical_and(pred_b, label_b).sum()
    union = np.logical_or(pred_b, label_b).sum()
    tp = inter
    fp = np.logical_and(pred_b, 1 - label_b).sum()
    fn = np.logical_and(1 - pred_b, label_b).sum()

    iou  = 1.0 if union == 0 else inter / union
    prec = 1.0 if (tp + fp) == 0 else tp / (tp + fp)
    rec  = 1.0 if (tp + fn) == 0 else tp / (tp + fn)
    f1   = 0.0 if (prec + rec) == 0 else 2 * prec * rec / (prec + rec)
    return iou, prec, rec, f1

rows = []
missing_pred = []
for _, r in df.iterrows():
    tile_id   = r["tile_id"]
    pred_path = os.path.join(PRED_DIR, f"{tile_id}.png")
    label_path = os.path.join(BASE_DIR, str(r["label_path"]).replace("/", os.sep))

    if not os.path.exists(pred_path):
        missing_pred.append(tile_id)
        rows.append({"tile_id": tile_id, "IoU": np.nan, "Precision": np.nan, "Recall": np.nan, "F1": np.nan})
        continue

    iou, prec, rec, f1 = compute_metrics(pred_path, label_path)
    rows.append({"tile_id": tile_id, "IoU": iou, "Precision": prec, "Recall": rec, "F1": f1})

metrics_df = pd.DataFrame(rows)
print(f"[5] per-tile 指标完成: 缺失预测 {len(missing_pred)} 个")

# 保存 per_tile_iou.csv
metrics_df.to_csv(os.path.join(OUT_DIR, "per_tile_iou.csv"), index=False)

# =========================
# 6. 合并 tile_master
# =========================
master = df.merge(metrics_df, on="tile_id", how="left")

final_cols = [
    "tile_id", "city", "country", "continent", "source",
    "settlement_type", "building_density", "resolution_m",
    "lon", "lat", "is_georeferenced", "subset", "split",
    "IoU", "Precision", "Recall", "F1"
]
for c in final_cols:
    if c not in master.columns:
        master[c] = np.nan

master = master[final_cols]
master_path = os.path.join(OUT_DIR, "tile_master.csv")
master.to_csv(master_path, index=False)
print(f"[6] tile_master.csv 已保存: {master_path}")

# =========================
# 7. 验收检查
# =========================
def check(cond, msg):
    status = "PASS" if cond else "FAIL"
    print(f"    [{status}] {msg}")
    return status, msg

print("\n[7] 验收检查:")
checks = []

checks.append(check(len(master) == 960, f"行数=960 (实际 {len(master)})"))
checks.append(check(master["tile_id"].is_unique, "tile_id 唯一"))
checks.append(check(master["city"].isna().sum() == 0, f"city 缺失=0 (实际 {master['city'].isna().sum()})"))
checks.append(check(master["continent"].isna().sum() == 0, f"continent 缺失=0 (实际 {master['continent'].isna().sum()})"))
checks.append(check(master["source"].isna().sum() == 0, f"source 缺失=0 (实际 {master['source'].isna().sum()})"))
checks.append(check(master["IoU"].isna().sum() == 0, f"IoU 缺失=0 (实际 {master['IoU'].isna().sum()})"))
checks.append(check(master["subset"].str.contains("test").sum() == 144, f"test 行数=144 (实际 {master['subset'].str.contains('test').sum()})"))
checks.append(check(master["subset"].str.contains("geo").sum() == 108, f"geo 行数=108 (实际 {master['subset'].str.contains('geo').sum()})"))
checks.append(check((master["is_georeferenced"] == 0).sum() == 240, f"is_georeferenced=0 行数=240 (实际 {(master['is_georeferenced']==0).sum()})"))
checks.append(check(((master["is_georeferenced"] == 0) & (master["split"] == "test")).sum() == 36, "WHU_SatII 测试集=36"))
geo = master[master["subset"].str.contains("geo")]
checks.append(check(((geo["lon"] == 0) | geo["lon"].isna()).sum() == 0, "geo 子集 lon=0 或缺失=0"))
checks.append(check(((geo["lat"] == 0) | geo["lat"].isna()).sum() == 0, "geo 子集 lat=0 或缺失=0"))
checks.append(check(master["settlement_type"].nunique() == 5, f"settlement_type 类别=5 (实际 {master['settlement_type'].nunique()})"))

# 测试集 IoU 均值 vs 原稿 global IoU（需人工核对原稿值）
test_mean = master[master["subset"].str.contains("test")]["IoU"].mean()
print(f"\n    测试集 IoU 均值: {test_mean:.4f}（请与原稿 global IoU 对比，差应 ≤ 0.01）")

# =========================
# 8. 输出 gap report
# =========================
report_path = os.path.join(OUT_DIR, "metadata_gap_report.md")
with open(report_path, "w", encoding="utf-8") as f:
    f.write("# tile_master 构建报告\n\n")
    f.write(f"- 总行数: {len(master)}\n")
    f.write(f"- test 行数: {master['subset'].str.contains('test').sum()}\n")
    f.write(f"- geo 行数: {master['subset'].str.contains('geo').sum()}\n")
    f.write(f"- is_georeferenced=0: {(master['is_georeferenced']==0).sum()}\n")
    f.write(f"- IoU 缺失: {master['IoU'].isna().sum()}\n")
    f.write(f"- 缺失预测的 tile 数: {len(missing_pred)}\n\n")
    f.write("## 验收结果\n\n")
    for s, m in checks:
        f.write(f"- [{s}] {m}\n")
    f.write(f"\n测试集 IoU 均值: {test_mean:.4f}\n")
print(f"[8] 报告已保存: {report_path}")

# =========================
# 9. 完成
# =========================
all_pass = all(s == "PASS" for s, _ in checks)
print("\n" + "=" * 50)
print("全部检查通过" if all_pass else "存在 FAIL，请检查上方输出")
print("=" * 50)