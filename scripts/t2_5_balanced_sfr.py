# -*- coding: utf-8 -*-
"""
T2-5 平衡子集 SFR + 重加权 SFR
回应“数据集偏向公平性”：用分层对齐消除样本构成差异，再看公平差距是否仍存在。
"""

import os
import numpy as np
import pandas as pd

MASTER = r"E:\experiments_v1.0_revision\tile_master\tile_master.csv"
OUT1 = r"E:\experiments_v1.0_revision\03_sensitivity\balanced_subset"
OUT2 = r"E:\experiments_v1.0_revision\03_sensitivity\reweighted_SFR"
os.makedirs(OUT1, exist_ok=True)
os.makedirs(OUT2, exist_ok=True)

df = pd.read_csv(MASTER)
test = df[df["subset"].str.contains("test")].dropna(subset=["IoU"]).copy()

test["density_bin"] = pd.cut(test["building_density"],
                             bins=[0, 0.05, 0.15, 0.30, 1.0],
                             labels=["<0.05", "0.05-0.15", "0.15-0.30", ">0.30"])

# 1) 平衡子集 SFR：只在 >=2 个大洲共同支持的 (settlement_type, density_bin) 层内比较
layers = test.groupby(["settlement_type", "density_bin"])["continent"].nunique()
common = layers[layers >= 2].index
sub = test.set_index(["settlement_type", "density_bin"]).loc[common].reset_index()

g = sub.groupby("continent")["IoU"].mean()
sfr_bal = g.min() / g.max()
print("=== 平衡子集 SFR ===")
print("平衡子集 n =", len(sub))
print(g)
print("SFR_balanced =", sfr_bal)

pd.DataFrame({"continent": g.index, "IoU": g.values}).to_csv(
    os.path.join(OUT1, "balanced_subset_iou.csv"), index=False)

# 2) 重加权 SFR：把每个大洲的 settlement_type 分布对齐到全局分布
target = test["settlement_type"].value_counts(normalize=True)
rows = []
for c, gc in test.groupby("continent"):
    w = gc["settlement_type"].map(target).fillna(0).values
    if w.sum() == 0:
        continue
    rows.append({"continent": c, "reweighted_IoU": float(np.average(gc["IoU"], weights=w))})
rw = pd.DataFrame(rows).set_index("continent")
sfr_rw = rw["reweighted_IoU"].min() / rw["reweighted_IoU"].max()
print("\n=== 重加权 SFR ===")
print(rw)
print("SFR_reweighted =", sfr_rw)

rw.to_csv(os.path.join(OUT2, "reweighted_sfr.csv"))

with open(os.path.join(OUT2, "summary.txt"), "w", encoding="utf-8") as f:
    f.write(f"unadjusted_SFR,{g.min()/g.max():.6f}\n")
    f.write(f"balanced_SFR,{sfr_bal:.6f}\n")
    f.write(f"reweighted_SFR,{sfr_rw:.6f}\n")

print("\n已保存到", OUT1, "和", OUT2)