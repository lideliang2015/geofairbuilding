# -*- coding: utf-8 -*-
"""
T2-4: 分层 SFR（在每个 settlement_type 层内重算 SFR）
"""
import os, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")

TILE = r"E:\experiments_v1.0_revision\tile_master\tile_master.csv"
OUT = r"E:\experiments_v1.0_revision\03_sensitivity\stratified_settlement"
os.makedirs(OUT, exist_ok=True)

df = pd.read_csv(TILE)
df = df[df["subset"].str.contains("test")].copy()
print("test tiles:", len(df))

# 每个 settlement_type 层内，按 continent 算 IoU 均值
rows = []
for st, g in df.groupby("settlement_type"):
    if len(g) < 10:
        continue
    c_mean = g.groupby("continent")["IoU"].mean()
    # 只保留至少 2 个瓦片的大洲
    c_n = g.groupby("continent").size()
    c_mean = c_mean[c_n >= 2]
    if len(c_mean) < 2:
        continue
    sfr = c_mean.min() / c_mean.max()
    rows.append({
        "settlement_type": st,
        "n_total": len(g),
        "n_continents": len(c_mean),
        "sfr": sfr,
        "min_continent": c_mean.idxmin(),
        "min_iou": c_mean.min(),
        "max_continent": c_mean.idxmax(),
        "max_iou": c_mean.max()
    })

res = pd.DataFrame(rows).sort_values("sfr")
print("\nstratified SFR:\n", res)
res.to_csv(os.path.join(OUT, "T2-4_stratified_sfr.csv"), index=False)

# 详细：每个层内各大洲 IoU
detail = df.groupby(["settlement_type", "continent"])["IoU"].agg(["mean", "count"]).reset_index()
detail = detail[detail["count"] >= 2]
detail.to_csv(os.path.join(OUT, "T2-4_stratified_detail.csv"), index=False)
print("\nstratified detail:\n", detail)