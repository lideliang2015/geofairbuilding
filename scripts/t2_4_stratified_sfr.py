# -*- coding: utf-8 -*-
"""
T2-4 分层 SFR（层内均值版）
在 settlement_type 层内用各大洲均值重算 SFR，排除样本量 < 5 的层。
"""

import os
import pandas as pd

MASTER = r"E:\experiments_v1.0_revision\tile_master\tile_master.csv"
OUT = r"E:\experiments_v1.0_revision\03_sensitivity\stratified_settlement"
os.makedirs(OUT, exist_ok=True)

df = pd.read_csv(MASTER)
test = df[df["subset"].str.contains("test")].dropna(subset=["IoU"]).copy()

rows = []
for st, g in test.groupby("settlement_type"):
    conts = g["continent"].unique()
    if len(conts) < 2 or len(g) < 5:
        continue

    means = g.groupby("continent")["IoU"].mean()
    counts = g.groupby("continent")["IoU"].count()
    # 只保留每个大洲至少 2 个样本的层
    valid = counts[counts >= 2].index
    if len(valid) < 2:
        continue

    means = means[valid]
    sfr = means.min() / means.max() if means.max() > 0 else 0.0

    rows.append({
        "settlement_type": st,
        "n": len(g),
        "n_continents": len(valid),
        "SFR_within": sfr,
        "best": means.idxmax(),
        "worst": means.idxmin(),
        "mean_range": f"{means.min():.3f}–{means.max():.3f}"
    })

out = pd.DataFrame(rows).sort_values("SFR_within")
out.to_csv(os.path.join(OUT, "stratified_sfr.csv"), index=False)
print(out.to_string(index=False))
print("\n已保存到", OUT)