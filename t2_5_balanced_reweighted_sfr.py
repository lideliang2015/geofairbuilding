# -*- coding: utf-8 -*-
"""
T2-5: 平衡子集 SFR + 重加权 SFR
- 平衡子集：在 settlement_type × density_bin 共同支持的层内取子集，重算 SFR
- 重加权：按 settlement_type × density_bin 对 tile 重加权，使各大洲分布对齐，再算 SFR
"""
import os, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")

TILE = r"E:\experiments_v1.0_revision\tile_master\tile_master.csv"
OUT = r"E:\experiments_v1.0_revision\03_sensitivity\balanced_subset"
OUT2 = r"E:\experiments_v1.0_revision\03_sensitivity\reweighted_SFR"
os.makedirs(OUT, exist_ok=True)
os.makedirs(OUT2, exist_ok=True)

df = pd.read_csv(TILE)
df = df[df["subset"].str.contains("test")].copy()
df["density_bin"] = pd.cut(df["building_density"],
                           [0, 0.05, 0.15, 0.30, 1.0],
                           labels=["<0.05", "0.05-0.15", "0.15-0.30", ">0.30"])
df["stratum"] = df["settlement_type"].astype(str) + "|" + df["density_bin"].astype(str)

print("test tiles:", len(df))
print("\nstratum counts:\n", df["stratum"].value_counts())

# ============================================================
# 平衡子集 SFR：只保留各大洲共同支持的 stratum
# ============================================================
# 找每个 stratum 出现在哪些大洲
pivot = df.groupby(["stratum", "continent"]).size().unstack(fill_value=0)
print("\nstratum × continent:\n", pivot)

# 共同支持的 stratum：至少 4 个大洲有样本
common = pivot[(pivot > 0).sum(axis=1) >= 4].index.tolist()
print("\ncommon strata (>=4 continents):", common)

sub = df[df["stratum"].isin(common)].copy()
print(f"balanced subset tiles: {len(sub)}")
g_sub = sub.groupby("continent")["IoU"].agg(["mean", "count"]).sort_values("mean")
sfr_sub = g_sub["mean"].min() / g_sub["mean"].max()
print("\nbalanced subset region IoU:\n", g_sub)
print(f"balanced subset SFR = {sfr_sub:.4f}")
g_sub.to_csv(os.path.join(OUT, "T2-5_balanced_subset_sfr.csv"))

# ============================================================
# 重加权 SFR：按 stratum 对 tile 重加权，使各大洲分布对齐到全局
# ============================================================
# 全局 stratum 分布
global_dist = df["stratum"].value_counts(normalize=True)
print("\nglobal stratum distribution:\n", global_dist)

# 每个大洲在每个 stratum 的目标样本数 = 该大洲 n × 全局该 stratum 比例
def reweighted_sfr(df):
    rows = []
    for c, g in df.groupby("continent"):
        n_c = len(g)
        weights = []
        for _, r in g.iterrows():
            target = n_c * global_dist.get(r["stratum"], 0.0)
            actual = (g["stratum"] == r["stratum"]).sum()
            w = target / actual if actual > 0 else 0.0
            weights.append(w)
        g = g.copy()
        g["w"] = weights
        # 加权均值
        wmean = np.average(g["IoU"], weights=g["w"]) if g["w"].sum() > 0 else np.nan
        rows.append({"continent": c, "reweighted_mean": wmean, "n": n_c, "total_w": g["w"].sum()})
    return pd.DataFrame(rows).sort_values("reweighted_mean")

rw = reweighted_sfr(df)
print("\nreweighted region IoU:\n", rw)
sfr_rw = rw["reweighted_mean"].min() / rw["reweighted_mean"].max()
print(f"reweighted SFR = {sfr_rw:.4f}")
rw.to_csv(os.path.join(OUT2, "T2-5_reweighted_sfr.csv"), index=False)

# ============================================================
# 汇总
# ============================================================
summary = pd.DataFrame({
    "approach": ["raw", "balanced_subset", "reweighted"],
    "SFR": [
        df.groupby("continent")["IoU"].mean().min() / df.groupby("continent")["IoU"].mean().max(),
        sfr_sub,
        sfr_rw
    ]
})
print("\n", summary)
summary.to_csv(os.path.join(OUT, "T2-5_summary.csv"), index=False)