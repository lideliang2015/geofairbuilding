# -*- coding: utf-8 -*-
"""
P1: 聚合/分区敏感性
- continent / city / hdi / source / 1024-block 五个分区重算 SFR
- city 和 1024-block 排除样本过少的组，避免 min=0 的伪影
输出: E:\experiments_v1.0_revision\03_sensitivity\aggregation\P1_partition_sensitivity.csv
"""
import os
import numpy as np
import pandas as pd

TILE = r"E:\experiments_v1.0_revision\tile_master\tile_master.csv"
SPLITS = r"E:\GeoFair-Building-v1.0\splits.csv"
OUT = r"E:\experiments_v1.0_revision\03_sensitivity\aggregation"
os.makedirs(OUT, exist_ok=True)

# ---------- 读取与补列 ----------
df = pd.read_csv(TILE)
print("loaded tile_master:", df.shape)

if "hdi_level" not in df.columns:
    print("[warn] hdi_level missing; merging from splits.csv")
    splits = pd.read_csv(SPLITS)
    keep = [c for c in ["tile_id", "hdi_level", "hdi_value"] if c in splits.columns]
    df = df.merge(splits[keep], on="tile_id", how="left")

df = df[df["subset"].astype(str).str.contains("test")].copy()
print("test tiles:", len(df))
print("hdi_level values:", df["hdi_level"].dropna().unique())

# ---------- 工具函数 ----------
def sfr_of(series):
    g = series.dropna()
    if len(g) < 2:
        return np.nan
    return g.min() / g.max()

rows = []

# ---------- 1) continent ----------
g_cont = df.groupby("continent")["IoU"].mean()
rows.append({"partition": "continent", "n_groups": g_cont.nunique(), "SFR": sfr_of(g_cont)})

# ---------- 2) city（只保留 >= 2 个瓦片的城市） ----------
g_city = df.groupby("city")["IoU"].agg(["mean", "count"])
g_city = g_city[g_city["count"] >= 2]
sfr_city = g_city["mean"].min() / g_city["mean"].max() if len(g_city) >= 2 else np.nan
rows.append({"partition": "city (n>=2)", "n_groups": len(g_city), "SFR": sfr_city})

# ---------- 3) hdi ----------
g_hdi = df.groupby("hdi_level")["IoU"].mean()
rows.append({"partition": "hdi", "n_groups": g_hdi.nunique(), "SFR": sfr_of(g_hdi)})

# ---------- 4) source ----------
g_src = df.groupby("source")["IoU"].mean()
rows.append({"partition": "source", "n_groups": g_src.nunique(), "SFR": sfr_of(g_src)})

# ---------- 5) 1024 block（每个城市内每 4 个 tile 一组，只保留 >= 4 个瓦片的块） ----------
df2 = df.sort_values(["city", "tile_id"]).reset_index(drop=True)
df2["block"] = df2.groupby("city").cumcount() // 4
df2["block_id"] = df2["city"].astype(str) + "__" + df2["block"].astype(str)
g_block = df2.groupby("block_id")["IoU"].agg(["mean", "count"])
g_block = g_block[g_block["count"] >= 4]
sfr_block = g_block["mean"].min() / g_block["mean"].max() if len(g_block) >= 2 else np.nan
rows.append({"partition": "1024_block (n>=4)", "n_groups": len(g_block), "SFR": sfr_block})

# ---------- 汇总 ----------
summary = pd.DataFrame(rows)
print("\n[summary]\n", summary)
summary.to_csv(os.path.join(OUT, "P1_partition_sensitivity.csv"), index=False)

# ---------- 详细表 ----------
g_cont.to_csv(os.path.join(OUT, "P1_continent.csv"))
g_city.to_csv(os.path.join(OUT, "P1_city.csv"))
g_hdi.to_csv(os.path.join(OUT, "P1_hdi.csv"))
g_src.to_csv(os.path.join(OUT, "P1_source.csv"))
g_block.to_csv(os.path.join(OUT, "P1_1024block.csv"))

print("\n[done] ->", OUT)