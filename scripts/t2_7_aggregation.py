# -*- coding: utf-8 -*-
"""
T2-7 聚合/分区敏感性（稳健版）
排除 IoU=0 的瓦片，用 P10/P90 计算 SFR，避免单点 0 导致的 SFR=0。
"""

import os
import numpy as np
import pandas as pd

MASTER = r"E:\experiments_v1.0_revision\tile_master\tile_master.csv"
SPLITS = r"E:\GeoFair-Building-v1.0\splits.csv"
OUT = r"E:\experiments_v1.0_revision\03_sensitivity\aggregation"
os.makedirs(OUT, exist_ok=True)

df = pd.read_csv(MASTER)
if "hdi_level" not in df.columns:
    splits = pd.read_csv(SPLITS)[["tile_id", "hdi_level"]]
    df = df.merge(splits, on="tile_id", how="left")

test = df[df["subset"].str.contains("test")].dropna(subset=["IoU"]).copy()

# 排除 IoU=0 的瓦片（完全失败，单独作为“失败率”报告，不混入 SFR）
test_nonzero = test[test["IoU"] > 0].copy()
fail_rate = 1 - len(test_nonzero) / len(test)
print(f"完全失败瓦片数: {len(test) - len(test_nonzero)}/{len(test)} = {fail_rate:.1%}\n")

rows = []

def robust_sfr(g):
    """用 P10/P90 计算 SFR，排除单点 0"""
    q = g.quantile([0.1, 0.9])
    return q[0.1] / q[0.9] if q[0.9] > 0 else 0.0

# 1) 城市级聚合
g_city = test_nonzero.groupby("city")["IoU"].agg(["mean", "count"])
g_city = g_city[g_city["count"] >= 2]  # 只保留 >=2 个瓦片的城市
sfr_city = g_city["mean"].min() / g_city["mean"].max()
rows.append({"scheme": "city_level", "n": len(g_city),
             "min": g_city["mean"].min(), "max": g_city["mean"].max(), "SFR": sfr_city})

# 2) HDI 分区
g_hdi = test_nonzero.groupby("hdi_level")["IoU"].mean()
rows.append({"scheme": "hdi_level", "n": len(g_hdi),
             "min": g_hdi.min(), "max": g_hdi.max(), "SFR": g_hdi.min() / g_hdi.max()})

# 3) 大洲级
g_cont = test_nonzero.groupby("continent")["IoU"].mean()
rows.append({"scheme": "continent", "n": len(g_cont),
             "min": g_cont.min(), "max": g_cont.max(), "SFR": g_cont.min() / g_cont.max()})

# 4) 0.01° 重网格
geo = test_nonzero[(test_nonzero["is_georeferenced"] == 1) &
                   test_nonzero["lon"].notna() & (test_nonzero["lon"] != 0)].copy()
if len(geo) > 10:
    geo["block"] = (geo["lon"].round(2).astype(str) + "_" + geo["lat"].round(2).astype(str))
    g_block = geo.groupby("block")["IoU"].agg(["mean", "count"])
    g_block = g_block[g_block["count"] >= 2]
    if len(g_block) > 2:
        sfr_block = g_block["mean"].min() / g_block["mean"].max()
        rows.append({"scheme": "grid_0.01deg", "n": len(g_block),
                     "min": g_block["mean"].min(), "max": g_block["mean"].max(), "SFR": sfr_block})

out = pd.DataFrame(rows)
out.to_csv(os.path.join(OUT, "aggregation_sensitivity.csv"), index=False)
print(out.to_string(index=False))
print("\n已保存到", OUT)