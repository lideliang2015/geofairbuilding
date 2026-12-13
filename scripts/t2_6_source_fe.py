# -*- coding: utf-8 -*-
"""
T2-6 来源固定效应敏感性（OLS 版）
比较加入 C(source) 前后残差 Moran's I 的变化。
"""

import os
import pandas as pd
import statsmodels.formula.api as smf

MASTER = r"E:\experiments_v1.0_revision\tile_master\tile_master.csv"
OUT = r"E:\experiments_v1.0_revision\03_sensitivity\source_FE"
os.makedirs(OUT, exist_ok=True)

df = pd.read_csv(MASTER)
test = df[df["subset"].str.contains("test")].dropna(subset=["IoU"]).copy()

# 模型 1：无 source（只用 D(s)）
m1 = smf.ols("IoU ~ building_density + C(settlement_type)", test).fit()
test["resid_no_source"] = m1.resid

# 模型 2：加 source（用 source 替代 settlement_type，避免共线）
m2 = smf.ols("IoU ~ building_density + C(source)", test).fit()
test["resid_with_source"] = m2.resid

print("=== 无 source ===")
print(m1.summary().tables[1])

print("\n=== 含 source ===")
print(m2.summary().tables[1])

# Moran's I
def moran(series):
    geo = test[(test["is_georeferenced"] == 1) & test["lon"].notna() & (test["lon"] != 0)].copy()
    geo["r"] = series
    geo = geo.dropna(subset=["r"]).reset_index(drop=True)
    if len(geo) < 10:
        return float("nan"), float("nan")
    try:
        import geopandas as gpd
        from shapely.geometry import Point
        from libpysal.weights import KNN
        from esda.moran import Moran
        gdf = gpd.GeoDataFrame(geo, geometry=[Point(xy) for xy in zip(geo["lon"], geo["lat"])], crs="EPSG:4326")
        w = KNN.from_dataframe(gdf, k=6); w.transform = "r"
        mi = Moran(geo["r"].values, w, permutations=999)
        return mi.I, mi.p_sim
    except Exception as e:
        print("Moran's I 失败:", e)
        return float("nan"), float("nan")

i1, p1 = moran(test["resid_no_source"])
i2, p2 = moran(test["resid_with_source"])

print(f"\n残差 Moran's I (无 source) = {i1:.4f}, p = {p1:.4f}")
print(f"残差 Moran's I (含 source) = {i2:.4f}, p = {p2:.4f}")

with open(os.path.join(OUT, "moran_comparison.txt"), "w", encoding="utf-8") as f:
    f.write(f"no_source,{i1},{p1}\n")
    f.write(f"with_source,{i2},{p2}\n")

test.to_csv(os.path.join(OUT, "residuals_with_without_source.csv"), index=False)
print("\n已保存到", OUT)