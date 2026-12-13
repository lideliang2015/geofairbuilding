# -*- coding: utf-8 -*-
"""
T2-1 残差 SFR：在 test 子集上拟合多层模型，计算难度调整后的残差 IoU，
再按大洲求残差 SFR，并计算残差 Moran's I。
"""

import os
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

MASTER = r"E:\experiments_v1.0_revision\tile_master\tile_master.csv"
OUT = r"E:\experiments_v1.0_revision\03_sensitivity\residual_SFR"
os.makedirs(OUT, exist_ok=True)

df = pd.read_csv(MASTER)
test = df[df["subset"].str.contains("test")].copy()
test = test.dropna(subset=["IoU"]).reset_index(drop=True)

# 建筑密度分档（作为 D(s) 协变量之一）
test["density_bin"] = pd.cut(test["building_density"],
                             bins=[0, 0.05, 0.15, 0.30, 1.0],
                             labels=["<0.05", "0.05-0.15", "0.15-0.30", ">0.30"])

# 多层随机截距模型：大洲随机截距 + D(s) 固定效应
formula = "IoU ~ building_density + C(settlement_type)"
model = smf.mixedlm(formula, test, groups=test["continent"]).fit(reml=True)
print(model.summary())

test["IoU_fitted"] = model.fittedvalues
test["IoU_resid"] = test["IoU"] - test["IoU_fitted"]

# 残差 SFR：区域残差均值 + 全局均值，再算 min/max
global_mean = test["IoU"].mean()
g = test.groupby("continent")["IoU_resid"].mean()
adjusted = g + global_mean
sfr_resid = adjusted.min() / adjusted.max()

print("\n=== 残差 SFR ===")
print("未调整 SFR:", test.groupby("continent")["IoU"].mean().min() / test.groupby("continent")["IoU"].mean().max())
print("残差 SFR :", sfr_resid)
print("\n各大洲调整后均值：")
print(adjusted.sort_values())

# 残差 Moran's I（仅 geo 子集）
moran_i, moran_p = np.nan, np.nan
geo = test[(test["is_georeferenced"] == 1) & test["lon"].notna() & (test["lon"] != 0)].copy()
geo = geo.dropna(subset=["IoU_resid"]).reset_index(drop=True)
if len(geo) >= 10:
    try:
        import geopandas as gpd
        from shapely.geometry import Point
        from libpysal.weights import KNN
        from esda.moran import Moran

        gdf = gpd.GeoDataFrame(
            geo,
            geometry=[Point(xy) for xy in zip(geo["lon"], geo["lat"])],
            crs="EPSG:4326"
        )
        w = KNN.from_dataframe(gdf, k=6)
        w.transform = "r"
        mi = Moran(geo["IoU_resid"].values, w, permutations=999)
        moran_i, moran_p = mi.I, mi.p_sim
        print(f"\n残差 Moran's I = {moran_i:.4f}, p = {moran_p:.4f} (n={len(geo)})")
    except Exception as e:
        print("Moran's I 计算失败:", e)
else:
    print("geo 子集不足 10 个，跳过 Moran's I")

# 保存
test.to_csv(os.path.join(OUT, "tile_level_residuals.csv"), index=False)
summary = pd.DataFrame({
    "continent": adjusted.index,
    "adjusted_IoU": adjusted.values,
    "residual_mean": g.reindex(adjusted.index).values
})
summary.to_csv(os.path.join(OUT, "residual_sfr_by_continent.csv"), index=False)
with open(os.path.join(OUT, "residual_sfr_summary.txt"), "w", encoding="utf-8") as f:
    f.write(f"unadjusted_SFR,{test.groupby('continent')['IoU'].mean().min()/test.groupby('continent')['IoU'].mean().max():.6f}\n")
    f.write(f"residual_SFR,{sfr_resid:.6f}\n")
    f.write(f"residual_moran_I,{moran_i}\n")
    f.write(f"residual_moran_p,{moran_p}\n")
print("\n已保存到", OUT)