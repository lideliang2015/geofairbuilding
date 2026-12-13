# -*- coding: utf-8 -*-
"""
T2-1: 多层模型 + 标准化/残差 SFR
输入: tile_master.csv（test 子集）
输出: 03_sensitivity/residual_SFR/ 与 standardized_SFR/
"""

import os
import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
from scipy import stats

TILE = r"E:\experiments_v1.0_revision\tile_master\tile_master.csv"
OUT_RES = r"E:\experiments_v1.0_revision\03_sensitivity\residual_SFR"
OUT_STD = r"E:\experiments_v1.0_revision\03_sensitivity\standardized_SFR"
os.makedirs(OUT_RES, exist_ok=True)
os.makedirs(OUT_STD, exist_ok=True)

df = pd.read_csv(TILE)
df = df[df["subset"].str.contains("test")].copy()
print("test tiles:", len(df), "mean IoU:", df["IoU"].mean())

# 多层随机截距模型：IoU ~ D(s) + (1|continent) + (1|country) + (1|city)
# 用 mixedlm 近似
model = smf.mixedlm(
    "IoU ~ building_density + C(settlement_type)",
    df,
    groups=df["continent"],
    re_formula="1"
).fit(reml=True)
print(model.summary())

# 残差 SFR
df["resid"] = model.resid
df["IoU_adj"] = df["IoU"] - df["resid"]
g = df.groupby("continent")["IoU_adj"].mean().sort_values()
sfr_res = g.min() / g.max()
print("residual SFR:", sfr_res)
print(g)
df.to_csv(os.path.join(OUT_RES, "residual_by_tile.csv"), index=False)
g.to_csv(os.path.join(OUT_RES, "residual_continent_sfr.csv"))

# 残差 Moran's I（若有 lon/lat）
from libpysal.weights import KNN
from esda.moran import Moran
import numpy as np
from libpysal.weights import KNN
from esda.moran import Moran

geo = df[(df["is_georeferenced"] == 1) & df["lon"].notna() & df["lat"].notna()].copy()
geo = geo[geo["lon"] != 0]
coords = geo[["lon", "lat"]].values
if len(geo) > 10:
    w = KNN(coords, k=6)
    w.transform = "r"
    mi = Moran(geo["resid"].values, w)
    print(f"residual Moran's I = {mi.I:.4f}, p = {mi.p_sim:.4f}")
    with open(os.path.join(OUT_RES, "residual_moran.txt"), "w") as f:
        f.write(f"Moran I = {mi.I:.4f}, p = {mi.p_sim:.4f}\n")
    print(f"residual Moran's I = {mi.I:.4f}, p = {mi.p_sim:.4f}")
    with open(os.path.join(OUT_RES, "residual_moran.txt"), "w") as f:
        f.write(f"Moran I = {mi.I:.4f}, p = {mi.p_sim:.4f}\n")

# 标准化 SFR（简化 g-computation）
# 对每个 continent，按全局 D(s) 分布预测平均 IoU
from sklearn.linear_model import LinearRegression
X = pd.get_dummies(df[["building_density", "settlement_type"]], drop_first=True)
y = df["IoU"]
lr = LinearRegression().fit(X, y)
global_pred = lr.predict(X)
df["IoU_std"] = global_pred  # 全局 D 分布下的预测

g_std = df.groupby("continent")["IoU_std"].mean().sort_values()
sfr_std = g_std.min() / g_std.max()
print("standardized SFR:", sfr_std)
print(g_std)
g_std.to_csv(os.path.join(OUT_STD, "standardized_continent_sfr.csv"))

print("\n[done] residual SFR =", sfr_res, "standardized SFR =", sfr_std)