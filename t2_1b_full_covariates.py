# -*- coding: utf-8 -*-
"""
T2-1b: 多层模型加入分辨率，检验残差 SFR 是否仍 < 1
"""
import os, warnings
import pandas as pd, numpy as np
import statsmodels.formula.api as smf
warnings.filterwarnings("ignore")

TILE = r"E:\experiments_v1.0_revision\tile_master\tile_master.csv"
OUT = r"E:\experiments_v1.0_revision\03_sensitivity\residual_SFR"
os.makedirs(OUT, exist_ok=True)

df = pd.read_csv(TILE)
df = df[df["subset"].str.contains("test")].copy()
df["resolution_m"] = df["resolution_m"].astype("category")

# m1: D(s)
m1 = smf.mixedlm("IoU ~ building_density + C(settlement_type)",
                 df, groups=df["continent"], re_formula="1").fit(reml=True)
df["IoU_adj1"] = df["IoU"] - m1.resid
g1 = df.groupby("continent")["IoU_adj1"].mean().sort_values()
sfr1 = g1.min() / g1.max()
print(f"[m1] D(s) only:          residual SFR = {sfr1:.4f}")

# m3: D(s) + resolution
m3 = smf.mixedlm("IoU ~ building_density + C(settlement_type) + C(resolution_m)",
                 df, groups=df["continent"], re_formula="1").fit(reml=True)
df["IoU_adj3"] = df["IoU"] - m3.resid
g3 = df.groupby("continent")["IoU_adj3"].mean().sort_values()
sfr3 = g3.min() / g3.max()
print(f"[m3] D(s) + resolution:  residual SFR = {sfr3:.4f}")

# 0.3-0.5 m 子集
sub = df[df["resolution_m"].isin([0.3, 0.5])].copy()
g_sub = sub.groupby("continent")["IoU"].mean().sort_values()
sfr_sub = g_sub.min() / g_sub.max()
print(f"[subset 0.3-0.5m] SFR = {sfr_sub:.4f}")
print(g_sub)

summary = pd.DataFrame({
    "model": ["D(s)", "D(s)+resolution", "0.3-0.5m subset"],
    "residual_SFR": [sfr1, sfr3, sfr_sub]
})
summary.to_csv(os.path.join(OUT, "T2-1b_covariate_sensitivity.csv"), index=False)
print("\n", summary)

# LISA
from libpysal.weights import KNN
from esda.moran import Moran_Local
geo = df[(df["is_georeferenced"] == 1) & df["lon"].notna() & df["lat"].notna()].copy()
geo = geo[geo["lon"] != 0]
if len(geo) > 10:
    w = KNN(geo[["lon", "lat"]].values, k=6); w.transform = "r"
    lm = Moran_Local(geo["IoU_adj3"].values, w, permutations=999)
    geo["lisa_q"] = lm.q; geo["lisa_p"] = lm.p_sim
    sig = geo[geo["lisa_p"] < 0.05]
    print(f"\nLISA significant: {len(sig)}/{len(geo)}")
    print(sig["lisa_q"].value_counts())
    sig.to_csv(os.path.join(OUT, "T2-1b_LISA_significant.csv"), index=False)