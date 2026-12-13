# -*- coding: utf-8 -*-
"""
T2-2: SFI（Getis-Ord Gi* 低值热点），仅用 108 个测试集 geo 瓦片，分大洲建权重
"""
import os, warnings
import numpy as np, pandas as pd
from libpysal.weights import KNN
from esda.getisord import G_Local
warnings.filterwarnings("ignore")

TILE = r"E:\experiments_v1.0_revision\tile_master\tile_master.csv"
OUT = r"E:\experiments_v1.0_revision\05_SFI_validation"
os.makedirs(OUT, exist_ok=True)

df = pd.read_csv(TILE)
# 关键修正：只取 test + geo
geo = df[(df["subset"].str.contains("test")) & (df["is_georeferenced"] == 1)].copy()
geo = geo[geo["lon"].notna() & geo["lat"].notna() & (geo["lon"] != 0)]
print("test geo tiles:", len(geo))
print(geo.groupby("continent").size())

# 基础 SFR（108 geo 子集）
c = geo.groupby("continent")["IoU"].mean()
sfr = c.min() / c.max()
print(f"\ngeo subset SFR = {sfr:.4f}")

# 分大洲建权重，算 Gi*
rows = []
for cont, g in geo.groupby("continent"):
    if len(g) < 10:
        print(f"[skip] {cont}: only {len(g)} tiles")
        continue
    coords = g[["lon", "lat"]].values
    iou = g["IoU"].values
    w = KNN(coords, k=min(6, len(g)-1)); w.transform = "r"
    try:
        gi = G_Local(iou, w, transform="r", star=True, permutations=999)
        g = g.copy()
        g["Gi_Z"] = gi.Zs
        g["is_low_hot"] = (gi.Zs < -1.96).astype(int)
        geo.loc[g.index, "Gi_Z"] = g["Gi_Z"]
        geo.loc[g.index, "is_low_hot"] = g["is_low_hot"]
        rows.append({"continent": cont, "n": len(g), "n_low_hot": int(g["is_low_hot"].sum()),
                     "H_local": float(g["is_low_hot"].mean())})
        print(f"{cont}: n={len(g)}, low_hot={int(g['is_low_hot'].sum())}, H={g['is_low_hot'].mean():.4f}")
    except Exception as e:
        print(f"{cont}: Gi* failed ({e})")

geo["is_low_hot"] = geo["is_low_hot"].fillna(0).astype(int)
H_global = geo["is_low_hot"].mean()
print(f"\nglobal H = {H_global:.4f}, total low hotspots = {int(geo['is_low_hot'].sum())}")

# SFI 敏感性
rows_sfi = []
for w1 in [0.3, 0.5, 0.7]:
    sfi = sfr * (1 - w1 * H_global)
    rows_sfi.append({"w1": w1, "H": H_global, "SFR": sfr, "SFI": sfi})
res_sfi = pd.DataFrame(rows_sfi)
print("\nSFI sensitivity:\n", res_sfi)
res_sfi.to_csv(os.path.join(OUT, "T2-2_SFI_w1.csv"), index=False)

pd.DataFrame(rows).to_csv(os.path.join(OUT, "T2-2_low_hot_by_continent.csv"), index=False)
geo.to_csv(os.path.join(OUT, "T2-2_Gi_by_tile.csv"), index=False)