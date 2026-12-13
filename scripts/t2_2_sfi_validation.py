# -*- coding: utf-8 -*-
"""
T2-2 SFI 验证：用 Getis-Ord Gi* 低值热点占比重新定义 SFI，
并与 LISA low-low、残差 Moran's I 比较。
"""

import os
import numpy as np
import pandas as pd

MASTER = r"E:\experiments_v1.0_revision\tile_master\tile_master.csv"
OUT = r"E:\experiments_v1.0_revision\05_SFI_validation"
os.makedirs(OUT, exist_ok=True)

df = pd.read_csv(MASTER)
test = df[df["subset"].str.contains("test")].copy()
geo = test[(test["is_georeferenced"] == 1) &
           test["lon"].notna() & (test["lon"] != 0)].copy()
geo = geo.dropna(subset=["IoU"]).reset_index(drop=True)
print("geo tiles:", len(geo))

# 用 libpysal 计算 Gi*
try:
    from libpysal.weights import KNN
    from esda.getisord import G_Local

    results = []
    for k in [4, 6, 8]:
        w = KNN.from_dataframe(geo, k=k)
        w.transform = "r"
        g_local = G_Local(geo["IoU"].values, w, star=True, permutations=999)
        # 低值热点：z < -1.96
        low_hot = (g_local.Zs < -1.96).sum()
        h_share = low_hot / len(geo)
        results.append({"k": k, "low_hotspots": int(low_hot),
                        "H": float(h_share), "SFI": float(
                            geo.groupby("continent")["IoU"].mean().min() /
                            geo.groupby("continent")["IoU"].mean().max() * (1 - 0.5 * h_share)
                        )})
    res = pd.DataFrame(results)
    res.to_csv(os.path.join(OUT, "sfi_k_sensitivity.csv"), index=False)
    print(res)

    # LISA low-low 占比
    from esda.moran import Moran_Local
    w = KNN.from_dataframe(geo, k=6); w.transform = "r"
    lisa = Moran_Local(geo["IoU"].values, w, permutations=999)
    ll = ((lisa.q == 1) & (lisa.p_sim < 0.05)).sum()
    print("LISA low-low share:", ll / len(geo))
except Exception as e:
    print("Gi*/LISA 计算失败（缺 libpysal/esda）：", e)

print("已保存到", OUT)