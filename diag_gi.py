# E:\geofair_experiments\diag_gi.py
import pandas as pd, numpy as np
from libpysal.weights import KNN
from esda.getisord import G_Local

df = pd.read_csv(r"E:\experiments_v1.0_revision\tile_master\tile_master.csv")
geo = df[(df["subset"].str.contains("test")) & (df["is_georeferenced"] == 1)].copy()
geo = geo[geo["lon"].notna() & (geo["lon"] != 0)]

for cont, g in geo.groupby("continent"):
    coords = g[["lon", "lat"]].values
    iou = g["IoU"].values
    k = min(4, len(g)-1)
    w = KNN(coords, k=k); w.transform = "r"
    gi = G_Local(iou, w, transform="r", star=True, permutations=999)
    print(f"\n{cont}: n={len(g)}, k={k}")
    print(f"  Gi_Z: min={gi.Zs.min():.2f}, max={gi.Zs.max():.2f}, mean={gi.Zs.mean():.2f}")
    print(f"  Gi_Z < -1.96: {(gi.Zs < -1.96).sum()}, Gi_Z < -1.64: {(gi.Zs < -1.64).sum()}")
    print(f"  Gi_p < 0.05: {(gi.p_sim < 0.05).sum()}, Gi_p < 0.10: {(gi.p_sim < 0.10).sum()}")