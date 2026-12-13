# -*- coding: utf-8 -*-
"""
T2-3: 城市级 IoU 分解 + Kruskal-Wallis + bootstrap CI
"""
import os, warnings
import numpy as np, pandas as pd
from scipy import stats
warnings.filterwarnings("ignore")

TILE = r"E:\experiments_v1.0_revision\tile_master\tile_master.csv"
OUT = r"E:\experiments_v1.0_revision\03_sensitivity\city_level"
os.makedirs(OUT, exist_ok=True)

df = pd.read_csv(TILE)
df = df[df["subset"].str.contains("test")].copy()
print("test tiles:", len(df))

# 城市级均值
city = df.groupby(["continent", "city"])["IoU"].agg(
    mean="mean", std="std", n="count").reset_index().sort_values(["continent", "mean"])
city.to_csv(os.path.join(OUT, "T2-3_city_iou.csv"), index=False)
print("\ncity-level IoU:\n", city)

# Kruskal-Wallis（六大洲是否显著不同）
groups = [g["IoU"].values for _, g in df.groupby("continent")]
H, p = stats.kruskal(*groups)
print(f"\nKruskal-Wallis: H = {H:.4f}, p = {p:.4f}")

# Bootstrap 95% CI（每个大洲）
boot_rows = []
for c, g in df.groupby("continent"):
    vals = g["IoU"].values
    boot = [np.mean(np.random.choice(vals, len(vals), replace=True)) for _ in range(1000)]
    boot_rows.append({
        "continent": c,
        "mean": float(np.mean(vals)),
        "ci_low": float(np.percentile(boot, 2.5)),
        "ci_high": float(np.percentile(boot, 97.5)),
        "n": len(vals)
    })
boot_df = pd.DataFrame(boot_rows).sort_values("mean")
boot_df.to_csv(os.path.join(OUT, "T2-3_bootstrap_ci.csv"), index=False)
print("\nbootstrap 95% CI:\n", boot_df)

# 洲际成对检验（Mann-Whitney U + Bonferroni）
from itertools import combinations
pairs = []
for c1, c2 in combinations(df["continent"].unique(), 2):
    a = df[df["continent"] == c1]["IoU"].values
    b = df[df["continent"] == c2]["IoU"].values
    U, pv = stats.mannwhitneyu(a, b, alternative="two-sided")
    pairs.append({"pair": f"{c1} vs {c2}", "U": U, "p_raw": pv})
pairs_df = pd.DataFrame(pairs)
pairs_df["p_bonf"] = np.minimum(pairs_df["p_raw"] * len(pairs_df), 1.0)
pairs_df = pairs_df.sort_values("p_bonf")
pairs_df.to_csv(os.path.join(OUT, "T2-3_pairwise.csv"), index=False)
print("\npairwise (Bonferroni):\n", pairs_df.head(10))