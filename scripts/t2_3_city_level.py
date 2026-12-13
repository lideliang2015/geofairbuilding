# -*- coding: utf-8 -*-
"""
T2-3 城市级分解（合并版）
- 合并 Inria 的 Vienna/Tyrol/Austin/Chicago 子城市
- 城市级 IoU 表（mean/std/count）
- 大洲间 Kruskal-Wallis 检验
- 各大洲 bootstrap 95% CI
"""

import os
import numpy as np
import pandas as pd
from scipy.stats import kruskal

MASTER = r"E:\experiments_v1.0_revision\tile_master\tile_master.csv"
OUT = r"E:\experiments_v1.0_revision\03_sensitivity\city_level"
os.makedirs(OUT, exist_ok=True)

df = pd.read_csv(MASTER)
test = df[df["subset"].str.contains("test")].dropna(subset=["IoU"]).copy()

# ---------- 城市名合并 ----------
def norm_city(c):
    c = str(c)
    for prefix in ["Vienna", "Tyrol", "Austin", "Chicago"]:
        if c.startswith(prefix):
            return prefix
    return c

test["city_norm"] = test["city"].apply(norm_city)

# ---------- 城市级统计 ----------
city = (
    test.groupby(["continent", "city_norm"])["IoU"]
    .agg(["mean", "std", "count"])
    .reset_index()
    .sort_values(["continent", "mean"], ascending=[True, False])
)
city.to_csv(os.path.join(OUT, "city_level_iou.csv"), index=False)
print("=== 城市级 IoU ===")
print(city.to_string(index=False))

# ---------- Kruskal-Wallis 大洲间 ----------
groups = [g["IoU"].values for _, g in test.groupby("continent")]
h, p = kruskal(*groups)
print(f"\n=== Kruskal-Wallis ===")
print(f"H = {h:.4f}, p = {p:.4e}")

# ---------- bootstrap 95% CI ----------
rng = np.random.default_rng(42)

def boot_ci(x, n=1000):
    means = [np.mean(rng.choice(x, len(x), replace=True)) for _ in range(n)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

rows = []
for c, g in test.groupby("continent"):
    lo, hi = boot_ci(g["IoU"].values)
    rows.append({
        "continent": c,
        "mean": g["IoU"].mean(),
        "ci_low": lo,
        "ci_high": hi,
        "n": len(g)
    })
ci_df = pd.DataFrame(rows).sort_values("mean").reset_index(drop=True)
ci_df.to_csv(os.path.join(OUT, "continent_bootstrap_ci.csv"), index=False)

print("\n=== 大洲均值与 95% CI ===")
print(ci_df.to_string(index=False))

# ---------- 保存检验结果 ----------
with open(os.path.join(OUT, "kruskal_wallis.txt"), "w", encoding="utf-8") as f:
    f.write(f"H = {h:.6f}\np = {p:.6e}\n")

print("\n已保存到", OUT)