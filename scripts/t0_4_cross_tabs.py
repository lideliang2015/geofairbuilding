import os
import pandas as pd

BASE = r"E:\experiments_v1.0_revision\tile_master\tile_master.csv"
OUT  = r"E:\experiments_v1.0_revision\06_cross_tabs"
os.makedirs(OUT, exist_ok=True)

df = pd.read_csv(BASE)

# 建筑密度分档
df["density_bin"] = pd.cut(df["building_density"],
                           bins=[0, 0.05, 0.15, 0.30, 1.0],
                           labels=["<0.05", "0.05-0.15", "0.15-0.30", ">0.30"])

# 1. 来源×大洲（R2-5）
pd.crosstab(df["source"], df["continent"]).to_csv(os.path.join(OUT, "source_x_continent.csv"))

# 2. 大洲×聚落类型（R1-4）
pd.crosstab(df["continent"], df["settlement_type"]).to_csv(os.path.join(OUT, "continent_x_settlement.csv"))

# 3. 大洲×建筑密度（R1-4）
pd.crosstab(df["continent"], df["density_bin"]).to_csv(os.path.join(OUT, "continent_x_density.csv"))

# 4. 验证集×大洲（R2-1）
val = df[df["split"] == "val"]
pd.crosstab(val["continent"], val["split"]).to_csv(os.path.join(OUT, "val_x_continent.csv"))

# 5. 分辨率×大洲（R1-3）
pd.crosstab(df["continent"], df["resolution_m"]).to_csv(os.path.join(OUT, "continent_x_resolution.csv"))

print("五张交叉表已输出到", OUT)