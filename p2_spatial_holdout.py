# -*- coding: utf-8 -*-
"""
P2: 空间留出评估
- 按 city 整体留出 20% 的城市作为 test，其余作为 train/val
- 重训 SegFormer baseline
- 与随机划分结果比较
"""
import os, random
import numpy as np, pandas as pd, torch
from config import *
from dataset import get_dataloaders
from models import get_model
from train_segformer import train_one_epoch, validate, test, compute_batch_metrics
from torch.optim import AdamW
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from dataset import GeoFairDataset, get_transforms

OUT = r"E:\experiments_v1.0_revision\04_spatial_holdout"
os.makedirs(OUT, exist_ok=True)

df = pd.read_csv(os.path.join(DATASET_ROOT, "splits.csv"))
cities = df["city"].unique().tolist()
random.seed(42); random.shuffle(cities)
n_hold = max(1, int(len(cities) * 0.2))
holdout_cities = set(cities[:n_hold])
print("holdout cities:", holdout_cities)

train_df = df[~df["city"].isin(holdout_cities)]
val_df   = train_df.sample(frac=0.15, random_state=42)
train_df = train_df.drop(val_df.index)
test_df  = df[df["city"].isin(holdout_cities)]

class SubsetDS(torch.utils.data.Dataset):
    def __init__(self, df, transform):
        self.df = df.reset_index(drop=True); self.transform = transform
    def __len__(self): return len(self.df)
    def __getitem__(self, idx):
        r = self.df.iloc[idx]
        from PIL import Image
        img = Image.open(os.path.join(DATASET_ROOT, r["image_path"])).convert("RGB")
        lbl = Image.open(os.path.join(DATASET_ROOT, r["label_path"])).convert("L")
        img = self.transform(img)
        lbl = torch.from_numpy(np.array(lbl) / 255.0).unsqueeze(0).float()
        lbl = (lbl > 0.5).float()
        meta = {"tile_id": r["tile_id"], "continent": r["continent"],
                "hdi_level": r["hdi_level"], "source": r["source"],
                "resolution_m": r["resolution_m"]}
        return img, lbl, meta

_, val_tf = get_transforms()
train_ds = SubsetDS(train_df, val_tf)
val_ds   = SubsetDS(val_df, val_tf)
test_ds  = SubsetDS(test_df, val_tf)
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
test_loader  = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

device = torch.device("cuda")
model = get_model("segformer", device)
optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
criterion = nn.BCEWithLogitsLoss()

best_f1 = 0.0
for epoch in range(NUM_EPOCHS):
    tr_loss, tr_met = train_one_epoch(model, train_loader, optimizer, criterion, device, epoch)
    va_loss, va_met = validate(model, val_loader, criterion, device, epoch)
    print(f"Epoch {epoch+1}: train F1={tr_met['f1']:.4f}, val F1={va_met['f1']:.4f}")
    if va_met["f1"] > best_f1:
        best_f1 = va_met["f1"]
        torch.save(model.state_dict(), os.path.join(OUT, "spatial_holdout_best.pth"))
        print(f"  best -> {best_f1:.4f}")
    if epoch - best_f1 > EARLY_STOP_PATIENCE:
        break

model.load_state_dict(torch.load(os.path.join(OUT, "spatial_holdout_best.pth"), map_location=device))
res = test(model, test_loader, device)
res.to_csv(os.path.join(OUT, "P2_spatial_holdout_results.csv"), index=False)
g = res.groupby("continent")["iou"].mean()
print(f"holdout SFR: {g.min()/g.max():.4f}, IoU: {res['iou'].mean():.4f}")