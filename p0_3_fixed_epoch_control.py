# -*- coding: utf-8 -*-
"""
P0-3: 固定 epoch 控制实验
- 用 baseline 的 epoch 58（早停前最后 epoch）跑测试集
- 与早停 best（0.5061 / 0.5642）比较
输出: P0-3_fixed_epoch_control.csv
"""
import os, warnings
import numpy as np, pandas as pd, torch
from config import *
from dataset import get_dataloaders
from models import get_model
warnings.filterwarnings("ignore")

BASE_DIR = r"E:\experiments_v1.0_revision\01_main_results\baseline_SegFormer_mitb2_seed1"
OUT = r"E:\experiments_v1.0_revision\01_main_results\P0_scan"
os.makedirs(OUT, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_, _, test_loader = get_dataloaders(DATASET_ROOT, BATCH_SIZE, NUM_WORKERS)
meta = test_loader.dataset.metadata.reset_index(drop=True)

def compute_iou(pred, target):
    pred = (pred > 0.5).flatten(); target = (target > 0.5).flatten()
    inter = np.sum(pred & target); union = np.sum(pred | target)
    return inter / (union + 1e-6)

model = get_model("segformer", device)
rows = []
for label, ckpt in [
    ("early_stopping_best", os.path.join(BASE_DIR, "segformer_baseline_mitb2_best.pth")),
    ("fixed_epoch_58",      os.path.join(BASE_DIR, "segformer_baseline_mitb2_epoch_58.pth")),
]:
    state = torch.load(ckpt, map_location=device, weights_only=False)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state); model.eval()

    tile_iou = []
    with torch.no_grad():
        for images, masks, _ in test_loader:
            images = images.to(device)
            probs = torch.sigmoid(model(images)).cpu().numpy()
            masks_np = masks.cpu().numpy()
            for i in range(probs.shape[0]):
                tile_iou.append(compute_iou(probs[i, 0], masks_np[i, 0]))

    df = pd.DataFrame({"tile_id": meta["tile_id"], "continent": meta["continent"], "iou": tile_iou})
    g = df.groupby("continent")["iou"].mean()
    sfr = g.min() / g.max()
    rows.append({
        "condition": label, "global_iou": float(df["iou"].mean()), "sfr": float(sfr),
        **{f"iou_{c}": float(g[c]) for c in g.index}
    })
    print(f"{label}: IoU={df['iou'].mean():.4f}, SFR={sfr:.4f}")

res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, "P0-3_fixed_epoch_control.csv"), index=False)
print("\n", res)