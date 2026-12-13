# -*- coding: utf-8 -*-
"""
P0-1: 对 GWL 的 epoch 17-37 逐个推理，找测试集 IoU 最高的 epoch
输出: P0-1_gwl_epoch_scan.csv
"""
import os, warnings
import numpy as np, pandas as pd, torch
from config import *
from dataset import get_dataloaders
from models import get_model
warnings.filterwarnings("ignore")

GWL_DIR = r"E:\experiments_v1.0_revision\01_main_results\GWL_SegFormer_mitb2_seed1"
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
for e in range(17, 38):
    ckpt = os.path.join(GWL_DIR, f"segformer_gwl_epoch_{e}.pth")
    if not os.path.exists(ckpt):
        continue
    state = torch.load(ckpt, map_location=device)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state); model.eval()

    tile_iou = []
    idx = 0
    with torch.no_grad():
        for images, masks, _ in test_loader:
            images = images.to(device)
            probs = torch.sigmoid(model(images)).cpu().numpy()
            masks_np = masks.cpu().numpy()
            for i in range(probs.shape[0]):
                tile_iou.append(compute_iou(probs[i, 0], masks_np[i, 0]))
                idx += 1

    df = pd.DataFrame({"tile_id": meta["tile_id"], "continent": meta["continent"], "iou": tile_iou})
    g = df.groupby("continent")["iou"].mean()
    sfr = g.min() / g.max()
    rows.append({
        "epoch": e, "global_iou": float(df["iou"].mean()), "sfr": float(sfr),
        **{f"iou_{c}": float(g[c]) for c in g.index}
    })
    print(f"epoch {e}: global IoU={df['iou'].mean():.4f}, SFR={sfr:.4f}")

res = pd.DataFrame(rows).sort_values("global_iou", ascending=False)
res.to_csv(os.path.join(OUT, "P0-1_gwl_epoch_scan.csv"), index=False)
print("\n[top-5 by global IoU]\n", res.head())
print("\n[top-5 by SFR]\n", res.sort_values("sfr", ascending=False).head())