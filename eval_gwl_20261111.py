# -*- coding: utf-8 -*-
"""
eval_gwl_20261111.py
加载 GWL 的 best 权重，按 tile_id 对齐 metadata，输出 per-tile IoU 与六大洲 SFR。
"""

import os
import numpy as np
import pandas as pd
import torch
from config import *
from dataset import get_dataloaders
from models import get_model

CKPT = r"E:\experiments_v1.0_revision\01_main_results\GWL_SegFormer_mitb2_seed1\segformer_gwl_best.pth"
OUT_CSV = r"E:\experiments_v1.0_revision\01_main_results\GWL_SegFormer_mitb2_seed1\segformer_results.csv"


def compute_iou(pred, target):
    pred = (pred > 0.5).flatten()
    target = (target > 0.5).flatten()
    inter = np.sum(pred & target)
    union = np.sum(pred | target)
    return inter / (union + 1e-6)


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    _, _, test_loader = get_dataloaders(DATASET_ROOT, BATCH_SIZE, NUM_WORKERS)
    meta_df = test_loader.dataset.metadata.reset_index(drop=True)

    model = get_model('segformer', device)
    state = torch.load(CKPT, map_location=device, weights_only=False)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"[load] missing={len(missing)}, unexpected={len(unexpected)}")
    model.eval()

    rows = []
    idx = 0
    with torch.no_grad():
        for images, masks, _ in test_loader:
            images = images.to(device)
            probs = torch.sigmoid(model(images)).cpu().numpy()
            masks_np = masks.cpu().numpy()
            for i in range(probs.shape[0]):
                r = meta_df.iloc[idx]
                rows.append({
                    "tile_id": r["tile_id"],
                    "continent": r["continent"],
                    "hdi_level": r["hdi_level"],
                    "source": r["source"],
                    "resolution_m": r["resolution_m"],
                    "iou": compute_iou(probs[i, 0], masks_np[i, 0])
                })
                idx += 1

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    print("shape:", df.shape)
    print("global IoU:", df["iou"].mean())
    g = df.groupby("continent")["iou"].mean().sort_values()
    print(g)
    print("SFR:", g.min() / g.max())


if __name__ == "__main__":
    main()