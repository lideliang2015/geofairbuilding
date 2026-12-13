# -*- coding: utf-8 -*-
"""
用 segformer_fair_best.pth 生成 960 个预测掩膜
口径与 train_segformer.py / dataset.py 一致
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import sys
import numpy as np
import pandas as pd
import cv2
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm import tqdm

sys.path.append(r"E:\geofair_experiments")
from models import SegFormerModel

BASE_DIR      = r"E:\GeoFair-Building-v1.0"
SPLITS_PATH   = os.path.join(BASE_DIR, "splits.csv")
CKPT_PATH = r"E:\experiments_v1.0_original\segformer_fair_best.pth"
OUT_PRED_DIR  = r"E:\experiments_v1.0_revision\predictions"
DEVICE        = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE    = 8
NUM_WORKERS   = 0          # Windows 下必须为 0，否则 spawn 报错
THRESHOLD     = 0.5


class InferDataset(Dataset):
    def __init__(self, df, root_dir, transform):
        self.df = df.reset_index(drop=True)
        self.root_dir = root_dir
        self.transform = transform
    def __len__(self):
        return len(self.df)
    def __getitem__(self, idx):
        r = self.df.iloc[idx]
        img_path = os.path.join(self.root_dir, str(r["image_path"]).replace("/", os.sep))
        image = Image.open(img_path).convert("RGB")
        image = self.transform(image)
        return image, r["tile_id"]


def main():
    os.makedirs(OUT_PRED_DIR, exist_ok=True)

    val_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    df = pd.read_csv(SPLITS_PATH)
    ds = InferDataset(df, BASE_DIR, val_transform)
    dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    net = SegFormerModel(n_classes=1, model_name=r"E:\models\mit-b2")
    state = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "model_state_dict" in state:
      state = state["model_state_dict"]
    missing, unexpected = net.load_state_dict(state, strict=False)
    print(f"[load] missing={len(missing)}, unexpected={len(unexpected)}")
    net.to(DEVICE).eval()

    with torch.no_grad():
        for imgs, tile_ids in tqdm(dl, desc="Infer"):
            imgs = imgs.to(DEVICE)
            logits = net(imgs)
            prob = torch.sigmoid(logits)[:, 0].cpu().numpy()
            pred = (prob > THRESHOLD).astype(np.uint8) * 255
            for i, tid in enumerate(tile_ids):
                cv2.imwrite(os.path.join(OUT_PRED_DIR, f"{tid}.png"), pred[i])

    print(f"[done] 掩膜已写入 {OUT_PRED_DIR}")


if __name__ == "__main__":
    main()