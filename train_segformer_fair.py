# -*- coding: utf-8 -*-
"""
SegFormer 训练脚本 - 地理加权损失 (GWL) 专用版
- 固定 MiT-B2 (nvidia/mit-b2)
- 先加载 baseline 权重，再计算区域权重（GWL 关键）
- 输出到 GWL_SegFormer_mitb2_seed1
- 文件名带 gwl 前缀
- 每 epoch 保存 history 和权重（history 排除 sfr，避免长度不一致）
"""

import torch
import torch.nn as nn
from torch.optim import AdamW
from tqdm import tqdm
import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json
from datetime import datetime

sys.path.insert(0, r"E:/geofair_experiments")

from config import *
from dataset import get_dataloaders
from models import get_model
from utils import dice_loss
from fairness.metrics import compute_spatial_fairness_ratio


class FairSegFormerTrainer:
    """SegFormer 训练器，支持 GWL"""

    def __init__(self, output_dir=None):
        self.device = torch.device(DEVICE if torch.cuda.is_available() else 'cpu')
        self.output_dir = output_dir if output_dir else OUTPUT_DIR
        os.makedirs(self.output_dir, exist_ok=True)

        self.history = {
            'train_loss': [], 'val_loss': [],
            'train_f1': [], 'val_f1': [],
            'train_iou': [], 'val_iou': [],
            'sfr': []
        }
        self.baseline_performance = None

    # ---------- 指标 ----------
    def compute_batch_metrics(self, all_preds, all_targets):
        if not all_targets:
            return {'precision': 0, 'recall': 0, 'f1': 0, 'iou': 0}
        all_preds = np.array(all_preds)
        all_targets = np.array(all_targets)
        if all_preds.ndim == 4:
            all_preds = all_preds.squeeze(1)
            all_targets = all_targets.squeeze(1)
        p = (all_preds > 0.5).flatten().astype(np.uint8)
        t = (all_targets > 0.5).flatten().astype(np.uint8)
        tp = np.sum((p == 1) & (t == 1))
        fp = np.sum((p == 1) & (t == 0))
        fn = np.sum((p == 0) & (t == 1))
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0
        return {'precision': precision, 'recall': recall, 'f1': f1, 'iou': iou}

    # ---------- 标准训练 ----------
    def train_one_epoch(self, model, loader, optimizer, criterion_bce, epoch):
        model.train()
        total_loss = 0
        all_preds, all_targets = [], []
        pbar = tqdm(loader, desc=f"Epoch {epoch+1} [Train]")
        for images, masks, _ in pbar:
            images = images.to(self.device)
            masks = masks.to(self.device)
            optimizer.zero_grad()
            logits = model(images)
            loss = CE_WEIGHT * criterion_bce(logits, masks) + DICE_WEIGHT * dice_loss(logits, masks)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})
            with torch.no_grad():
                all_preds.extend(torch.sigmoid(logits).cpu().numpy())
                all_targets.extend(masks.cpu().numpy())
        avg_loss = total_loss / len(loader)
        return avg_loss, self.compute_batch_metrics(all_preds, all_targets)

    # ---------- GWL 训练 ----------
    def train_with_gwl(self, train_loader, model, optimizer, criterion_bce, epoch):
        if self.baseline_performance is None:
            print("警告: 未计算基准性能，使用标准训练")
            return self.train_one_epoch(model, train_loader, optimizer, criterion_bce, epoch)

        model.train()
        total_loss = 0
        all_preds, all_targets = [], []
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1} [GWL Train]")
        for images, masks, metadata in pbar:
            images = images.to(self.device)
            masks = masks.to(self.device)

            optimizer.zero_grad()
            logits = model(images)
            loss = CE_WEIGHT * criterion_bce(logits, masks) + DICE_WEIGHT * dice_loss(logits, masks)

            sample_weights = []
            if isinstance(metadata, dict):
                n = len(images)
                for i in range(n):
                    region = metadata['continent'][i]
                    w = self.baseline_performance.get(region, 1.0)
                    sample_weights.append(1.0 / (w + 1e-6))
            if sample_weights:
                sw = torch.tensor(sample_weights, device=self.device)
                sw = sw / sw.mean()
                loss = loss * sw.mean()

            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})
            with torch.no_grad():
                all_preds.extend(torch.sigmoid(logits).cpu().numpy())
                all_targets.extend(masks.cpu().numpy())

        avg_loss = total_loss / len(train_loader)
        return avg_loss, self.compute_batch_metrics(all_preds, all_targets)

    # ---------- 验证 ----------
    def validate(self, model, loader, criterion_bce, epoch):
        model.eval()
        total_loss = 0
        all_preds, all_targets = [], []
        with torch.no_grad():
            pbar = tqdm(loader, desc=f"Epoch {epoch+1} [Val]")
            for images, masks, _ in pbar:
                images = images.to(self.device)
                masks = masks.to(self.device)
                logits = model(images)
                loss = CE_WEIGHT * criterion_bce(logits, masks) + DICE_WEIGHT * dice_loss(logits, masks)
                total_loss += loss.item()
                all_preds.extend(torch.sigmoid(logits).cpu().numpy())
                all_targets.extend(masks.cpu().numpy())
        avg_loss = total_loss / len(loader)
        return avg_loss, self.compute_batch_metrics(all_preds, all_targets)

    # ---------- 基准区域性能 ----------
    def compute_baseline_performance(self, model, val_loader):
        print("\n计算基准区域性能...")
        model.eval()
        region_ious = {}
        with torch.no_grad():
            for images, masks, metadata in tqdm(val_loader, desc="Baseline perf"):
                images = images.to(self.device)
                logits = model(images)
                preds = torch.sigmoid(logits).cpu().numpy()
                n = len(images)
                for i in range(n):
                    region = metadata['continent'][i]
                    pred = preds[i].squeeze(0)
                    target = masks[i].cpu().numpy().squeeze(0)
                    p = (pred > 0.5).flatten()
                    t = (target > 0.5).flatten()
                    inter = np.sum(p & t)
                    union = np.sum(p | t)
                    iou = inter / (union + 1e-6)
                    region_ious.setdefault(region, []).append(iou)
        self.baseline_performance = {r: float(np.mean(v)) for r, v in region_ious.items()}
        print("区域性能:")
        for r, v in self.baseline_performance.items():
            print(f"  {r}: IoU={v:.4f}")
        return self.baseline_performance

    # ---------- 测试 ----------
    def test_with_fairness(self, model, test_loader):
        print("\n" + "=" * 60)
        print("测试集评估与公平性分析")
        print("=" * 60)
        model.eval()
        region_ious = {r: [] for r in ['Africa', 'Asia', 'Europe', 'North America', 'South America', 'Oceania']}
        with torch.no_grad():
            for images, masks, metadata in tqdm(test_loader, desc="Testing"):
                images = images.to(self.device)
                logits = model(images)
                preds = torch.sigmoid(logits).cpu().numpy()
                n = len(images)
                for i in range(n):
                    region = metadata['continent'][i]
                    if region not in region_ious:
                        continue
                    pred = preds[i].squeeze(0)
                    target = masks[i].cpu().numpy().squeeze(0)
                    p = (pred > 0.5).flatten()
                    t = (target > 0.5).flatten()
                    inter = np.sum(p & t)
                    union = np.sum(p | t)
                    region_ious[region].append(inter / (union + 1e-6))

        region_performance = {r: float(np.mean(v)) for r, v in region_ious.items() if v}
        sfr = compute_spatial_fairness_ratio(region_performance) if region_performance else 0.0

        print("\n区域性能:")
        for r, v in sorted(region_performance.items()):
            print(f"  {r}: IoU={v:.4f} (n={len(region_ious[r])})")
        print(f"\nSFR: {sfr:.4f}")
        return region_performance, sfr

    # ---------- 曲线 ----------
    def plot_training_history(self):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        axes[0].plot(self.history['train_loss'], label='Train')
        axes[0].plot(self.history['val_loss'], label='Val')
        axes[0].set_title('Loss'); axes[0].legend(); axes[0].grid(True)
        axes[1].plot(self.history['train_f1'], label='Train')
        axes[1].plot(self.history['val_f1'], label='Val')
        axes[1].set_title('F1'); axes[1].legend(); axes[1].grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'gwl_training_history.png'), dpi=150)
        plt.close()

    # ---------- 保存 history（只存等长的 6 列）----------
    def _save_history(self):
        keys = ['train_loss', 'val_loss', 'train_f1', 'val_f1', 'train_iou', 'val_iou']
        hist_df = pd.DataFrame({k: self.history[k] for k in keys})
        hist_df.to_csv(os.path.join(self.output_dir, 'gwl_history.csv'), index=False)

    # ---------- 主流程 ----------
    def run(self, use_gwl=True):
        print("=" * 60)
        print("SegFormer GWL 训练")
        print("=" * 60)
        print(f"设备: {self.device}")
        print(f"使用GWL: {use_gwl}")
        print(f"OUTPUT_DIR: {self.output_dir}")
        print("-" * 60)

        train_loader, val_loader, test_loader = get_dataloaders(
            DATASET_ROOT, BATCH_SIZE, NUM_WORKERS
        )
        print(f"\n训练集: {len(train_loader.dataset)} 样本")
        print(f"验证集: {len(val_loader.dataset)} 样本")
        print(f"测试集: {len(test_loader.dataset)} 样本")

        model = get_model('segformer', self.device)
        print(f"\n模型参数量: {sum(p.numel() for p in model.parameters()):,}")

        # 加载 baseline 权重，用于计算区域权重
        baseline_ckpt = r"E:\experiments_v1.0_revision\01_main_results\baseline_SegFormer_mitb2_seed1\segformer_baseline_mitb2_best.pth"
        if os.path.exists(baseline_ckpt):
            state = torch.load(baseline_ckpt, map_location=self.device, weights_only=False)
            if isinstance(state, dict) and "model_state_dict" in state:
                state = state["model_state_dict"]
            model.load_state_dict(state)
            print(f"✓ 已加载 baseline 权重: {baseline_ckpt}")
        else:
            print("⚠ 未找到 baseline 权重，区域权重将基于随机初始化模型，GWL 可能无效")

        optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        criterion_bce = nn.BCEWithLogitsLoss()

        if use_gwl:
            self.compute_baseline_performance(model, val_loader)

        best_val_f1 = 0.0
        patience_counter = 0

        print("\n开始训练...")
        print("-" * 60)

        for epoch in range(NUM_EPOCHS):
            if use_gwl and self.baseline_performance:
                train_loss, train_metrics = self.train_with_gwl(
                    train_loader, model, optimizer, criterion_bce, epoch)
            else:
                train_loss, train_metrics = self.train_one_epoch(
                    model, train_loader, optimizer, criterion_bce, epoch)

            val_loss, val_metrics = self.validate(model, val_loader, criterion_bce, epoch)

            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_f1'].append(train_metrics['f1'])
            self.history['val_f1'].append(val_metrics['f1'])
            self.history['train_iou'].append(train_metrics['iou'])
            self.history['val_iou'].append(val_metrics['iou'])

            print(f"\nEpoch {epoch+1}/{NUM_EPOCHS}")
            print(f"  Train - Loss: {train_loss:.4f}, F1: {train_metrics['f1']:.4f}, IoU: {train_metrics['iou']:.4f}")
            print(f"  Val   - Loss: {val_loss:.4f}, F1: {val_metrics['f1']:.4f}, IoU: {val_metrics['iou']:.4f}")

            if val_metrics['f1'] > best_val_f1:
                best_val_f1 = val_metrics['f1']
                torch.save(model.state_dict(), os.path.join(self.output_dir, 'segformer_gwl_best.pth'))
                patience_counter = 0
                print(f"  -> 保存最佳模型 (Val F1: {best_val_f1:.4f})")
            else:
                patience_counter += 1

            # 每 epoch 保存 history（只含等长 6 列）和权重
            self._save_history()
            torch.save(model.state_dict(), os.path.join(self.output_dir, f'segformer_gwl_epoch_{epoch+1}.pth'))

            if patience_counter >= EARLY_STOP_PATIENCE:
                print(f"  -> 早停于 epoch {epoch+1}")
                break

            print("-" * 60)

        best_path = os.path.join(self.output_dir, 'segformer_gwl_best.pth')
        if os.path.exists(best_path):
            model.load_state_dict(torch.load(best_path, map_location=self.device))
            print(f"\n已加载最佳模型: {best_path}")

        region_performance, sfr = self.test_with_fairness(model, test_loader)
        self.history['sfr'].append(sfr)
        self.plot_training_history()

        results = {
            'experiment': 'GWL',
            'best_val_f1': float(best_val_f1),
            'sfr': float(sfr),
            'region_performance': {k: float(v) for k, v in region_performance.items()},
            'use_gwl': use_gwl,
            'timestamp': datetime.now().isoformat()
        }
        with open(os.path.join(self.output_dir, 'gwl_results.json'), 'w') as f:
            json.dump(results, f, indent=2)

        print(f"\n✓ GWL 训练完成！")
        print(f"  SFR = {sfr:.4f}")
        print(f"  结果: {os.path.join(self.output_dir, 'gwl_results.json')}")
        return results


def main():
    output_dir = r"E:\experiments_v1.0_revision\01_main_results\GWL_SegFormer_mitb2_seed1"
    trainer = FairSegFormerTrainer(output_dir=output_dir)
    trainer.run(use_gwl=True)


if __name__ == "__main__":
    main()