"""
SegFormer 训练脚本（MiT-B2 重跑版）
- 固定 seed
- 每 epoch 保存 history + 权重（带 mitb2 前缀）
- 保存文件名与测试加载名一致
"""

import random, numpy as np, torch
from config import RANDOM_SEED
random.seed(RANDOM_SEED); np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED); torch.cuda.manual_seed_all(RANDOM_SEED)

import torch.nn as nn
from torch.optim import AdamW
from tqdm import tqdm
import os
import pandas as pd
import matplotlib.pyplot as plt

from config import *
from dataset import get_dataloaders
from models import get_model
from utils import dice_loss, compute_metrics


BEST_NAME  = 'segformer_baseline_mitb2_best.pth'
EPOCH_NAME = 'segformer_baseline_mitb2_epoch_{e}.pth'


def train_one_epoch(model, loader, optimizer, criterion_bce, device, epoch):
    model.train()
    total_loss = 0
    all_preds, all_targets = [], []

    pbar = tqdm(loader, desc=f"Epoch {epoch+1} [Train]")
    for images, masks, _ in pbar:
        images = images.to(device); masks = masks.to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = CE_WEIGHT * criterion_bce(logits, masks) + DICE_WEIGHT * dice_loss(logits, masks)
        loss.backward(); optimizer.step()
        total_loss += loss.item()
        pbar.set_postfix({'loss': loss.item()})
        with torch.no_grad():
            all_preds.extend(torch.sigmoid(logits).cpu().numpy())
            all_targets.extend(masks.cpu().numpy())

    return total_loss / len(loader), compute_batch_metrics(all_preds, all_targets)


def validate(model, loader, criterion_bce, device, epoch):
    model.eval()
    total_loss = 0
    all_preds, all_targets = [], []

    with torch.no_grad():
        pbar = tqdm(loader, desc=f"Epoch {epoch+1} [Val]")
        for images, masks, _ in pbar:
            images = images.to(device); masks = masks.to(device)
            logits = model(images)
            loss = CE_WEIGHT * criterion_bce(logits, masks) + DICE_WEIGHT * dice_loss(logits, masks)
            total_loss += loss.item()
            all_preds.extend(torch.sigmoid(logits).cpu().numpy())
            all_targets.extend(masks.cpu().numpy())

    return total_loss / len(loader), compute_batch_metrics(all_preds, all_targets)


def compute_batch_metrics(all_preds, all_targets):
    all_preds = np.array(all_preds); all_targets = np.array(all_targets)
    if all_preds.ndim == 4:
        all_preds = all_preds.squeeze(1); all_targets = all_targets.squeeze(1)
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


def test(model, loader, device):
    model.eval()
    all_preds, all_targets, all_metadata = [], [], []

    with torch.no_grad():
        pbar = tqdm(loader, desc="Testing")
        for batch in pbar:
            if len(batch) == 3:
                images, masks, metadata = batch
            else:
                images, masks = batch[:2]
                metadata = [{} for _ in range(len(images))]

            images = images.to(device); masks = masks.to(device)
            logits = model(images)
            all_preds.extend(torch.sigmoid(logits).cpu().numpy())
            all_targets.extend(masks.cpu().numpy())
            all_metadata.extend([{k: metadata[k][i] for k in metadata} for i in range(len(images))])

    rows = []
    for i in range(len(all_preds)):
        pred = all_preds[i].squeeze(0); target = all_targets[i].squeeze(0)
        m = compute_metrics(pred, target)
        meta = all_metadata[i]
        rows.append({
            'tile_id': meta.get('tile_id', f'unknown_{i}'),
            'continent': meta.get('continent', 'Unknown'),
            'hdi_level': meta.get('hdi_level', 'Unknown'),
            'resolution_m': meta.get('resolution_m', 0.5),
            'source': meta.get('source', 'Unknown'),
            'f1': m['f1'], 'precision': m['precision'], 'recall': m['recall'], 'iou': m['iou']
        })
    return pd.DataFrame(rows)


def plot_training_history(history, output_dir):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history['train_loss'], label='Train Loss')
    axes[0].plot(history['val_loss'], label='Val Loss')
    axes[0].set_title('Loss'); axes[0].legend(); axes[0].grid(True)
    axes[1].plot(history['train_f1'], label='Train F1')
    axes[1].plot(history['val_f1'], label='Val F1')
    axes[1].set_title('F1'); axes[1].legend(); axes[1].grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'segformer_training_history.png'), dpi=150)
    plt.close()


def train_segformer():
    print("=" * 60)
    print("SegFormer 训练 (MiT-B2)")
    print("=" * 60)

    device = torch.device(DEVICE if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"显存: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print(f"OUTPUT_DIR: {OUTPUT_DIR}")

    train_loader, val_loader, test_loader = get_dataloaders(DATASET_ROOT, BATCH_SIZE, NUM_WORKERS)
    print(f"\n训练集: {len(train_loader.dataset)} 样本")
    print(f"验证集: {len(val_loader.dataset)} 样本")
    print(f"测试集: {len(test_loader.dataset)} 样本")

    model = get_model('segformer', device)
    print(f"\n模型参数量: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    criterion_bce = nn.BCEWithLogitsLoss()

    best_val_f1 = 0.0
    patience_counter = 0
    history = {'train_loss': [], 'val_loss': [], 'train_f1': [], 'val_f1': []}

    print("\n开始训练...")
    print("-" * 60)

    for epoch in range(NUM_EPOCHS):
        train_loss, train_metrics = train_one_epoch(model, train_loader, optimizer, criterion_bce, device, epoch)
        val_loss, val_metrics = validate(model, val_loader, criterion_bce, device, epoch)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_f1'].append(train_metrics['f1'])
        history['val_f1'].append(val_metrics['f1'])

        print(f"\nEpoch {epoch+1}/{NUM_EPOCHS}")
        print(f"  Train - Loss: {train_loss:.4f}, F1: {train_metrics['f1']:.4f}")
        print(f"  Val   - Loss: {val_loss:.4f}, F1: {val_metrics['f1']:.4f}")

        if val_metrics['f1'] > best_val_f1:
            best_val_f1 = val_metrics['f1']
            torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, BEST_NAME))
            patience_counter = 0
            print(f"  -> 保存最佳模型 (Val F1: {best_val_f1:.4f})")
        else:
            patience_counter += 1

        # 每 epoch 保存 history 与当前权重（防断电丢失）
        pd.DataFrame(history).to_csv(os.path.join(OUTPUT_DIR, 'segformer_history.csv'), index=False)
        torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, EPOCH_NAME.format(e=epoch + 1)))

        if patience_counter >= EARLY_STOP_PATIENCE:
            print(f"  -> 早停于 epoch {epoch+1}")
            break

        print("-" * 60)

    print("\n" + "=" * 60)
    print("测试集评估")
    print("=" * 60)

    best_model_path = os.path.join(OUTPUT_DIR, BEST_NAME)
    if os.path.exists(best_model_path):
        model.load_state_dict(torch.load(best_model_path, map_location=device))
        print(f"已加载最佳模型: {best_model_path}")
    else:
        print("警告: 未找到最佳模型，使用当前模型")

    test_results = test(model, test_loader, device)
    test_results.to_csv(os.path.join(OUTPUT_DIR, 'segformer_results.csv'), index=False)

    print(f"\n测试集整体性能:")
    print(f"  F1: {test_results['f1'].mean():.4f}")
    print(f"  Precision: {test_results['precision'].mean():.4f}")
    print(f"  Recall: {test_results['recall'].mean():.4f}")
    print(f"  IoU: {test_results['iou'].mean():.4f}")

    print("\n按大洲统计:")
    for c in test_results['continent'].unique():
        sub = test_results[test_results['continent'] == c]
        print(f"  {c}: IoU = {sub['iou'].mean():.4f} (n={len(sub)})")

    print("\n按 HDI 统计:")
    for h in test_results['hdi_level'].unique():
        sub = test_results[test_results['hdi_level'] == h]
        print(f"  {h}: IoU = {sub['iou'].mean():.4f} (n={len(sub)})")

    pd.DataFrame(history).to_csv(os.path.join(OUTPUT_DIR, 'segformer_history.csv'), index=False)
    plot_training_history(history, OUTPUT_DIR)

    print(f"\n✅ SegFormer 训练完成！")
    print(f"   最佳模型: {best_model_path}")
    print(f"   测试结果: {os.path.join(OUTPUT_DIR, 'segformer_results.csv')}")
    print(f"   训练历史: {os.path.join(OUTPUT_DIR, 'segformer_history.csv')}")


if __name__ == "__main__":
    train_segformer()