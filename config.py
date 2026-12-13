"""
配置文件（MiT-B2 重跑版）
"""

import os

# ========== 路径配置 ==========
DATASET_ROOT = r"E:\GeoFair-Building-v1.0"

OUTPUT_DIR = r"E:\experiments_v1.0_revision\01_main_results\baseline_SegFormer_mitb2_seed1"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ========== 模型配置 ==========
SEGFORMER_VERSION = "nvidia/mit-b2"
SEGFOMER_VERSION  = "nvidia/mit-b2"   # 兼容 models.py 旧拼写

UNET_BACKBONE = 'resnet34'
SAM_MODEL_TYPE = 'vit_b'
SAM_CHECKPOINT = r"E:\geofair_experiments\sam_vit_b_01ec64.pth"

# ========== 训练参数 ==========
BATCH_SIZE = 16
NUM_EPOCHS = 100
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 0
DEVICE = 'cuda'

CE_WEIGHT = 1.0
DICE_WEIGHT = 1.0

USE_SCHEDULER = True
SCHEDULER_STEP_SIZE = 30
SCHEDULER_GAMMA = 0.5

EARLY_STOP_PATIENCE = 20
RANDOM_SEED = 42

# ========== 评估参数 ==========
EVALUATION_LEVELS = ['continent', 'hdi_level']