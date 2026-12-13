import pandas as pd

MASTER = r"E:\experiments_v1.0_revision\tile_master\tile_master.csv"
RESULTS = r"E:\experiments_v1.0_revision\01_main_results\baseline_SegFormer_mitb2_seed1\segformer_results.csv"

master = pd.read_csv(MASTER)
results = pd.read_csv(RESULTS)[["tile_id", "iou", "f1", "precision", "recall"]]
results = results.rename(columns={"iou": "IoU_new", "f1": "F1_new",
                                  "precision": "Precision_new", "recall": "Recall_new"})

merged = master.drop(columns=["IoU", "F1", "Precision", "Recall"], errors="ignore").merge(
    results, on="tile_id", how="left"
)
merged = merged.rename(columns={"IoU_new": "IoU", "F1_new": "F1",
                                "Precision_new": "Precision", "Recall_new": "Recall"})

merged.to_csv(MASTER, index=False)
print("shape:", merged.shape)
print("IoU missing:", merged["IoU"].isna().sum())
print("test mean:", merged[merged["subset"].str.contains("test")]["IoU"].mean())