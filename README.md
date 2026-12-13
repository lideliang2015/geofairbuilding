# GeoFair-Building v1.0

Reconstruction scripts and documentation for geospatial fairness evaluation in building extraction.

This repository accompanies the manuscript:

> **The GeoFair Framework: A Spatially Explicit Multi-Scale Approach for Quantifying and Mitigating Geographic Unfairness in Building Extraction**  
> Deliang Li, Tao Liu, Shuangtong Li, Rongsheng Fan, Pan Li  


---

<img src="figures/Figure1.tif" width="700">

## Overview

GeoFair-Building v1.0 is a hierarchically stratified benchmark for evaluating geographic fairness in deep learning-based building extraction. It covers six continents and three Human Development Index (HDI) levels, and is built entirely from publicly available datasets.

The repository provides scripts for:

- Data preprocessing and integration
- Model training and evaluation (SegFormer, U-Net, DeepLabV3+, SAM)
- Fairness metrics (SFR, SFI, Getis-Ord Gi*)
- Diagnostic analysis (geographical detector, MGWR)
- Mitigation experiments (geographically weighted loss, etc.)

---

## Data Sources

The benchmark integrates the following public datasets:

| Dataset | Source |
|---|---|
| WHU Building Dataset | http://gpcv.whu.edu.cn/data/building_dataset.html |
| Inria Aerial Image Labeling | https://project.inria.fr/aerialimagelabeling |
| SpaceNet | https://spacenet.ai/datasets/ |
| WHU_Satellite_II | http://gpcv.whu.edu.cn/data/building_dataset.html |

Due to license restrictions, the integrated dataset is **not redistributed**. Researchers can reproduce the test set by following the provided scripts and documentation.

---

## Repository Structure
```


geofairbuilding/
├── README.md                   # Project documentation (this file)
├── requirements.txt            # Python dependencies
├── protocol.yaml               # Training/validation/test split and hyperparameters
│
├── config.py                   # Main configuration (paths, hyperparameters)
├── dataset.py                  # Dataset loader for GeoFair-Building v1.0
├── models.py                   # Model definitions (SegFormer, U-Net, etc.)
├── utils.py                    # Utility functions (losses, metrics)
│
├── fairness/                   # Fairness metric implementations (SFR, SFI, LISA)
├── diagnosis/                  # Diagnostic analysis scripts (Geographical Detector, MGWR)
├── mitigation/                 # Mitigation strategies (GWL, GAT)
├── data_preprocess/            # Scripts to reconstruct the benchmark from public sources
│
├── scripts/                    # Revision-specific analysis & evaluation scripts
│   ├── build_tile_master.py    # Build tile_master.csv (IoU, coordinates, metadata)
│   ├── eval_gat_v2.py          # GAT threshold selection & evaluation (val→test)
│   ├── t2_1_residual_sfr.py    # Residual-based SFR and Moran's I
│   ├── t2_3_city_level.py      # City-level breakdown, Kruskal-Wallis, bootstrap CIs
│   ├── t2_4_stratified_sfr.py  # Stratified SFR by settlement type
│   ├── t2_5_balanced_sfr.py    # Balanced subset and reweighted SFR
│   ├── p1_aggregation_sensitivity.py  # Partition sensitivity (continent/city/block)
│   └── ...                     # Other sensitivity analysis scripts
│
├── training/                   # Model training scripts
│   ├── train_segformer.py      # Baseline SegFormer training
│   └── train_segformer_fair.py # GWL (geographically weighted loss) training
│
├── evaluation/                 # Model evaluation scripts
│   ├── evaluate_segformer.py   # Baseline evaluation (IoU, Precision, Recall, F1)
│   └── evaluate_fairness.py    # SFR and SFI computation
│
└── data/                       # Small metadata files (not the full imagery)
    ├── tile_master.csv         # Per-tile IoU and geographic attributes (n=960)
    ├── splits.csv              # Train/val/test split assignment
    └── metadata.csv            # Tile-level metadata (continent, HDI, density, etc.)


```

## Installation

1.Clone the repository:

```bash
git clone https://github.com/lideliang2015/geofairbuilding.git
cd geofairbuilding
```



2.Create a virtual environment (recommended):

```bash
conda create -n geofair python=3.9
conda activate geofair
```

3.Install dependencies:

```bash
pip install -r requirements.txt
```

## Data Preparation
```
1.Download the original datasets from the links above.
2.Organize them following the structure expected by data_preprocess/.
3.Run the preprocessing scripts to generate the GeoFair-Building v1.0 test set.
```
## Example:
```bash
python data_preprocess/build_geofair.py
```
## Usage
## Fairness Evaluation

```bash
python evaluate_fairness.py --pred_dir ./predictions --meta ./metadata.csv
```
Outputs: SFR, SFI, Getis-Ord Gi* hotspots.

## Model Evaluation
- SegFormer:
```bash
python evaluate_segformer.py
```


```

## Diagnostic Analysis
Geographical detector and MGWR are implemented in evaluate_fairness.py and can be run separately.

## Results
Key findings from the manuscript:

*   **Baseline Performance**: Global IoU is 0.5061, with a Spatial Fairness Ratio (SFR) of **0.5642**.
*   **Extremes**: Best-performing region is Oceania (IoU = 0.6645), while the worst-performing is South America (IoU = 0.3749), revealing a 44% relative gap.
*   **Dominant Driver**: Geographical Detector identifies training sample density (q = 0.683) as the primary driver of geographic unfairness.
*   **Mitigation Strategies**:
    *   **GWL (Geographically Weighted Loss)**: Achieves limited gains (SFR 0.5642 → 0.5844), indicating that per-sample weighting alone is insufficient.
    *   **GAT (Geographically Adaptive Thresholding)**: A simple inference-time adjustment that significantly raises the SFR to **0.6074** and lifts South America's IoU from 0.3749 to **0.4865** without any retraining.
*   **Scale Sensitivity (MAUP)**: SFR drops from 0.5642 (continent level) to 0.2429 (city level), consistent with the Modifiable Areal Unit Problem.

## Citation

If you use this repository or the GeoFair-Building v1.0 benchmark, please cite our manuscript (in preparation):

Li, Deliang, Tao Liu, Shuangtong Li, Rongsheng Fan, and Pan Li. 2026. "The GeoFair Framework: A Spatially Explicit Multi-Scale Approach for Quantifying and Mitigating Geographic Unfairness in Building Extraction." Manuscript in preparation.

## License
The code in this repository is released under the MIT License.
The original datasets remain under their respective licenses.

## Contact
For questions, please contact:

Deliang Li: 108595403@qq.com
