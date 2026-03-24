# KDD Cup 1999 — Network Intrusion Anomaly Detection

![Python](https://img.shields.io/badge/python-3.10%2B-blue?logo=python)
![License](https://img.shields.io/badge/license-MIT-green)
[![Open 01 EDA](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/your-username/anomaly-detection-study/blob/main/notebooks/01_eda.ipynb)
[![Open 02 Preprocessing](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/your-username/anomaly-detection-study/blob/main/notebooks/02_preprocessing.ipynb)
[![Open 03 Baselines](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/your-username/anomaly-detection-study/blob/main/notebooks/03_baseline.ipynb)
[![Open 04 Advanced](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/your-username/anomaly-detection-study/blob/main/notebooks/04_advanced.ipynb)
[![Open 05 Evaluation](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/your-username/anomaly-detection-study/blob/main/notebooks/05_evaluation.ipynb)

> **End-to-end ML pipeline for network intrusion detection** — from raw data ingestion to a
> production-ready model comparison, built for reproducibility and portfolio presentation.

---

## Model Comparison

Results on the held-out 20% test split after deduplication. Binary task: `normal=0` vs `attack=1`.

| Model | Type | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| **XGBoost** | Supervised | **0.9997** | **0.9992** | **0.9995** | **1.0000** | **1.0000** |
| IsolationForest | Unsupervised | 0.8684 | 0.9709 | 0.9168 | 0.9928 | 0.9903 |
| LOF | Unsupervised | 0.8561 | 0.8284 | 0.8420 | 0.9265 | 0.9000 |
| Autoencoder¹ | Semi-supervised | 0.9296 | 0.0229 | 0.0446 | 0.9856 | 0.9524 |
| OneClassSVM² | Unsupervised | 0.7691 | 0.2644 | 0.3935 | 0.8262 | 0.6711 |

> ¹ **Autoencoder:** ROC-AUC and PR-AUC are strong (0.986/0.952), showing the reconstruction
> error is a good anomaly signal. The low recall is a threshold artefact — the conservative
> `μ + 2σ` rule on normal-only validation data produces a very high threshold that lets most
> attacks through. Lowering the threshold trades precision for recall.
>
> ² **OneClassSVM:** Trained on an 8k normal-traffic subsample (full dataset is too slow for
> the RBF kernel). The reduced training coverage explains the lower recall.
>
> ³ Near-perfect XGBoost scores are expected on KDD Cup 1999: DoS attacks produce extreme
> feature values (`src_bytes`, `count`) that are trivially separable with labels. The more
> meaningful challenge is recall on rare classes (U2R, R2L &lt;1% of data).

---

## Repository Structure

```
anomaly-detection-study/
├── data/
│   ├── raw/              # kagglehub download output — never modified
│   └── processed/        # train.parquet, test.parquet, preprocessor.pkl
├── notebooks/
│   ├── 01_eda.ipynb          # Exploratory Data Analysis
│   ├── 02_preprocessing.ipynb # Feature Engineering & Preprocessing
│   ├── 03_baseline.ipynb     # Unsupervised Baselines (IF / LOF / OCSVM)
│   ├── 04_advanced.ipynb     # XGBoost + Keras Autoencoder
│   └── 05_evaluation.ipynb  # Final Comparison & Conclusions
├── src/
│   ├── __init__.py
│   ├── data_utils.py     # load, split, type-cast helpers
│   ├── features.py       # encoding & scaling pipelines
│   └── models.py         # model wrappers and evaluation utilities
├── reports/
│   ├── figures/          # PNG exports from every key chart
│   └── metrics.json      # model comparison table
├── requirements.txt
└── README.md
```

---

## How to Run

### Option A — Google Colab (one-click)

1. Click any **Open in Colab** badge above.
2. In the Colab menu: **Runtime → Restart and run all**.
3. On first run, `kagglehub` will prompt for your Kaggle credentials.
   Set them as Colab secrets (`KAGGLE_USERNAME`, `KAGGLE_KEY`) or upload
   `~/.kaggle/kaggle.json`.
4. Run notebooks **in order** (01 → 02 → 03 → 04 → 05).

### Option B — Local Clone

```bash
# 1. Clone and enter the project
git clone https://github.com/your-username/anomaly-detection-study.git
cd anomaly-detection-study

# 2. Create a virtual environment
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure Kaggle credentials
#    Place kaggle.json in ~/.kaggle/ or set env vars:
#    export KAGGLE_USERNAME=...  KAGGLE_KEY=...

# 5. Launch Jupyter
jupyter lab

# 6. Open and run notebooks in order: 01 → 02 → 03 → 04 → 05
```

---

## Dataset

**KDD Cup 1999 — Computer Network Intrusion Detection**

- Source: [Kaggle — galaxyh/kdd-cup-1999-data](https://www.kaggle.com/datasets/galaxyh/kdd-cup-1999-data)
- Original competition: [KDD Cup 1999](http://kdd.ics.uci.edu/databases/kddcup99/kddcup99.html)
- Subset used: `kddcup.data_10_percent_corrected` (~494 k connections)
- 41 features (38 numeric, 3 categorical) + label column
- ~40 distinct attack types grouped into 5 meta-classes: **normal**, **DoS**, **Probe**, **R2L**, **U2R**

---

## Key Findings

- **XGBoost dominates** with near-perfect scores (F1 = 0.9995, ROC-AUC = 1.0) — expected on KDD Cup 1999 where DoS attacks create extreme feature values trivially separable from normal traffic.
- **IsolationForest is the best unsupervised model** (F1 = 0.917, ROC-AUC = 0.993), achieving strong recall (97.1%) with no labels — the recommended choice for unlabelled cold-start scenarios.
- **Autoencoder ROC-AUC (0.986) and PR-AUC (0.952) confirm the signal is strong**, but the conservative `μ + 2σ` threshold yields very low recall (2.3%). Threshold tuning is the key lever for production deployment.
- **OneClassSVM underperforms** (F1 = 0.39) due to subsampling (8k normal samples) forced by O(n²) kernel scaling — a known limitation of the RBF kernel on large datasets.
- `src_bytes`, `dst_bytes`, `count`, and `dst_host_srv_count` are the top XGBoost features; the rare attack classes (U2R, R2L < 1% of data) remain the practical challenge for any detector.

---

## License

MIT — see [LICENSE](LICENSE).
