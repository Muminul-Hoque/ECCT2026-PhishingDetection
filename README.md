# ECCT 2026: Phishing Email Detection with Explainable AI

[![Python 3.10](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> **Official Implementation** of the paper:
> *"A Comparative Analysis of Traditional and Ensemble Machine Learning Models for Phishing Email Detection with Explainable AI"*
> Accepted at **ECCT 2026**.

## 📌 Overview

This repository provides the complete benchmarking framework for evaluating classical and ensemble machine learning algorithms in detecting phishing emails. We introduce a unified, large-scale dataset of **290,404 labeled emails** and integrate Explainable AI (XAI) techniques (SHAP and LIME) to ensure model transparency and interpretability.

Unlike deep learning approaches that rely on expensive GPUs, our ensemble methods are optimized for **real-world, low-resource CPU deployment** while achieving robust discriminative performance across diverse phishing campaigns.

### Key Contributions
- **Large-Scale Unified Dataset:** Aggregated from 12 public corpora (Enron, TREC, Nazario, etc.).
- **Hybrid Feature Engineering:** Combines 2,000 TF-IDF semantic features with targeted behavioral indicators.
- **Comprehensive Benchmarking:** Evaluates Logistic Regression, Decision Trees, Random Forests, AdaBoost, Bagging, XGBoost, Voting, and Stacking classifiers.
- **Explainable AI (XAI):** Global feature attribution via **SHAP** and local instance explanation via **LIME**.

---

## 📊 Results

Our Stacking Ensemble achieves the best overall performance across a highly heterogeneous dataset.

| Model | ROC-AUC | Accuracy | F1-Score | Precision | Recall |
|:---|:---:|:---:|:---:|:---:|:---:|
| **Stacking (Ours)** | **0.946** | **0.842** | **0.840** | **0.870** | **0.842** |
| Bagging | 0.944 | 0.840 | 0.838 | 0.867 | 0.840 |
| Voting | 0.943 | 0.840 | 0.837 | 0.870 | 0.840 |
| Logistic Regression | 0.931 | 0.832 | 0.829 | 0.859 | 0.832 |

---

## 📦 Large Files (Models & Data)

Due to GitHub size limits, the following files are hosted on Google Drive:

| File | Description | Size |
|------|-------------|------|
| `Stacking.pkl` | Best performing Stacking ensemble model | 31MB |
| `Voting.pkl` | Voting ensemble model | 31MB |
| `X_train.npz` | Training feature matrix (TF-IDF + Behavioral) | 63MB |
| `X_test.npz` | Test feature matrix | 28MB |
| `predictions.pkl` | Model predictions on test set | 11MB |

📥 **[Download from Google Drive](https://drive.google.com/drive/folders/1BZIAJ80fLs2d-Vr2SoDTPGzEHXtqq7RJ?usp=sharing)**

---

## ⚙️ Installation & Requirements

```bash
git clone https://github.com/Muminul-Hoque/ECCT2026-PhishingDetection.git
cd ECCT2026-PhishingDetection
conda create -n ecct_env python=3.10 -y
conda activate ecct_env
pip install -r requirements.txt
```

---

## 🚀 Usage

### Option A: Run Full Pipeline
```bash
chmod +x run_pipeline.sh
nohup ./run_pipeline.sh > logs/pipeline_output.log 2>&1 &
```

### Option B: Step-by-Step Execution

**1. Data Loading & Preprocessing**
```bash
python src/01_load_data.py
```

**2. Model Training & Evaluation**
```bash
python src/02_train_evaluate.py
```

**3. Explainability (XAI)**
```bash
python src/03_explainability.py
```

---

## 📁 Repository Structure

```
ECCT2026-PhishingDetection/
├── src/
│   ├── 01_load_data.py          # Data aggregation and feature engineering
│   ├── 02_train_evaluate.py     # Model training, tuning, and evaluation
│   ├── 03_explainability.py     # SHAP and LIME interpretability
│   ├── config.py                # Hyperparameters and configurations
│   └── download_datasets.py     # Script to fetch public corpora
├── outputs/
│   ├── figures/                 # All plots and visualizations
│   │   ├── shap_summary.png     # Global feature importance
│   │   ├── shap_bar.png         # SHAP bar chart
│   │   ├── lime_instance_*.png  # Local decision explanations
│   │   └── model_comparison.png # Model performance comparison
│   ├── results/                 # Evaluation metrics
│   │   ├── model_results.csv
│   │   ├── ablation_results.csv
│   │   ├── significance_tests.csv
│   │   ├── stacking_cv_results.csv
│   │   └── best_params.csv
│   └── models/                  # Trained models (small, under 50MB)
│       ├── Logistic_Regression.pkl
│       ├── Random_Forest.pkl
│       ├── XGBoost.pkl
│       ├── AdaBoost.pkl
│       ├── Decision_Tree.pkl
│       ├── Bagging.pkl
│       ├── scaler.pkl
│       └── vectorizer.pkl
├── logs/
│   └── pipeline_output.log      # Full experiment log
├── requirements.txt
├── run_pipeline.sh
└── README.md
```

> ⚠️ Large files (Stacking.pkl, Voting.pkl, X_train.npz, X_test.npz) are hosted on [Google Drive](https://drive.google.com/drive/folders/1BZIAJ80fLs2d-Vr2SoDTPGzEHXtqq7RJ?usp=sharing) due to GitHub size limits.

---

## 📖 Citation

```bibtex
@inproceedings{hoque2026phishing,
  title={A Comparative Analysis of Traditional and Ensemble Machine Learning Models for Phishing Email Detection with Explainable AI},
  author={Hoque, Muhammed Muminul and others},
  booktitle={Proceedings of the European Conference on Communication Technologies (ECCT)},
  year={2026}
}
```

---

## 📜 License
This project is licensed under the MIT License. See the LICENSE file for details.
