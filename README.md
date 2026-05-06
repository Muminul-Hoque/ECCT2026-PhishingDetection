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
*   **Large-Scale Unified Dataset:** Aggregated from 12 public corpora (Enron, TREC, Nazario, etc.).
*   **Hybrid Feature Engineering:** Combines 2,000 TF-IDF semantic features with targeted behavioral indicators.
*   **Comprehensive Benchmarking:** Evaluates Logistic Regression, Decision Trees, Random Forests, AdaBoost, Bagging, XGBoost, Voting, and Stacking classifiers.
*   **Explainable AI (XAI):** Global feature attribution via **SHAP** and local instance explanation via **LIME**.

---

## 📊 Results

Our Stacking Ensemble achieves the best overall performance, demonstrating high discriminative ability across a highly heterogeneous dataset.

| Model | ROC-AUC | Accuracy | F1-Score | Precision | Recall |
|:---|:---:|:---:|:---:|:---:|:---:|
| **Stacking (Ours)** | **0.946** | **0.842** | **0.840** | **0.870** | **0.842** |
| Bagging | 0.944 | 0.840 | 0.838 | 0.867 | 0.840 |
| Voting | 0.943 | 0.840 | 0.837 | 0.870 | 0.840 |
| Logistic Regression | 0.931 | 0.832 | 0.829 | 0.859 | 0.832 |

---

## ⚙️ Installation & Requirements

We recommend using an isolated Conda environment to run the pipeline.

```bash
# Clone the repository
git clone https://github.com/Muminul-Hoque/ECCT2026-PhishingDetection.git
cd ECCT2026-PhishingDetection

# Create and activate a conda environment
conda create -n ecct_env python=3.10 -y
conda activate ecct_env

# Install dependencies
pip install -r requirements.txt
```

---

## 🚀 Usage

The repository is structured sequentially. You can run the entire pipeline automatically or execute individual stages.

### Option A: Run Full Pipeline
Use the provided shell script to run data loading, training, and explainability extraction sequentially.
```bash
chmod +x run_pipeline.sh
nohup ./run_pipeline.sh > pipeline_output.log 2>&1 &
```

### Option B: Step-by-Step Execution

**1. Data Loading & Preprocessing**  
Parses the 12 corpora, extracts behavioral/semantic features, and splits the data.
```bash
python 01_load_data.py
```

**2. Model Training & Evaluation**  
Trains 8 standalone and ensemble models, performs 10-fold Cross-Validation, and executes McNemar's significance tests.
```bash
python 02_train_evaluate.py
```

**3. Explainability (XAI)**  
Generates SHAP summary plots and LIME visual explanations for model decisions.
```bash
python 03_explainability.py
```

---

## 📁 Repository Structure

```
├── 01_load_data.py          # Data aggregation and feature engineering pipeline
├── 02_train_evaluate.py     # Model training, hyperparameter tuning, and CV
├── 03_explainability.py     # SHAP and LIME interpretability generation
├── config.py                # Hyperparameters and pipeline configurations
├── download_datasets.py     # Script to fetch public corpora
├── requirements.txt         # Python dependencies
├── run_pipeline.sh          # Automated execution script
└── outputs/                 # Auto-generated directory for figures and metrics
    ├── shap_summary.png     # Global feature importance
    ├── lime_instance_*.png  # Local decision explanations
    └── *.csv                # Evaluation metrics and ablation results
```

---

## 📖 Citation

If you find this code or dataset useful in your research, please cite our paper:

```bibtex
@inproceedings{hoque2026phishing,
  title={A Comparative Analysis of Traditional and Ensemble Machine Learning Models for Phishing Email Detection with Explainable AI},
  author={Hoque, Muhammed Muminul and others},
  booktitle={Proceedings of the European Conference on Communication Technologies (ECCT)},
  year={2026}
}
```

## 📜 License
This project is licensed under the MIT License. See the `LICENSE` file for details.
