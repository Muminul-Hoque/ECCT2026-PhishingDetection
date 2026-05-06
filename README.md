# ECCT 2026 — Phishing Email Detection Pipeline
# GPU Server Edition (RTX A6000)

## Server Execution Guide (Conda + nohup)

### 1. Create the Environment
We highly recommend using Conda to isolate your packages. Run these commands on your server:

```bash
# Create a new environment named ecct_env with Python 3.10
conda create -n ecct_env python=3.10 -y

# Activate the environment
conda activate ecct_env

# Install the required packages
pip install -r requirements.txt
```

### 2. Run the Pipeline in the Background (`nohup`)
Because the pipeline takes an hour or more to train and evaluate everything, you should run it in the background using `nohup`. This ensures it keeps running even if your SSH connection drops.

We have provided a bash script (`run_pipeline.sh`) that runs all three steps sequentially.

```bash
# Make the script executable
chmod +x run_pipeline.sh

# Run it in the background with nohup
nohup ./run_pipeline.sh > pipeline_output.log 2>&1 &
```

### 3. Monitor your Progress
To see what the pipeline is currently doing without stopping it, you can view the live log file:

```bash
# Watch the log update in real-time (press Ctrl+C to stop watching)
tail -f pipeline_output.log
```

If you want to verify that the process is still running in the background, you can use:
```bash
# View active Python processes
ps aux | grep python
# Or monitor GPU usage
watch -n 1 nvidia-smi
```

## What's Fixed vs Original Colab Code

| Issue | Original | Fixed |
|-------|----------|-------|
| Features used | Only 5 of 10 behavioral features | All 10 features |
| Stacking CV | Pretrained base models (data leakage) | Full retrain each fold |
| Statistical tests | None | McNemar's test for model pairs |
| Ablation study | None | TF-IDF only / Behavioral only / Combined |
| Platform | Google Colab | Local GPU server |
| XGBoost GPU | CPU only | `device="cuda"` (RTX A6000) |

## Output Files (in `outputs/`)

- `model_results.csv` — All 8 model metrics
- `stacking_cv_results.csv` — 10-fold CV results
- `significance_tests.csv` — McNemar's test p-values  
- `ablation_results.csv` — Feature ablation results
- `best_params.csv` — Tuned hyperparameters
- `shap_summary.png/pdf` — SHAP feature importance
- `lime_instance_*.png` — LIME explanations
- `model_comparison.png` — Performance bar chart
- `models/` — Saved model pickle files

## Dataset Location

Uses datasets from:
```
../Benchmarking different type of phishing email detection ml model with xai/Main Dataset/
```

12 CSV files: Assassin, CEAS_08, Enron, Ling, Nazario, Nigerian_Fraud, 
Phishing_validation_emails, phishing_email, spamResults, TREC-05/06/07
