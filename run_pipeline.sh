#!/bin/bash
# ECCT 2026 Pipeline Runner Script

echo "==========================================================="
echo "🚀 Starting ECCT 2026 Phishing Detection Pipeline"
echo "==========================================================="
echo "Logs are being saved to pipeline_output.log"

# 1. Load Data
echo -e "\n[1/3] Running Data Loading (01_load_data.py)..."
python 01_load_data.py
if [ $? -ne 0 ]; then
    echo "❌ Error in Step 1. Exiting."
    exit 1
fi

# 2. Train Models
echo -e "\n[2/3] Running Training & Evaluation (02_train_evaluate.py)..."
python 02_train_evaluate.py
if [ $? -ne 0 ]; then
    echo "❌ Error in Step 2. Exiting."
    exit 1
fi

# 3. Explainability
echo -e "\n[3/3] Running SHAP & LIME Analysis (03_explainability.py)..."
python 03_explainability.py
if [ $? -ne 0 ]; then
    echo "❌ Error in Step 3. Exiting."
    exit 1
fi

echo -e "\n🎉 Pipeline completed successfully!"
echo "Check the 'outputs/' folder for your CSV results, plots, and models."
