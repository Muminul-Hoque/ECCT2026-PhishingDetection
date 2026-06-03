"""
Step 3: SHAP & LIME Explainability Analysis
Run: python 03_explainability.py
"""
import os, pickle, warnings, gc
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for server
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import lime.lime_tabular
from scipy.sparse import load_npz, issparse
from config import *

warnings.filterwarnings("ignore")

def load_everything():
    X_train = load_npz(os.path.join(OUTPUT_DIR, "X_train.npz"))
    X_test = load_npz(os.path.join(OUTPUT_DIR, "X_test.npz"))
    y_train = pd.read_csv(os.path.join(OUTPUT_DIR, "y_train.csv"))["label"]
    y_test = pd.read_csv(os.path.join(OUTPUT_DIR, "y_test.csv"))["label"]
    
    # Load best model (Stacking)
    model_path = os.path.join(MODEL_DIR, "Stacking.pkl")
    if not os.path.exists(model_path):
        model_path = os.path.join(OUTPUT_DIR, "Stacking.pkl")
    with open(model_path, "rb") as f:
        best_model = pickle.load(f)
    
    return X_train, X_test, y_train, y_test, best_model

def build_feature_names():
    with open(os.path.join(OUTPUT_DIR, "vectorizer.pkl"), "rb") as f:
        vectorizer = pickle.load(f)
    tfidf_names = vectorizer.get_feature_names_out().tolist()
    return tfidf_names + ALL_NUMERIC_FEATURES

def run_shap(best_model, X_train, X_test, feature_names):
    print("\n" + "=" * 60)
    print("SHAP ANALYSIS")
    print("=" * 60)
    
    sample_size = min(100, X_test.shape[0])
    X_sample = X_test[:sample_size].toarray() if issparse(X_test) else X_test[:sample_size]
    X_bg = X_train[:300].toarray() if issparse(X_train) else X_train[:300]
    
    # Use TreeExplainer for base estimator if possible
    from sklearn.ensemble import StackingClassifier, BaggingClassifier
    if isinstance(best_model, StackingClassifier):
        base = best_model.estimators_[0]
    elif isinstance(best_model, BaggingClassifier):
        base = best_model.estimators_[0]
    else:
        base = best_model
    
    print("  Initializing SHAP explainer...")
    try:
        explainer = shap.Explainer(base, X_bg)
    except Exception:
        bg_idx = np.random.choice(X_bg.shape[0], size=min(50, X_bg.shape[0]), replace=False)
        explainer = shap.KernelExplainer(base.predict_proba, X_bg[bg_idx])
    
    print("  Computing SHAP values (this may take a while)...")
    shap_values = explainer(X_sample[:20])
    gc.collect()
    
    # Summary plot
    print("  Generating SHAP summary plot...")
    if len(shap_values.values.shape) == 3:
        sv_mean = shap_values.values.mean(axis=2)
    else:
        sv_mean = shap_values.values
    
    plt.figure(figsize=(12, 8))
    shap.summary_plot(sv_mean, X_sample[:20], feature_names=feature_names, show=False)
    plt.title("SHAP Feature Importance Summary")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "shap_summary.png"), dpi=300, bbox_inches="tight")
    plt.savefig(os.path.join(OUTPUT_DIR, "shap_summary.pdf"), dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  💾 Saved shap_summary.png/pdf")
    
    # Bar plot
    plt.figure(figsize=(10, 6))
    shap.plots.bar(shap_values[:, :, 1] if len(shap_values.values.shape) == 3 else shap_values,
                   show=False)
    plt.title("SHAP Feature Importance (Bar)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "shap_bar.png"), dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  💾 Saved shap_bar.png")
    
    return shap_values

def run_lime(best_model, X_train, X_test, y_test, feature_names):
    print("\n" + "=" * 60)
    print("LIME ANALYSIS")
    print("=" * 60)
    
    X_train_dense = X_train[:500].toarray() if issparse(X_train) else X_train[:500]
    X_test_dense = X_test[:100].toarray() if issparse(X_test) else X_test[:100]
    
    explainer = lime.lime_tabular.LimeTabularExplainer(
        training_data=X_train_dense,
        feature_names=feature_names,
        class_names=["Legitimate", "Phishing"],
        mode="classification",
        discretize_continuous=False)
    
    # Explain multiple instances
    instances_to_explain = [0, 1, 2]
    y_vals = y_test.values if hasattr(y_test, "values") else y_test
    
    for idx in instances_to_explain:
        if idx >= X_test_dense.shape[0]:
            continue
        instance = X_test_dense[idx]
        true_label = "Phishing" if y_vals[idx] == 1 else "Legitimate"
        
        exp = explainer.explain_instance(instance, best_model.predict_proba, num_features=10)
        
        fig = exp.as_pyplot_figure()
        plt.title(f"LIME Explanation — Instance #{idx} (True: {true_label})")
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, f"lime_instance_{idx}.png"), dpi=300, bbox_inches="tight")
        plt.close()
        print(f"  💾 Saved lime_instance_{idx}.png (True: {true_label})")
    
    return explainer

def plot_model_comparison():
    print("\n  Generating model comparison plots...")
    df = pd.read_csv(os.path.join(OUTPUT_DIR, "model_results.csv"))
    df_sorted = df.sort_values("F1", ascending=False)
    
    perf_cols = ["Accuracy", "Precision", "Recall", "F1"]
    melted = df_sorted.melt(id_vars="Model", value_vars=perf_cols,
                             var_name="Metric", value_name="Value")
    
    sns.set(style="whitegrid", font_scale=1.2)
    plt.figure(figsize=(14, 6))
    ax = sns.barplot(data=melted, x="Model", y="Value", hue="Metric", palette="Set2")
    for p in ax.patches:
        v = p.get_height()
        if v > 0:
            ax.annotate(f'{v:.3f}', (p.get_x() + p.get_width()/2., v),
                        ha='center', va='bottom', fontsize=7, rotation=90,
                        xytext=(0, 3), textcoords='offset points')
    plt.title("Model Performance Comparison", fontsize=14, fontweight="bold")
    plt.xticks(rotation=30, ha='right')
    plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "model_comparison.png"), dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  💾 Saved model_comparison.png")

if __name__ == "__main__":
    X_train, X_test, y_train, y_test, best_model = load_everything()
    feature_names = build_feature_names()
    
    run_shap(best_model, X_train, X_test, feature_names)
    run_lime(best_model, X_train, X_test, y_test, feature_names)
    plot_model_comparison()
    
    print("\n🎉 Explainability analysis complete!")
    print(f"📁 All plots saved to: {OUTPUT_DIR}")
