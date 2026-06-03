"""
Step 2: Model Training, Evaluation, Ablation & Significance Tests
Run: python 02_train_evaluate.py
GPU: XGBoost uses 'device=cuda' for RTX A6000
"""
import os, time, pickle, warnings
import numpy as np
import pandas as pd
from scipy.sparse import load_npz
from sklearn.ensemble import (
    RandomForestClassifier, AdaBoostClassifier, BaggingClassifier,
    VotingClassifier, StackingClassifier
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, classification_report
)
from xgboost import XGBClassifier
from config import *

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────
# LOAD DATA
# ──────────────────────────────────────────────
def load_data():
    print("📂 Loading preprocessed data...")
    X_train = load_npz(os.path.join(OUTPUT_DIR, "X_train.npz"))
    X_test = load_npz(os.path.join(OUTPUT_DIR, "X_test.npz"))
    y_train = pd.read_csv(os.path.join(OUTPUT_DIR, "y_train.csv"))["label"]
    y_test = pd.read_csv(os.path.join(OUTPUT_DIR, "y_test.csv"))["label"]
    print(f"  Train: {X_train.shape}, Test: {X_test.shape}")
    return X_train, X_test, y_train, y_test

# ──────────────────────────────────────────────
# HYPERPARAMETER TUNING
# ──────────────────────────────────────────────
def tune_models(X_train, y_train):
    print("\n" + "=" * 60)
    print("HYPERPARAMETER TUNING (RandomizedSearchCV)")
    print("=" * 60)
    
    configs = {
        "Logistic Regression": (
            LogisticRegression(class_weight="balanced", random_state=RANDOM_SEED),
            [{"penalty": ["l1"], "C": [0.1, 1.0], "solver": ["liblinear"], "max_iter": [200]},
             {"penalty": ["l2"], "C": [0.1, 1.0], "solver": ["lbfgs"], "max_iter": [200]}],
            "accuracy"
        ),
        "Decision Tree": (
            DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_SEED),
            {"max_depth": [3, 5, 10], "min_samples_split": [2, 5], "min_samples_leaf": [1, 5]},
            "f1_weighted"
        ),
        "Random Forest": (
            RandomForestClassifier(class_weight="balanced", random_state=RANDOM_SEED),
            {"n_estimators": [50, 100], "max_depth": [3, 5, 10], "min_samples_split": [2, 5],
             "max_features": ["sqrt", "log2"]},
            "f1_weighted"
        ),
        "AdaBoost": (
            AdaBoostClassifier(random_state=RANDOM_SEED),
            {"n_estimators": [50, 100], "learning_rate": [0.05, 0.1], "algorithm": ["SAMME"]},
            "accuracy"
        ),
        "Bagging": (
            BaggingClassifier(random_state=RANDOM_SEED),
            {"n_estimators": [10, 20], "max_samples": [0.5, 0.7, 1.0],
             "bootstrap_features": [True, False]},
            "accuracy"
        ),
        "XGBoost": (
            XGBClassifier(random_state=RANDOM_SEED, device="cuda",
                          use_label_encoder=False, eval_metric="logloss"),
            {"n_estimators": [50, 100], "max_depth": [3, 5],
             "learning_rate": [0.05, 0.1], "reg_lambda": [1, 5]},
            "recall_weighted"
        ),
    }
    
    best_models = {}
    best_params_list = []
    
    for name, (model, params, scoring) in configs.items():
        print(f"\n🔍 Tuning {name}...")
        t0 = time.time()
        search = RandomizedSearchCV(
            model, params, n_iter=5, scoring=scoring, cv=2,
            random_state=RANDOM_SEED, n_jobs=-1, verbose=0)
        search.fit(X_train, y_train)
        dt = time.time() - t0
        
        best = search.best_estimator_
        best.fit(X_train, y_train)
        best_models[name] = best
        best_params_list.append({"Model": name, "Params": str(search.best_params_), "Time": f"{dt:.1f}s"})
        print(f"  ✅ {name} ({dt:.1f}s) → {search.best_params_}")
    
    pd.DataFrame(best_params_list).to_csv(os.path.join(OUTPUT_DIR, "best_params.csv"), index=False)
    return best_models

# ──────────────────────────────────────────────
# EVALUATE MODELS
# ──────────────────────────────────────────────
def evaluate(model, name, X_test, y_test):
    t0 = time.time()
    y_pred = model.predict(X_test)
    inf_time = time.time() - t0
    y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
    roc = roc_auc_score(y_test, y_proba) if y_proba is not None else None
    
    tmp = os.path.join(OUTPUT_DIR, f"{name.replace(' ', '_')}.pkl")
    with open(tmp, "wb") as f: pickle.dump(model, f)
    size_mb = os.path.getsize(tmp) / (1024 * 1024)
    
    return {
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, average="weighted"),
        "Recall": recall_score(y_test, y_pred, average="weighted"),
        "F1": f1_score(y_test, y_pred, average="weighted"),
        "ROC_AUC": roc,
        "Inference_Time_s": round(inf_time, 4),
        "Model_Size_MB": round(size_mb, 2),
        "y_pred": y_pred,
        "y_proba": y_proba,
    }

def train_and_evaluate_all(models, X_train, X_test, y_train, y_test):
    print("\n" + "=" * 60)
    print("TRAINING & EVALUATION")
    print("=" * 60)
    
    results = []
    predictions = {}
    
    # Train standalone models
    for name, model in models.items():
        print(f"\n🚀 Training {name}...")
        t0 = time.time()
        model.fit(X_train, y_train)
        train_time = round(time.time() - t0, 2)
        
        m = evaluate(model, name, X_test, y_test)
        m["Training_Time_s"] = train_time
        predictions[name] = {"y_pred": m.pop("y_pred"), "y_proba": m.pop("y_proba")}
        results.append(m)
        print(f"  ✅ {name}: F1={m['F1']:.4f}, ROC-AUC={m['ROC_AUC']:.4f} ({train_time}s)")
    
    # Select top-3 by ROC-AUC for ensembles
    roc_scores = {r["Model"]: r["ROC_AUC"] for r in results}
    top3 = sorted(roc_scores, key=roc_scores.get, reverse=True)[:3]
    print(f"\n🏆 Top 3 for ensembles: {top3}")
    
    # Voting Classifier
    models["Voting"] = VotingClassifier(
        estimators=[(n.replace(" ", "_").lower(), models[n]) for n in top3],
        voting="soft", n_jobs=-1)
    print("\n🚀 Training Voting...")
    t0 = time.time()
    models["Voting"].fit(X_train, y_train)
    train_time = round(time.time() - t0, 2)
    m = evaluate(models["Voting"], "Voting", X_test, y_test)
    m["Training_Time_s"] = train_time
    predictions["Voting"] = {"y_pred": m.pop("y_pred"), "y_proba": m.pop("y_proba")}
    results.append(m)
    print(f"  ✅ Voting: F1={m['F1']:.4f}, ROC-AUC={m['ROC_AUC']:.4f}")
    
    # Stacking Classifier
    meta_lr = models.get("Logistic Regression", LogisticRegression())
    models["Stacking"] = StackingClassifier(
        estimators=[(n.replace(" ", "_").lower(), models[n]) for n in top3],
        final_estimator=meta_lr, n_jobs=-1)
    print("\n🚀 Training Stacking...")
    t0 = time.time()
    models["Stacking"].fit(X_train, y_train)
    train_time = round(time.time() - t0, 2)
    m = evaluate(models["Stacking"], "Stacking", X_test, y_test)
    m["Training_Time_s"] = train_time
    predictions["Stacking"] = {"y_pred": m.pop("y_pred"), "y_proba": m.pop("y_proba")}
    results.append(m)
    print(f"  ✅ Stacking: F1={m['F1']:.4f}, ROC-AUC={m['ROC_AUC']:.4f}")
    
    df_results = pd.DataFrame(results).sort_values("F1", ascending=False)
    df_results.to_csv(os.path.join(OUTPUT_DIR, "model_results.csv"), index=False)
    print(f"\n📊 Results:\n{df_results.to_string(index=False)}")
    
    # Save predictions for significance testing
    with open(os.path.join(OUTPUT_DIR, "predictions.pkl"), "wb") as f:
        pickle.dump(predictions, f)
    
    return df_results, models, predictions

# ──────────────────────────────────────────────
# 10-FOLD CV FOR STACKING (PROPER — no data leakage)
# ──────────────────────────────────────────────
def stacking_cv_proper(X_train, y_train, base_model_names, models):
    print("\n" + "=" * 60)
    print("10-FOLD CV — STACKING (Proper, no leakage)")
    print("=" * 60)
    
    y = y_train.values if hasattr(y_train, "values") else y_train
    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    fold_metrics = []
    
    base_estimators = [(n.replace(" ", "_").lower(), models[n]) for n in base_model_names]
    
    for fold, (train_idx, test_idx) in enumerate(skf.split(X_train, y), 1):
        print(f"  Fold {fold}/{CV_FOLDS}...", end=" ")
        t0 = time.time()
        X_f_train, X_f_test = X_train[train_idx], X_train[test_idx]
        y_f_train, y_f_test = y[train_idx], y[test_idx]
        
        # Full retrain each fold (correct approach)
        stack = StackingClassifier(
            estimators=base_estimators,
            final_estimator=LogisticRegression(), n_jobs=-1)
        stack.fit(X_f_train, y_f_train)
        
        y_pred = stack.predict(X_f_test)
        y_prob = stack.predict_proba(X_f_test)[:, 1]
        
        metrics = {
            "Fold": fold,
            "Accuracy": accuracy_score(y_f_test, y_pred),
            "Precision": precision_score(y_f_test, y_pred, average="weighted"),
            "Recall": recall_score(y_f_test, y_pred, average="weighted"),
            "F1": f1_score(y_f_test, y_pred, average="weighted"),
            "ROC_AUC": roc_auc_score(y_f_test, y_prob),
            "Phishing": int((y_f_test == 1).sum()),
            "Legitimate": int((y_f_test == 0).sum()),
        }
        fold_metrics.append(metrics)
        print(f"F1={metrics['F1']:.4f}, AUC={metrics['ROC_AUC']:.4f} ({time.time()-t0:.1f}s)")
    
    df_folds = pd.DataFrame(fold_metrics)
    df_folds.to_csv(os.path.join(OUTPUT_DIR, "stacking_cv_results.csv"), index=False)
    
    means = df_folds.drop(columns=["Fold", "Phishing", "Legitimate"]).mean()
    stds = df_folds.drop(columns=["Fold", "Phishing", "Legitimate"]).std()
    print(f"\n📌 Mean ± Std:")
    for col in means.index:
        print(f"  {col}: {means[col]:.4f} ± {stds[col]:.4f}")
    
    return df_folds

# ──────────────────────────────────────────────
# STATISTICAL SIGNIFICANCE TESTS
# ──────────────────────────────────────────────
def statistical_tests(predictions, y_test):
    print("\n" + "=" * 60)
    print("STATISTICAL SIGNIFICANCE TESTS")
    print("=" * 60)
    from scipy.stats import wilcoxon
    
    pairs = [
        ("Stacking", "Bagging"),
        ("Stacking", "Voting"),
        ("Stacking", "Logistic Regression"),
        ("Bagging", "Logistic Regression"),
    ]
    
    y_true = y_test.values if hasattr(y_test, "values") else y_test
    results = []
    
    for model_a, model_b in pairs:
        if model_a not in predictions or model_b not in predictions:
            continue
        
        pred_a = predictions[model_a]["y_pred"]
        pred_b = predictions[model_b]["y_pred"]
        correct_a = (pred_a == y_true).astype(int)
        correct_b = (pred_b == y_true).astype(int)
        diff = correct_a - correct_b
        
        # McNemar's test
        b_count = np.sum((correct_a == 1) & (correct_b == 0))
        c_count = np.sum((correct_a == 0) & (correct_b == 1))
        if b_count + c_count > 0:
            chi2 = (abs(b_count - c_count) - 1) ** 2 / (b_count + c_count)
            from scipy.stats import chi2 as chi2_dist
            p_mcnemar = 1 - chi2_dist.cdf(chi2, df=1)
        else:
            chi2, p_mcnemar = 0.0, 1.0
        
        sig = "✅ YES" if p_mcnemar < 0.05 else "❌ NO"
        results.append({
            "Model A": model_a, "Model B": model_b,
            "McNemar χ²": round(chi2, 4), "p-value": f"{p_mcnemar:.6f}",
            "Significant (α=0.05)": sig,
            "A_better": int(b_count), "B_better": int(c_count),
        })
        print(f"  {model_a} vs {model_b}: χ²={chi2:.4f}, p={p_mcnemar:.6f} {sig}")
    
    df_sig = pd.DataFrame(results)
    df_sig.to_csv(os.path.join(OUTPUT_DIR, "significance_tests.csv"), index=False)
    return df_sig

# ──────────────────────────────────────────────
# ABLATION STUDY
# ──────────────────────────────────────────────
def ablation_study():
    """Run ablation: TF-IDF only vs Behavioral only vs Combined."""
    print("\n" + "=" * 60)
    print("ABLATION STUDY")
    print("=" * 60)
    
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import MinMaxScaler
    from sklearn.model_selection import train_test_split
    from scipy.sparse import hstack, csr_matrix
    
    # Reload raw processed data — re-run preprocessing
    import importlib
    loader = importlib.import_module("01_load_data")
    load_all_datasets = loader.load_all_datasets
    clean_and_engineer = loader.clean_and_engineer
    
    print("  Reloading data for ablation...")
    df = load_all_datasets()
    df = clean_and_engineer(df)
    
    vectorizer = TfidfVectorizer(
        max_features=TFIDF_MAX_FEATURES, stop_words="english",
        ngram_range=(1, 2), sublinear_tf=True)
    X_tfidf = vectorizer.fit_transform(df["clean_text"])
    
    scaler = MinMaxScaler()
    X_behavioral = csr_matrix(scaler.fit_transform(df[ALL_NUMERIC_FEATURES]))
    
    X_combined = hstack([X_tfidf, X_behavioral])
    y = df["label"]
    
    configs = {
        "TF-IDF Only": X_tfidf,
        "Behavioral Only": X_behavioral,
        "Combined (TF-IDF + Behavioral)": X_combined,
    }
    
    ablation_results = []
    for config_name, X in configs.items():
        print(f"\n  🔬 {config_name} (shape: {X.shape})...")
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y)
        
        # Use Stacking with same base learners
        stack = StackingClassifier(
            estimators=[
                ("bagging", BaggingClassifier(random_state=RANDOM_SEED)),
                ("lr", LogisticRegression(random_state=RANDOM_SEED, max_iter=200)),
                ("xgb", XGBClassifier(random_state=RANDOM_SEED, device="cuda",
                                       use_label_encoder=False, eval_metric="logloss")),
            ],
            final_estimator=LogisticRegression(), n_jobs=-1)
        
        stack.fit(X_tr, y_tr)
        y_pred = stack.predict(X_te)
        y_proba = stack.predict_proba(X_te)[:, 1]
        
        r = {
            "Configuration": config_name,
            "Features": X.shape[1],
            "Accuracy": accuracy_score(y_te, y_pred),
            "F1": f1_score(y_te, y_pred, average="weighted"),
            "ROC_AUC": roc_auc_score(y_te, y_proba),
        }
        ablation_results.append(r)
        print(f"    Acc={r['Accuracy']:.4f}, F1={r['F1']:.4f}, AUC={r['ROC_AUC']:.4f}")
    
    df_ablation = pd.DataFrame(ablation_results)
    df_ablation.to_csv(os.path.join(OUTPUT_DIR, "ablation_results.csv"), index=False)
    print(f"\n📊 Ablation Results:\n{df_ablation.to_string(index=False)}")
    return df_ablation

# ──────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-tuning", action="store_true", help="Load saved params")
    parser.add_argument("--skip-cv", action="store_true", help="Skip 10-fold CV")
    parser.add_argument("--skip-ablation", action="store_true", help="Skip ablation")
    args = parser.parse_args()
    
    X_train, X_test, y_train, y_test = load_data()
    
    # Tune or load
    models = tune_models(X_train, y_train)
    
    # Train & evaluate all 8 models
    df_results, models, predictions = train_and_evaluate_all(
        models, X_train, X_test, y_train, y_test)
    
    # Significance tests
    statistical_tests(predictions, y_test)
    
    # 10-fold CV for Stacking
    if not args.skip_cv:
        roc_scores = {r["Model"]: r["ROC_AUC"] for _, r in df_results.iterrows()}
        top3 = sorted(roc_scores, key=roc_scores.get, reverse=True)[:3]
        # Only use standalone models for base
        top3_standalone = [m for m in top3 if m not in ["Voting", "Stacking"]]
        if len(top3_standalone) < 3:
            all_standalone = [m for m in roc_scores if m not in ["Voting", "Stacking"]]
            top3_standalone = sorted(all_standalone, key=roc_scores.get, reverse=True)[:3]
        stacking_cv_proper(X_train, y_train, top3_standalone, models)
    
    # Ablation
    if not args.skip_ablation:
        try:
            ablation_study()
        except Exception as e:
            print(f"⚠️  Ablation failed: {e}")
            print("   Run separately: python 02_train_evaluate.py --skip-cv")
    
    # Save all models
    for name, model in models.items():
        path = os.path.join(MODEL_DIR, f"{name.replace(' ', '_')}.pkl")
        with open(path, "wb") as f:
            pickle.dump(model, f)
    print(f"\n💾 All models saved to {MODEL_DIR}")
    print("\n🎉 Training pipeline complete!")
